// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/core/eikonal_loss.hpp"

#include <cynnl/core/encoding.hpp>
#include <cynnl/core/mlp.hpp>

#include <algorithm>
#include <cmath>

namespace cynsdf {

void packEikonalBatchInputs(
    std::span<const float> sdfPointsNorm,
    uint32_t sdfCount,
    std::span<const float> eikonalCentersNorm,
    uint32_t eikonalCount,
    float eikonalStep,
    std::vector<float>& outPackedInputs)
{
    const uint32_t totalSamples = sdfCount + 4u * eikonalCount;
    outPackedInputs.resize(static_cast<size_t>(totalSamples) * 3u);

    if (sdfCount > 0u) {
        std::copy_n(sdfPointsNorm.data(), static_cast<size_t>(sdfCount) * 3u, outPackedInputs.data());
    }

    const float lo = std::clamp(eikonalStep, 1e-6f, 0.49f);
    const float hi = 1.0f - lo;
    float* dst = outPackedInputs.data() + static_cast<size_t>(sdfCount) * 3u;

    for (uint32_t j = 0; j < eikonalCount; ++j) {
        const float cx = std::clamp(eikonalCentersNorm[3u * j + 0u], lo, hi);
        const float cy = std::clamp(eikonalCentersNorm[3u * j + 1u], lo, hi);
        const float cz = std::clamp(eikonalCentersNorm[3u * j + 2u], lo, hi);

        for (uint32_t m = 0; m < 4u; ++m) {
            const Vec3 off = kTetraOffsets[m];
            const size_t base = (static_cast<size_t>(j) * 4u + m) * 3u;
            dst[base + 0u] = cx + eikonalStep * off.x;
            dst[base + 1u] = cy + eikonalStep * off.y;
            dst[base + 2u] = cz + eikonalStep * off.z;
        }
    }
}

SdfEikonalLossResult computeSdfEikonalLossAndGrad(
    std::span<const float> predictions,
    std::span<const float> sdfTargetsNorm,
    uint32_t sdfCount,
    uint32_t eikonalCount,
    const SdfEikonalLossParams& params,
    std::span<float> dLdOut) noexcept
{
    SdfEikonalLossResult res{};
    const uint32_t total = sdfCount + 4u * eikonalCount;
    const bool writeGrad = !dLdOut.empty();
    if (predictions.size() < total || sdfTargetsNorm.size() < sdfCount ||
        (writeGrad && dLdOut.size() < total)) {
        return res;
    }

    const float delta = std::max(params.huberDelta, 1e-6f);
    const float surfBand = std::max(params.surfaceBand, 1e-6f);
    const float invSdfCount = (sdfCount > 0u) ? static_cast<float>(1.0 / static_cast<double>(sdfCount)) : 0.0f;

    // 1. Surface-weighted Huber SDF reconstruction loss (evaluated in double for exactness)
    double sdfSum = 0.0;
    for (uint32_t i = 0; i < sdfCount; ++i) {
        const double y = static_cast<double>(predictions[i]);
        const double t = static_cast<double>(sdfTargetsNorm[i]);
        const double r = y - t;
        const double ar = std::fabs(r);
        const double w = 1.0 + static_cast<double>(params.surfaceWeight) * std::exp(-std::fabs(t) / static_cast<double>(surfBand));

        double lossI = 0.0;
        double dLossDy = 0.0;
        if (ar <= static_cast<double>(delta)) {
            lossI = 0.5 * (r * r) / static_cast<double>(delta);
            dLossDy = r / static_cast<double>(delta);
        } else {
            lossI = ar - 0.5 * static_cast<double>(delta);
            dLossDy = (r > 0.0) ? 1.0 : -1.0;
        }
        sdfSum += w * lossI;
        if (writeGrad) {
            dLdOut[i] = static_cast<float>(w * dLossDy * static_cast<double>(invSdfCount));
        }
    }
    res.sdfLoss = (sdfCount > 0u) ? static_cast<float>(sdfSum / static_cast<double>(sdfCount)) : 0.0f;

    // 2. 4-point regular tetrahedral Eikonal regularization:
    //    g_j = (1 / (4*h)) * sum_{m=0..3} k_m * y_{j,m}
    //    L_eik = (lambda / E) * sum_j (sqrt(||g_j||^2 + eps) - 1)^2
    double eikSum = 0.0;
    double eikAbsErrSum = 0.0;
    if (eikonalCount > 0u) {
        const double h = std::max(static_cast<double>(params.eikonalStep), 1e-6);
        const double inv4h = 1.0 / (4.0 * h);
        const double eps = std::max(static_cast<double>(params.eikonalEpsilon), 1e-12);
        const double invEikCount = 1.0 / static_cast<double>(eikonalCount);
        const double gradPrefactor = (2.0 * static_cast<double>(params.eikonalWeight) * invEikCount) * inv4h;

        for (uint32_t j = 0; j < eikonalCount; ++j) {
            const uint32_t base = sdfCount + 4u * j;
            const double y0 = static_cast<double>(predictions[base + 0u]);
            const double y1 = static_cast<double>(predictions[base + 1u]);
            const double y2 = static_cast<double>(predictions[base + 2u]);
            const double y3 = static_cast<double>(predictions[base + 3u]);

            // k0=(+1,-1,-1), k1=(-1,-1,+1), k2=(-1,+1,-1), k3=(+1,+1,+1)
            const double gx = ( y0 - y1 - y2 + y3) * inv4h;
            const double gy = (-y0 - y1 + y2 + y3) * inv4h;
            const double gz = (-y0 + y1 - y2 + y3) * inv4h;

            const double normSq = gx * gx + gy * gy + gz * gz;
            const double normSmooth = std::sqrt(normSq + eps);
            const double diff = normSmooth - 1.0;

            eikSum += static_cast<double>(params.eikonalWeight) * diff * diff;
            eikAbsErrSum += std::fabs(std::sqrt(normSq) - 1.0);

            if (writeGrad) {
                const double scale = gradPrefactor * (diff / normSmooth);
                dLdOut[base + 0u] = static_cast<float>(scale * ( gx - gy - gz));
                dLdOut[base + 1u] = static_cast<float>(scale * (-gx - gy + gz));
                dLdOut[base + 2u] = static_cast<float>(scale * (-gx + gy - gz));
                dLdOut[base + 3u] = static_cast<float>(scale * ( gx + gy + gz));
            }
        }
        res.eikonalLoss = static_cast<float>(eikSum / static_cast<double>(eikonalCount));
        res.meanAbsEikonalErr = static_cast<float>(eikAbsErrSum / static_cast<double>(eikonalCount));
    }

    const double sdfLossD = (sdfCount > 0u) ? (sdfSum / static_cast<double>(sdfCount)) : 0.0;
    const double eikLossD = (eikonalCount > 0u) ? (eikSum / static_cast<double>(eikonalCount)) : 0.0;
    res.totalLossDouble = sdfLossD + eikLossD;
    res.totalLoss = static_cast<float>(res.totalLossDouble);
    return res;
}

EikonalGradCheckReport checkEikonalOutputGradients(
    std::span<const float> predictions,
    std::span<const float> sdfTargetsNorm,
    uint32_t sdfCount,
    uint32_t eikonalCount,
    const SdfEikonalLossParams& params,
    double eps,
    double maxRelTol,
    double absFloor)
{
    EikonalGradCheckReport report{};
    const uint32_t total = sdfCount + 4u * eikonalCount;
    if (predictions.size() < total || sdfTargetsNorm.size() < sdfCount) {
        return report;
    }

    std::vector<float> analyticGrad(total, 0.0f);
    (void)computeSdfEikonalLossAndGrad(predictions, sdfTargetsNorm, sdfCount, eikonalCount, params, analyticGrad);

    std::vector<float> perturbed(predictions.begin(), predictions.begin() + total);
    report.passed = true;

    for (uint32_t i = 0; i < total; ++i) {
        const float orig = perturbed[i];
        const float plusVal = static_cast<float>(static_cast<double>(orig) + eps);
        const float minusVal = static_cast<float>(static_cast<double>(orig) - eps);
        const double actualSpan = static_cast<double>(plusVal) - static_cast<double>(minusVal);
        perturbed[i] = plusVal;
        const double lp = computeSdfEikonalLossAndGrad(perturbed, sdfTargetsNorm, sdfCount, eikonalCount, params).totalLossDouble;
        perturbed[i] = minusVal;
        const double lm = computeSdfEikonalLossAndGrad(perturbed, sdfTargetsNorm, sdfCount, eikonalCount, params).totalLossDouble;
        perturbed[i] = orig;

        const double numGrad = (lp - lm) / actualSpan;
        const double anaGrad = static_cast<double>(analyticGrad[i]);
        const double absErr = std::fabs(anaGrad - numGrad);
        const double denom = std::max({std::fabs(anaGrad), std::fabs(numGrad), absFloor});
        const double relErr = absErr / denom;

        report.maxAbsError = std::max(report.maxAbsError, absErr);
        report.maxRelError = std::max(report.maxRelError, relErr);
        report.checkedCount += 1u;

        if (absErr > absFloor && relErr > maxRelTol) {
            report.passed = false;
        }
    }
    return report;
}

EikonalGradCheckReport checkEikonalNetworkParamGradients(
    const cynnl::CpuNetwork& network,
    std::span<const float> packedInputs,
    std::span<const float> sdfTargetsNorm,
    uint32_t sdfCount,
    uint32_t eikonalCount,
    const SdfEikonalLossParams& params,
    uint32_t maxParamsToCheck,
    double eps,
    double maxRelTol,
    double absFloor)
{
    EikonalGradCheckReport report{};
    const uint32_t totalSamples = sdfCount + 4u * eikonalCount;
    if (totalSamples == 0u || packedInputs.size() < static_cast<size_t>(totalSamples) * 3u ||
        sdfTargetsNorm.size() < sdfCount) {
        return report;
    }

    const uint32_t encDim = network.encodedDim();
    const auto& enc = network.encoding();
    const auto& mlp = network.mlp();

    // Forward pass using master FP32 weights
    std::vector<float> encoded(static_cast<size_t>(totalSamples) * encDim, 0.0f);
    std::vector<float> preds(totalSamples, 0.0f);
    cynnl::MlpForwardCache cache;
    enc.forward(packedInputs, network.encMasterParams(), encoded, totalSamples);
    mlp.forwardTrain(encoded, network.mlpMasterParams(), preds, cache, totalSamples, 0u);

    // Analytic output grad from SDF+Eikonal loss
    std::vector<float> dLdOut(totalSamples, 0.0f);
    (void)computeSdfEikonalLossAndGrad(preds, sdfTargetsNorm, sdfCount, eikonalCount, params, dLdOut);

    // Backprop through MLP and Encoding
    std::vector<float> dEncoded(static_cast<size_t>(totalSamples) * encDim, 0.0f);
    std::vector<float> dMlpParams(network.mlpMasterParams().size(), 0.0f);
    std::vector<float> dEncParams(network.encMasterParams().size(), 0.0f);
    mlp.backward(encoded, network.mlpMasterParams(), cache, dLdOut, dMlpParams, dEncoded, 0u);
    if (!dEncParams.empty()) {
        enc.backward(packedInputs, network.encMasterParams(), dEncoded, dEncParams, {}, totalSamples);
    }

    auto evalLossWithParams = [&](std::span<const float> mlpW, std::span<const float> encW) -> double {
        std::vector<float> e(static_cast<size_t>(totalSamples) * encDim, 0.0f);
        std::vector<float> y(totalSamples, 0.0f);
        enc.forward(packedInputs, encW, e, totalSamples);
        mlp.forward(e, mlpW, y, totalSamples, 0u, cynnl::CpuPrecisionMode::Fp32);
        return computeSdfEikonalLossAndGrad(y, sdfTargetsNorm, sdfCount, eikonalCount, params).totalLossDouble;
    };

    std::vector<float> mlpCopy(network.mlpMasterParams().begin(), network.mlpMasterParams().end());
    std::vector<float> encCopy(network.encMasterParams().begin(), network.encMasterParams().end());

    report.passed = true;
    const uint32_t mlpCheckBudget = std::min<uint32_t>(maxParamsToCheck / 2u + 1u, static_cast<uint32_t>(mlpCopy.size()));
    const uint32_t mlpStep = std::max<uint32_t>(1u, static_cast<uint32_t>(mlpCopy.size()) / std::max(mlpCheckBudget, 1u));

    for (size_t idx = 0; idx < mlpCopy.size() && report.checkedCount < mlpCheckBudget; idx += mlpStep) {
        const float orig = mlpCopy[idx];
        mlpCopy[idx] = static_cast<float>(static_cast<double>(orig) + eps);
        const double lp = evalLossWithParams(mlpCopy, encCopy);
        mlpCopy[idx] = static_cast<float>(static_cast<double>(orig) - eps);
        const double lm = evalLossWithParams(mlpCopy, encCopy);
        mlpCopy[idx] = orig;

        const double numGrad = (lp - lm) / (2.0 * eps);
        const double anaGrad = static_cast<double>(dMlpParams[idx]);
        const double absErr = std::fabs(anaGrad - numGrad);
        const double denom = std::max({std::fabs(anaGrad), std::fabs(numGrad), absFloor});
        const double relErr = absErr / denom;

        report.maxAbsError = std::max(report.maxAbsError, absErr);
        report.maxRelError = std::max(report.maxRelError, relErr);
        report.checkedCount += 1u;
        if (absErr > absFloor && relErr > maxRelTol) {
            report.passed = false;
        }
    }

    // Check active (non-zero gradient) encoding parameters as well
    uint32_t encChecked = 0u;
    const uint32_t encBudget = maxParamsToCheck - std::min(maxParamsToCheck, report.checkedCount);
    for (size_t idx = 0; idx < encCopy.size() && encChecked < encBudget; ++idx) {
        if (std::fabs(dEncParams[idx]) < 1e-6f) {
            continue;
        }
        const float orig = encCopy[idx];
        encCopy[idx] = static_cast<float>(static_cast<double>(orig) + eps);
        const double lp = evalLossWithParams(mlpCopy, encCopy);
        encCopy[idx] = static_cast<float>(static_cast<double>(orig) - eps);
        const double lm = evalLossWithParams(mlpCopy, encCopy);
        encCopy[idx] = orig;

        const double numGrad = (lp - lm) / (2.0 * eps);
        const double anaGrad = static_cast<double>(dEncParams[idx]);
        const double absErr = std::fabs(anaGrad - numGrad);
        const double denom = std::max({std::fabs(anaGrad), std::fabs(numGrad), absFloor});
        const double relErr = absErr / denom;

        report.maxAbsError = std::max(report.maxAbsError, absErr);
        report.maxRelError = std::max(report.maxRelError, relErr);
        report.checkedCount += 1u;
        encChecked += 1u;
        if (absErr > absFloor && relErr > maxRelTol) {
            report.passed = false;
        }
    }

    return report;
}

} // namespace cynsdf
