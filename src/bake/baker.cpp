// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/bake/baker.hpp"
#include "cynsdf/core/cpu_session.hpp"

#include "learning_rate.hpp"

#if CYNSDF_HAS_VULKAN_BAKER
#include "cynsdf/vk/vk_baker.hpp"
#endif

#include <cynnl/core/thread_pool.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace cynsdf {

namespace {

constexpr float kTwoPi = 6.28318530717958647692f;

} // namespace

Result<StratifiedSdfDataset> generateStratifiedDataset(
    const SdfDomain& domain,
    const std::function<float(Vec3 worldPos)>& evalWorldSdf,
    const BakeOptions& options,
    const std::function<Vec3(cynnl::Rng&)>& optionalSurfaceSampler)
{
    if (!domain.valid() || !evalWorldSdf) {
        return Status::error(StatusCode::InvalidArgument, "generateStratifiedDataset: invalid domain or SDF");
    }

    const uint32_t targetTotal = std::max(options.samplePoolSize, 1024u);
    const float rSurf = std::clamp(options.surfaceSampleRatio, 0.0f, 1.0f);
    const float rMid = std::clamp(options.midBandSampleRatio, 0.0f, 1.0f - rSurf);
    const uint32_t wantSurf = static_cast<uint32_t>(std::round(static_cast<double>(targetTotal) * rSurf));
    const uint32_t wantMid = static_cast<uint32_t>(std::round(static_cast<double>(targetTotal) * rMid));
    const uint32_t wantUnif = targetTotal - wantSurf - wantMid;

    StratifiedSdfDataset ds;
    ds.pointsNorm.resize(static_cast<size_t>(targetTotal) * 3u);
    ds.distancesNorm.resize(targetTotal);
    ds.count = targetTotal;
    ds.nearSurfaceCount = wantSurf;
    ds.midBandCount = wantMid;
    ds.uniformCount = wantUnif;

    const Vec3 bMin = domain.bounds.min;
    const Vec3 bExt = domain.bounds.extent();

    // Helper: project a random point toward the surface via 2 Newton-like SDF steps (using tetrahedral grad)
    auto samplePerturbed = [&](cynnl::Rng& rng, float targetBandNorm) -> std::pair<Vec3, float> {
        Vec3 p{};
        if (optionalSurfaceSampler) {
            const Vec3 surfP = optionalSurfaceSampler(rng);
            // Random Gaussian-like isotropic offset within targetBandNorm * domain.scale
            const float u1 = std::max(rng.nextUniform01(), 1e-6f);
            const float u2 = rng.nextUniform01();
            const float u3 = rng.nextUniform01();
            const float z = 2.0f * u2 - 1.0f;
            const float rHor = std::sqrt(std::max(1.0f - z * z, 0.0f));
            const float phi = kTwoPi * u3;
            const Vec3 dir{rHor * std::cos(phi), rHor * std::sin(phi), z};
            const float mag = targetBandNorm * domain.scale * std::pow(u1, 0.65f);
            p = clampVec(surfP + dir * mag, domain.bounds.min, domain.bounds.max);
            return {p, domain.worldToNormDist(evalWorldSdf(p))};
        }

        // General implicit SDF: rejection + Newton surface projection
        const float epsW = 1.5e-3f * domain.scale;
        Vec3 bestP{};
        float bestAbsD = 1e9f;
        float bestD = 0.0f;

        for (uint32_t attempt = 0; attempt < 8u; ++attempt) {
            p = bMin + Vec3{rng.nextUniform01(), rng.nextUniform01(), rng.nextUniform01()} * bExt;
            float dW = evalWorldSdf(p);
            for (uint32_t iter = 0; iter < 3u; ++iter) {
                const float dN = domain.worldToNormDist(dW);
                if (std::fabs(dN) <= targetBandNorm) {
                    return {p, dN};
                }
                // Tetrahedral gradient for fast projection onto zero level-set
                Vec3 g{0.0f};
                for (uint32_t m = 0; m < 4u; ++m) {
                    g = g + kTetraOffsets[m] * evalWorldSdf(p + kTetraOffsets[m] * epsW);
                }
                const float gLen = length(g);
                if (gLen < 1e-6f) break;
                const Vec3 gradDir = g * (1.0f / gLen);
                // Step toward zero level-set + jitter inside targetBandNorm
                const float jitter = rng.nextUniform(-targetBandNorm, targetBandNorm) * domain.scale;
                p = clampVec(p - gradDir * (dW - jitter), domain.bounds.min, domain.bounds.max);
                dW = evalWorldSdf(p);
            }
            const float dN = domain.worldToNormDist(dW);
            if (std::fabs(dN) < bestAbsD) {
                bestAbsD = std::fabs(dN);
                bestP = p;
                bestD = dN;
            }
            if (bestAbsD <= targetBandNorm) {
                return {bestP, bestD};
            }
        }
        return {bestP, bestD};
    };

    // Parallel generation across deterministic per-chunk RNG streams
    constexpr uint32_t kChunk = 256u;
    const uint32_t numChunks = (targetTotal + kChunk - 1u) / kChunk;

    cynnl::parallelFor(numChunks, [&](uint32_t chunkBegin, uint32_t chunkEnd, uint32_t) {
        for (uint32_t chunkIdx = chunkBegin; chunkIdx < chunkEnd; ++chunkIdx) {
            const uint32_t start = chunkIdx * kChunk;
            const uint32_t end = std::min(start + kChunk, targetTotal);
            cynnl::Rng rng(options.seed ^ (0x9e3779b97f4a7c15ull * static_cast<uint64_t>(chunkIdx + 1u)));

            for (uint32_t i = start; i < end; ++i) {
                Vec3 pWorld{};
                float dNorm = 0.0f;
                if (i < wantSurf) {
                    auto [pw, dn] = samplePerturbed(rng, options.nearSurfaceBandNorm);
                    pWorld = pw;
                    dNorm = dn;
                } else if (i < wantSurf + wantMid) {
                    auto [pw, dn] = samplePerturbed(rng, options.midBandNorm);
                    pWorld = pw;
                    dNorm = dn;
                } else {
                    pWorld = bMin + Vec3{rng.nextUniform01(), rng.nextUniform01(), rng.nextUniform01()} * bExt;
                    dNorm = domain.worldToNormDist(evalWorldSdf(pWorld));
                }
                const Vec3 pn = domain.worldToNorm(pWorld);
                ds.pointsNorm[3u * i + 0u] = std::clamp(pn.x, 0.0f, 1.0f);
                ds.pointsNorm[3u * i + 1u] = std::clamp(pn.y, 0.0f, 1.0f);
                ds.pointsNorm[3u * i + 2u] = std::clamp(pn.z, 0.0f, 1.0f);
                ds.distancesNorm[i] = std::isfinite(dNorm) ? dNorm : 0.0f;
            }
        }
    }, 1u);

    return ds;
}

BakeMetrics evaluateBakedAssetMetrics(
    const SdfAsset& asset,
    const std::function<float(Vec3 worldPos)>& evalWorldSdf,
    uint32_t evalSampleCount,
    uint64_t seed)
{
    BakeMetrics m{};
    if (!asset.valid() || !evalWorldSdf || evalSampleCount == 0u) {
        return m;
    }

    const SdfDomain& dom = asset.meta.domain;
    const uint32_t half = evalSampleCount / 2u;
    const uint32_t volCount = evalSampleCount - half;

    // Build half near-surface + half uniform volume evaluation points
    BakeOptions tmpOpts{};
    tmpOpts.samplePoolSize = std::max(evalSampleCount, 1024u);
    tmpOpts.surfaceSampleRatio = 0.5f;
    tmpOpts.midBandSampleRatio = 0.0f;
    tmpOpts.nearSurfaceBandNorm = 0.02f;
    tmpOpts.seed = seed;

    auto dsRes = generateStratifiedDataset(dom, evalWorldSdf, tmpOpts);
    if (!dsRes.ok()) {
        return m;
    }
    const auto& ds = dsRes.value();
    const uint32_t n = std::min(evalSampleCount, ds.count);

    // Evaluate neural predictions in FP32 (EMA)
    std::vector<float> preds(n, 0.0f);
    asset.network.infer(
        std::span<const float>(ds.pointsNorm.data(), static_cast<size_t>(n) * 3u),
        preds, n, /*useEmaWeights=*/true, cynnl::CpuPrecisionMode::Fp32, 0u);

    double surfAbsSum = 0.0;
    double surfSqSum = 0.0;
    double surfMax = 0.0;
    uint32_t surfN = 0u;

    double volAbsSum = 0.0;
    uint32_t volN = 0u;

    for (uint32_t i = 0; i < n; ++i) {
        const double err = std::fabs(static_cast<double>(preds[i]) - static_cast<double>(ds.distancesNorm[i]));
        if (std::fabs(ds.distancesNorm[i]) < 0.025f) {
            surfAbsSum += err;
            surfSqSum += err * err;
            surfMax = std::max(surfMax, err);
            surfN += 1u;
        }
        volAbsSum += err;
        volN += 1u;
    }

    if (surfN > 0u) {
        m.surfaceMaeNorm = static_cast<float>(surfAbsSum / static_cast<double>(surfN));
        m.surfaceRmseNorm = static_cast<float>(std::sqrt(surfSqSum / static_cast<double>(surfN)));
        m.surfaceMaxErrNorm = static_cast<float>(surfMax);
    }
    if (volN > 0u) {
        m.volumeMaeNorm = static_cast<float>(volAbsSum / static_cast<double>(volN));
    }

    // Evaluate Eikonal | ||grad|| - 1 | and normal angular error near surface on up to 1024 points
    const uint32_t eikCount = std::min<uint32_t>(1024u, n);
    const float h = asset.meta.eikonalStepNorm;
    std::vector<float> tetraIn;
    packEikonalBatchInputs({}, 0u,
                           std::span<const float>(ds.pointsNorm.data(), static_cast<size_t>(eikCount) * 3u),
                           eikCount, h, tetraIn);
    std::vector<float> tetraOut(static_cast<size_t>(eikCount) * 4u, 0.0f);
    asset.network.infer(tetraIn, tetraOut, eikCount * 4u, /*useEmaWeights=*/true, cynnl::CpuPrecisionMode::Fp32, 0u);

    double eikErrSum = 0.0;
    double angleSumDeg = 0.0;
    uint32_t angleCount = 0u;
    const float inv4h = 1.0f / (4.0f * h);
    const float epsW = h * dom.scale;

    for (uint32_t j = 0; j < eikCount; ++j) {
        const float y0 = tetraOut[4u * j + 0u];
        const float y1 = tetraOut[4u * j + 1u];
        const float y2 = tetraOut[4u * j + 2u];
        const float y3 = tetraOut[4u * j + 3u];
        const Vec3 g{
            ( y0 - y1 - y2 + y3) * inv4h,
            (-y0 - y1 + y2 + y3) * inv4h,
            (-y0 + y1 - y2 + y3) * inv4h
        };
        const float gLen = length(g);
        eikErrSum += std::fabs(static_cast<double>(gLen) - 1.0);

        if (std::fabs(ds.distancesNorm[j]) < 0.025f && gLen > 1e-4f) {
            const Vec3 pn{ds.pointsNorm[3u * j + 0u], ds.pointsNorm[3u * j + 1u], ds.pointsNorm[3u * j + 2u]};
            const Vec3 pw = dom.normToWorld(pn);
            Vec3 gtG{0.0f};
            for (uint32_t t = 0; t < 4u; ++t) {
                gtG = gtG + kTetraOffsets[t] * evalWorldSdf(pw + kTetraOffsets[t] * epsW);
            }
            if (lengthSq(gtG) > 1e-10f) {
                const float cosA = std::clamp(dot(normalize(g), normalize(gtG)), -1.0f, 1.0f);
                angleSumDeg += static_cast<double>(std::acos(cosA)) * (180.0 / 3.14159265358979323846);
                angleCount += 1u;
            }
        }
    }
    m.eikonalMeanAbsErr = static_cast<float>(eikErrSum / static_cast<double>(eikCount));
    if (angleCount > 0u) {
        m.normalMeanAngleDeg = static_cast<float>(angleSumDeg / static_cast<double>(angleCount));
    }

    (void)half;
    (void)volCount;
    return m;
}

Result<SdfAsset> bakeSdfCpu(
    const std::function<float(Vec3 worldPos)>& evalWorldSdf,
    const Aabb& tightWorldBounds,
    const BakeOptions& options,
    const std::function<Vec3(cynnl::Rng&)>& optionalSurfaceSampler)
{
    if (!evalWorldSdf || !tightWorldBounds.valid()) {
        return Status::error(StatusCode::InvalidArgument, "bakeSdfCpu: invalid SDF callback or bounds");
    }

    const auto t0 = std::chrono::steady_clock::now();

    const Aabb paddedBounds = tightWorldBounds.expandedByFraction(options.boundsPadding);
    const SdfDomain domain = SdfDomain::fromBounds(paddedBounds);

    // 1. Build CoarseGrid3D
    const uint32_t coarseRes = (options.coarseGridResolution > 0u)
                                   ? options.coarseGridResolution
                                   : defaultCoarseGridResolution(options.preset);
    auto coarseResObj = CoarseGrid3D::buildFromWorldSdf(domain, coarseRes, coarseRes, coarseRes, evalWorldSdf);
    if (!coarseResObj.ok()) {
        return coarseResObj.status();
    }

    // 2. Generate stratified training sample pool (60% near-surface, 30% mid-band, 10% uniform)
    auto dsRes = generateStratifiedDataset(domain, evalWorldSdf, options, optionalSurfaceSampler);
    if (!dsRes.ok()) {
        return dsRes.status();
    }
    const auto& ds = dsRes.value();

    // 3. Create CyNNL 0.4.0 CpuNetwork
    cynnl::NetworkConfig netCfg = makePresetNetworkConfig(options.preset, options.hiddenActivation, options.seed);
    netCfg.optimizer.learningRate = options.learningRate;
    netCfg.optimizer.encodingLearningRate = options.encodingLearningRate;
    netCfg.ema.enabled = options.enableEma;
    if (options.totalSteps < 500u && options.totalSteps > 0u) {
        netCfg.ema.decay = std::min(netCfg.ema.decay, std::max(0.90f, 1.0f - 6.0f / static_cast<float>(options.totalSteps)));
    }

    auto netRes = cynnl::CpuNetwork::create(netCfg);
    if (!netRes.ok()) {
        return netRes.status();
    }
    cynnl::CpuNetwork net = std::move(netRes.value());

    const uint32_t sdfB = std::min(options.sdfBatchSize, ds.count);
    const uint32_t eikB = options.eikonalBatchSize;
    const uint32_t totalB = sdfB + 4u * eikB;

    auto wsRes = cynnl::CpuInferWorkspace::create(net, totalB);
    if (!wsRes.ok()) {
        return wsRes.status();
    }
    cynnl::CpuInferWorkspace ws = std::move(wsRes.value());

    std::vector<float> batchSdfPts(static_cast<size_t>(sdfB) * 3u);
    std::vector<float> batchSdfTgt(sdfB);
    std::vector<float> batchEikCenters(static_cast<size_t>(eikB) * 3u);
    std::vector<float> packedInputs;
    std::vector<float> preds(totalB);
    std::vector<float> dLdOut(totalB);

    cynnl::Rng rng(options.seed ^ 0x517CC1B727220A95ull);

    // Continues the training of `net` in a network with other learning rates
    float currentFactor = 1.0f;
    auto changeLearningRate = [&](float factor) -> Status {
        if (factor == currentFactor) {
            return Status::success();
        }
        auto next = cynnl::CpuNetwork::create(detail::withLearningRate(netCfg, factor));
        if (!next.ok()) {
            return next.status();
        }
        detail::moveTraining(net, next.value());
        net = std::move(next.value());
        currentFactor = factor;
        return Status::success();
    };
    const auto stages = detail::learningRateStages(options.totalSteps, options.minLearningRateFactor);
    size_t nextStage = 0u;

    for (uint32_t step = 0; step < options.totalSteps; ++step) {
        if (nextStage < stages.size() && step == stages[nextStage].firstStep) {
            if (auto st = changeLearningRate(stages[nextStage++].factor); !st.ok()) {
                return st;
            }
        }
        // Sample random mini-batch from stratified pool
        for (uint32_t i = 0; i < sdfB; ++i) {
            const uint32_t idx = rng.nextU32() % ds.count;
            batchSdfPts[3u * i + 0u] = ds.pointsNorm[3u * idx + 0u];
            batchSdfPts[3u * i + 1u] = ds.pointsNorm[3u * idx + 1u];
            batchSdfPts[3u * i + 2u] = ds.pointsNorm[3u * idx + 2u];
            batchSdfTgt[i] = ds.distancesNorm[idx];
        }
        // Half Eikonal points from pool (near-surface focus), half uniform volume
        for (uint32_t j = 0; j < eikB; ++j) {
            if ((j & 1u) == 0u) {
                const uint32_t idx = rng.nextU32() % ds.count;
                batchEikCenters[3u * j + 0u] = ds.pointsNorm[3u * idx + 0u];
                batchEikCenters[3u * j + 1u] = ds.pointsNorm[3u * idx + 1u];
                batchEikCenters[3u * j + 2u] = ds.pointsNorm[3u * idx + 2u];
            } else {
                batchEikCenters[3u * j + 0u] = rng.nextUniform01();
                batchEikCenters[3u * j + 1u] = rng.nextUniform01();
                batchEikCenters[3u * j + 2u] = rng.nextUniform01();
            }
        }

        packEikonalBatchInputs(batchSdfPts, sdfB, batchEikCenters, eikB,
                               options.lossParams.eikonalStep, packedInputs);

        // Forward with master FP32 weights (matching trainStepFromOutputGrad forward pass)
        if (auto st = net.infer(packedInputs, preds, totalB, ws, /*useEmaWeights=*/false, 0u,
                                cynnl::CpuPrecisionMode::Fp32); !st.ok()) {
            return st;
        }

        const auto lossRes = computeSdfEikonalLossAndGrad(
            preds, batchSdfTgt, sdfB, eikB, options.lossParams, dLdOut);

        auto stepRes = net.trainStepFromOutputGrad(packedInputs, dLdOut, totalB, 0u, 1.0f, lossRes.totalLoss);
        if (!stepRes.ok() && stepRes.status().code != StatusCode::OutOfRange) {
            return stepRes.status();
        }

        if (options.verbose && (step == 0u || (step + 1u) % 200u == 0u || step + 1u == options.totalSteps)) {
            std::printf("[cynsdf-bake CPU] step %4u/%u | loss=%.6f (sdf=%.6f eik=%.6f |eikErr|=%.4f)\n",
                        step + 1u, options.totalSteps, lossRes.totalLoss,
                        lossRes.sdfLoss, lossRes.eikonalLoss, lossRes.meanAbsEikonalErr);
        }
    }

    if (auto st = changeLearningRate(1.0f); !st.ok()) { // the asset keeps the rates of the options
        return st;
    }

    // Fold EMA weights into master so compact serialization (without WEMA/EEMA) preserves EMA quality.
    if (net.config().ema.enabled) {
        net.mlpMasterParams() = net.mlpEmaParams();
        net.encMasterParams() = net.encEmaParams();
        net.syncDerivedWeights();
    }

    const auto t1 = std::chrono::steady_clock::now();
    const float bakeMs = std::chrono::duration<float, std::milli>(t1 - t0).count();

    SdfAsset asset;
    asset.meta.domain = domain;
    asset.meta.preset = options.preset;
    asset.meta.narrowBandNorm = std::max(0.04f, coarseResObj.value().cellHalfDiagNorm() * 1.5f);
    asset.meta.eikonalStepNorm = options.lossParams.eikonalStep;
    asset.coarseGrid = std::move(coarseResObj.value());
    asset.network = std::move(net);

    asset.metrics = evaluateBakedAssetMetrics(asset, evalWorldSdf, options.evalSampleCount, options.seed ^ 0xBEEFull);
    asset.metrics.trainingSteps = options.totalSteps;
    asset.metrics.bakeTimeMs = bakeMs;

    if (auto bytesRes = serializeSdfAsset(asset); bytesRes.ok()) {
        asset.updateCompressionMetrics(bytesRes.value().size());
    }
    return asset;
}

Result<SdfAsset> bakeSdf(
    const std::function<float(Vec3 worldPos)>& evalWorldSdf,
    const Aabb& tightWorldBounds,
    const BakeOptions& options,
    const std::function<Vec3(cynnl::Rng&)>& optionalSurfaceSampler)
{
    if (options.backend == BakeBackend::Cpu) {
        return bakeSdfCpu(evalWorldSdf, tightWorldBounds, options, optionalSurfaceSampler);
    }
#if CYNSDF_HAS_VULKAN_BAKER
    auto gpuRes = vk::bakeSdfGpuAuto(evalWorldSdf, tightWorldBounds, options, optionalSurfaceSampler);
    if (gpuRes.ok() || options.backend == BakeBackend::Gpu) {
        return gpuRes;
    }
    if (options.verbose) {
        std::printf("[cynsdf-bake] GPU backend unavailable (%s), falling back to CPU.\n",
                    gpuRes.status().message.c_str());
    }
#else
    if (options.backend == BakeBackend::Gpu) {
        return Status::error(StatusCode::Unsupported,
                             "CyNSDF was built with CYNSDF_ENABLE_VULKAN=OFF; GPU baking unavailable");
    }
#endif
    return bakeSdfCpu(evalWorldSdf, tightWorldBounds, options, optionalSurfaceSampler);
}

Result<SdfAsset> bakeMeshSdf(
    const std::filesystem::path& objPath,
    const BakeOptions& options,
    MeshSignMode signMode)
{
    auto meshRes = loadObjFromFile(objPath);
    if (!meshRes.ok()) {
        return meshRes.status();
    }
    auto evalRes = MeshSdfEvaluator::create(std::move(meshRes.value()), signMode);
    if (!evalRes.ok()) {
        return evalRes.status();
    }
    const auto& eval = evalRes.value();
    if (eval.reorientedTriangleCount() > 0u) {
        std::fprintf(stderr, "[cynsdf-bake] warning: %u of %u triangles faced inward and were turned over (%s)\n",
                     eval.reorientedTriangleCount(), eval.mesh().triangleCount(), objPath.string().c_str());
    }
    return bakeSdf(
        [&eval](Vec3 p) { return eval.signedDistance(p); },
        eval.bounds(),
        options,
        [&eval](cynnl::Rng& rng) { return eval.sampleSurfacePoint(rng); });
}

Result<SdfAsset> bakeAnalyticSdf(AnalyticSceneType scene, const BakeOptions& options) {
    return bakeSdf(
        [scene](Vec3 p) { return evalAnalyticSdf(scene, p); },
        analyticSceneBounds(scene),
        options);
}

} // namespace cynsdf
