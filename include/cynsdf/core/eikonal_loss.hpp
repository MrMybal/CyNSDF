// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsdf/core/types.hpp"

#include <cynnl/core/network.hpp>

#include <cstdint>
#include <span>
#include <vector>

namespace cynsdf {

// ---------------------------------------------------------------------------
// Combined SDF Reconstruction + 4-Point Tetrahedral Eikonal Loss
//
// Designed for CyNNL 0.4.0 split forward/backward training (ZERO changes to CyNNL):
//   A single forward/backward batch contains N = sdfCount + 4 * eikonalCount inputs:
//     [0 .. sdfCount)                           : SDF sample points p_i
//     [sdfCount + 4*j .. sdfCount + 4*j + 3]    : 4 regular tetrahedral vertices around q_j:
//                                                 q_j + h * k_m
//
//   Loss:
//     L_sdf = (1 / B) * sum_i w(d_i) * Huber_delta(y_i - d_i)
//             with w(d) = 1 + surfaceWeight * exp(-|d| / surfaceBand)
//     L_eik = (eikonalWeight / E) * sum_j (sqrt(||g_j||^2 + eps) - 1)^2
//             where g_j = (1 / (4*h)) * sum_{m=0..3} k_m * y_{j,m}
//
//   Analytical output gradients dL/dy_s are exact for both MLP and HashGrid3D parameters!
// ---------------------------------------------------------------------------
struct SdfEikonalLossParams {
    float huberDelta = 0.006f;     // Huber transition delta in normalized distance units
    float surfaceWeight = 6.0f;    // Extra weight multiplier right at the zero level-set
    float surfaceBand = 0.04f;     // Exponential decay width around |d| == 0
    float eikonalWeight = 0.03f;   // lambda_eik
    float eikonalStep = 0.0025f;   // Tetrahedral finite-difference half-step h in [0,1]^3
    float eikonalEpsilon = 1e-8f;  // Smoothing epsilon inside sqrt(||g||^2 + eps)
};

struct SdfEikonalLossResult {
    float totalLoss = 0.0f;
    float sdfLoss = 0.0f;
    float eikonalLoss = 0.0f;
    float meanAbsEikonalErr = 0.0f; // mean | ||g_j|| - 1 | over the Eikonal samples
    double totalLossDouble = 0.0;   // full double precision total loss (for exact finite-diff checks)
};

// The 4 regular tetrahedral offset directions:
//   k0 = (+1, -1, -1), k1 = (-1, -1, +1), k2 = (-1, +1, -1), k3 = (+1, +1, +1)
inline constexpr std::array<Vec3, 4> kTetraOffsets = {{
    { 1.0f, -1.0f, -1.0f},
    {-1.0f, -1.0f,  1.0f},
    {-1.0f,  1.0f, -1.0f},
    { 1.0f,  1.0f,  1.0f}
}};

// Packs B SDF points (3*B floats) + 4*E tetrahedral vertices around E centers (3*E floats,
// clamped to [h, 1-h]^3 for exact symmetry) into outInputs of size 3 * (B + 4*E).
void packEikonalBatchInputs(std::span<const float> sdfPointsNorm,
                            uint32_t sdfCount,
                            std::span<const float> eikonalCentersNorm,
                            uint32_t eikonalCount,
                            float eikonalStep,
                            std::vector<float>& outPackedInputs);

// Computes exact combined SDF + Eikonal loss and writes exact dL/dOut[0 .. sdfCount + 4*eikonalCount).
// If dLdOut is empty, only computes the loss metrics.
[[nodiscard]] SdfEikonalLossResult computeSdfEikonalLossAndGrad(
    std::span<const float> predictions,
    std::span<const float> sdfTargetsNorm,
    uint32_t sdfCount,
    uint32_t eikonalCount,
    const SdfEikonalLossParams& params,
    std::span<float> dLdOut = {}) noexcept;

// Finite-difference gradient check report.
struct EikonalGradCheckReport {
    bool passed = false;
    double maxAbsError = 0.0;
    double maxRelError = 0.0;
    uint32_t checkedCount = 0;
};

// Verifies analytical dL/dOut from computeSdfEikonalLossAndGrad() against central finite differences.
[[nodiscard]] EikonalGradCheckReport checkEikonalOutputGradients(
    std::span<const float> predictions,
    std::span<const float> sdfTargetsNorm,
    uint32_t sdfCount,
    uint32_t eikonalCount,
    const SdfEikonalLossParams& params,
    double eps = 1e-4,
    double maxRelTol = 1e-2,
    double absFloor = 1e-4);

// Verifies end-to-end parameter gradients of a CyNNL CpuNetwork (MLP + HashGrid3D) trained with
// computeSdfEikonalLossAndGrad() against central finite differences on sampled parameters.
[[nodiscard]] EikonalGradCheckReport checkEikonalNetworkParamGradients(
    const cynnl::CpuNetwork& network,
    std::span<const float> packedInputs,
    std::span<const float> sdfTargetsNorm,
    uint32_t sdfCount,
    uint32_t eikonalCount,
    const SdfEikonalLossParams& params,
    uint32_t maxParamsToCheck = 64u,
    double eps = 1e-3,
    double maxRelTol = 2e-2,
    double absFloor = 1e-4);

} // namespace cynsdf
