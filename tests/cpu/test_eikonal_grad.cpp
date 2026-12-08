// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/core/eikonal_loss.hpp"

#include <doctest/doctest.h>

#include <vector>

TEST_CASE("SDF + 4-point Tetrahedral Eikonal loss output gradients pass central finite-diff check") {
    cynnl::Rng rng(2026ull);
    const uint32_t sdfCount = 32u;
    const uint32_t eikCount = 16u;
    const uint32_t total = sdfCount + 4u * eikCount;

    std::vector<float> preds(total);
    std::vector<float> targets(sdfCount);
    for (uint32_t i = 0; i < total; ++i) {
        preds[i] = rng.nextUniform(-0.4f, 0.4f);
    }
    for (uint32_t i = 0; i < sdfCount; ++i) {
        targets[i] = rng.nextUniform(-0.3f, 0.3f);
    }

    cynsdf::SdfEikonalLossParams params{};
    params.huberDelta = 0.03f;
    params.surfaceWeight = 4.0f;
    params.surfaceBand = 0.05f;
    params.eikonalWeight = 0.1f;
    params.eikonalStep = 0.005f;
    params.eikonalEpsilon = 1e-6f;

    const auto report = cynsdf::checkEikonalOutputGradients(
        preds, targets, sdfCount, eikCount, params, 1e-4, 5e-3, 1e-5);
    INFO("maxAbsError=" << report.maxAbsError << " maxRelError=" << report.maxRelError);
    CHECK(report.checkedCount == total);
    CHECK(report.passed);
}

TEST_CASE("End-to-end CyNNL MultiResHashGrid3D + SiLU MLP parameter gradients pass Eikonal finite-diff check") {
    cynnl::NetworkConfig cfg = cynsdf::makePresetNetworkConfig(cynsdf::SdfPreset::Tiny, cynnl::Activation::SiLU, 77ull);
    // Keep encoding small for fast exact finite-diff testing
    cfg.encoding = cynnl::EncodingConfig::makeHashGrid3D(4u, 2u, 4u, 1.5f, 10u);
    cfg.mlp.hiddenWidth = 16u;
    cfg.mlp.hiddenLayers = 2u;

    auto netRes = cynnl::CpuNetwork::create(cfg);
    REQUIRE(netRes.ok());

    cynnl::Rng rng(999ull);
    const uint32_t sdfCount = 12u;
    const uint32_t eikCount = 6u;

    std::vector<float> sdfPts(sdfCount * 3u);
    std::vector<float> sdfTgt(sdfCount);
    std::vector<float> eikCenters(eikCount * 3u);
    for (float& v : sdfPts) v = rng.nextUniform(0.05f, 0.95f);
    for (float& v : sdfTgt) v = rng.nextUniform(-0.25f, 0.25f);
    for (float& v : eikCenters) v = rng.nextUniform(0.10f, 0.90f);

    cynsdf::SdfEikonalLossParams params{};
    params.huberDelta = 0.05f;
    params.eikonalWeight = 0.15f;
    params.eikonalStep = 0.01f;
    params.eikonalEpsilon = 1e-6f;

    std::vector<float> packedInputs;
    cynsdf::packEikonalBatchInputs(sdfPts, sdfCount, eikCenters, eikCount, params.eikonalStep, packedInputs);

    const auto report = cynsdf::checkEikonalNetworkParamGradients(
        netRes.value(), packedInputs, sdfTgt, sdfCount, eikCount, params, 48u, 1e-3, 2e-2, 2e-4);
    INFO("checked=" << report.checkedCount
         << " maxAbsError=" << report.maxAbsError
         << " maxRelError=" << report.maxRelError);
    CHECK(report.checkedCount >= 24u);
    CHECK(report.passed);
}
