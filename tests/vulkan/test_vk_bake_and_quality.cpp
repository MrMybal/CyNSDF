// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/core/analytic_sdf.hpp"
#include "cynsdf/vk/vk_baker.hpp"

#include "../common/decayed_bake.hpp"

#include <cynnl/vk/headless_host.hpp>
#include <doctest/doctest.h>

#include <cstdio>

TEST_CASE("GPU baking of complex scene (arch + torus + overhang) achieves < 0.002 surface MAE") {
    cynnl::vk::HeadlessHostOptions hopts{};
    auto hostRes = cynnl::vk::HeadlessHost::create(hopts);
    REQUIRE(hostRes.ok());
    auto& host = *hostRes.value();

    cynsdf::BakeOptions opts{};
    opts.preset = cynsdf::SdfPreset::Balanced;
    opts.totalSteps = 2200u;
    opts.sdfBatchSize = 4096u;
    opts.eikonalBatchSize = 1024u;
    opts.samplePoolSize = 524288u;
    opts.evalSampleCount = 4096u;
    opts.lossParams.eikonalWeight = 0.03f;
    opts.verbose = true;

    auto res = cynsdf::vk::bakeSdfGpu(
        host.ctx(), host.queue(), host.commandPool(),
        [](cynsdf::Vec3 p) { return cynsdf::evalAnalyticSdf(cynsdf::AnalyticSceneType::CaveOverhangScene, p); },
        cynsdf::analyticSceneBounds(cynsdf::AnalyticSceneType::CaveOverhangScene),
        opts);
    REQUIRE(res.ok());

    const auto& m = res.value().metrics;
    std::printf("  [CaveOverhangScene GPU Bake] surfMAE=%.5f surfRMSE=%.5f eikErr=%.4f normErr=%.2f deg size=%.1f KiB (%.1fx vs 256^3)\n",
                m.surfaceMaeNorm, m.surfaceRmseNorm, m.eikonalMeanAbsErr, m.normalMeanAngleDeg,
                static_cast<double>(m.serializedBytes) / 1024.0, m.compressionVs256Fp16);

    CHECK(m.surfaceMaeNorm < 0.002f);
    CHECK(m.eikonalMeanAbsErr < 0.12f);
    CHECK(m.normalMeanAngleDeg < 12.0f);
    CHECK(m.compressionVs256Fp16 > 20.0f);
}

TEST_CASE("GPU baking of OrganicGyroid (Ultra 3x64 preset) achieves < 0.002 surface MAE") {
    cynnl::vk::HeadlessHostOptions hopts{};
    auto hostRes = cynnl::vk::HeadlessHost::create(hopts);
    REQUIRE(hostRes.ok());
    auto& host = *hostRes.value();

    cynsdf::BakeOptions opts{};
    opts.preset = cynsdf::SdfPreset::Ultra;
    opts.totalSteps = 2400u;
    opts.sdfBatchSize = 4096u;
    opts.eikonalBatchSize = 1024u;
    opts.samplePoolSize = 524288u;
    opts.evalSampleCount = 4096u;
    opts.lossParams.eikonalWeight = 0.025f;

    auto res = cynsdf::vk::bakeSdfGpu(
        host.ctx(), host.queue(), host.commandPool(),
        [](cynsdf::Vec3 p) { return cynsdf::evalAnalyticSdf(cynsdf::AnalyticSceneType::OrganicGyroid, p); },
        cynsdf::analyticSceneBounds(cynsdf::AnalyticSceneType::OrganicGyroid),
        opts);
    REQUIRE(res.ok());

    const auto& m = res.value().metrics;
    std::printf("  [OrganicGyroid GPU Bake] surfMAE=%.5f eikErr=%.4f normErr=%.2f deg\n",
                m.surfaceMaeNorm, m.eikonalMeanAbsErr, m.normalMeanAngleDeg);

    CHECK(m.surfaceMaeNorm < 0.002f);
    CHECK(m.eikonalMeanAbsErr < 0.15f);
}

TEST_CASE("B5: minLearningRateFactor lowers the learning rates of a GPU bake") {
    cynsdf_test::checkLearningRateDecay(cynsdf::BakeBackend::Gpu);
}
