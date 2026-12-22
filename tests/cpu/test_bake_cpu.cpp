// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/bake/baker.hpp"
#include "cynsdf/core/cpu_session.hpp"

#include "../common/decayed_bake.hpp"

#include <doctest/doctest.h>

TEST_CASE("CPU baker converges on Torus with accurate surface and Eikonal property") {
    cynsdf::BakeOptions opts{};
    opts.preset = cynsdf::SdfPreset::Tiny;
    opts.backend = cynsdf::BakeBackend::Cpu;
    opts.totalSteps = 350u;
    opts.sdfBatchSize = 512u;
    opts.eikonalBatchSize = 128u;
    opts.samplePoolSize = 24576u;
    opts.evalSampleCount = 2048u;
    opts.coarseGridResolution = 16u;
    opts.lossParams.eikonalWeight = 0.08f;

    auto res = cynsdf::bakeAnalyticSdf(cynsdf::AnalyticSceneType::Torus, opts);
    REQUIRE(res.ok());
    const auto& asset = res.value();

    INFO("Surface MAE=" << asset.metrics.surfaceMaeNorm
         << " Volume MAE=" << asset.metrics.volumeMaeNorm
         << " Eikonal |grad-1|=" << asset.metrics.eikonalMeanAbsErr
         << " Normal err(deg)=" << asset.metrics.normalMeanAngleDeg
         << " Compression vs 256^3=" << asset.metrics.compressionVs256Fp16 << "x");

    // Surface accuracy and Eikonal ||grad d|| ~= 1 check
    CHECK(asset.metrics.surfaceMaeNorm < 0.01f);
    CHECK(asset.metrics.eikonalMeanAbsErr < 0.15f);
    CHECK(asset.metrics.normalMeanAngleDeg < 12.0f);
    CHECK(asset.metrics.compressionVs256Fp16 > 25.0f);

    // Serialize + reload parity
    auto bytesRes = cynsdf::serializeSdfAsset(asset);
    REQUIRE(bytesRes.ok());
    auto reloadedRes = cynsdf::deserializeSdfAsset(bytesRes.value());
    REQUIRE(reloadedRes.ok());

    auto sOrig = cynsdf::CpuSdfSession::create(std::move(res.value()));
    auto sLoad = cynsdf::CpuSdfSession::create(std::move(reloadedRes.value()));
    REQUIRE(sOrig.ok());
    REQUIRE(sLoad.ok());

    const cynsdf::Vec3 probe{0.52f, 0.20f, 0.0f};
    const float d0 = sOrig.value().evalDistance(probe, false, cynnl::CpuPrecisionMode::Fp16Emulated);
    const float d1 = sLoad.value().evalDistance(probe, false, cynnl::CpuPrecisionMode::Fp16Emulated);
    CHECK(d0 == doctest::Approx(d1).epsilon(1e-3f));
}

TEST_CASE("B5: minLearningRateFactor lowers the learning rates of a CPU bake") {
    cynsdf_test::checkLearningRateDecay(cynsdf::BakeBackend::Cpu);
}
