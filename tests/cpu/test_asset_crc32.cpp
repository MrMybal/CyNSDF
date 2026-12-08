// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/core/analytic_sdf.hpp"
#include "cynsdf/core/asset.hpp"

#include <doctest/doctest.h>

#include <filesystem>
#include <vector>

TEST_CASE("cynsdf .cynsdf serialization round-trip and CRC32 corruption checks") {
    const cynsdf::Aabb bounds = cynsdf::analyticSceneBounds(cynsdf::AnalyticSceneType::Sphere).expandedByFraction(0.1f);
    const cynsdf::SdfDomain domain = cynsdf::SdfDomain::fromBounds(bounds);

    auto gridRes = cynsdf::CoarseGrid3D::buildFromWorldSdf(
        domain, 16u, 16u, 16u,
        [](cynsdf::Vec3 p) { return cynsdf::evalAnalyticSdf(cynsdf::AnalyticSceneType::Sphere, p); });
    REQUIRE(gridRes.ok());

    auto netCfg = cynsdf::makePresetNetworkConfig(cynsdf::SdfPreset::Tiny, cynnl::Activation::SiLU, 123ull);
    auto netRes = cynnl::CpuNetwork::create(netCfg);
    REQUIRE(netRes.ok());

    cynsdf::SdfAsset asset;
    asset.meta.domain = domain;
    asset.meta.preset = cynsdf::SdfPreset::Tiny;
    asset.meta.narrowBandNorm = 0.05f;
    asset.meta.eikonalStepNorm = 0.0025f;
    asset.coarseGrid = std::move(gridRes.value());
    asset.network = std::move(netRes.value());
    asset.metrics.surfaceMaeNorm = 0.0012f;
    asset.metrics.eikonalMeanAbsErr = 0.03f;
    asset.metrics.trainingSteps = 500u;

    auto bytesRes = cynsdf::serializeSdfAsset(asset);
    REQUIRE(bytesRes.ok());
    const auto& bytes = bytesRes.value();

    // Check compression vs 256^3 FP16 (32 MiB) is > 20x for Tiny preset
    CHECK(bytes.size() < cynsdf::kDenseGrid256Fp16Bytes / 20u);

    // Round-trip deserialize
    auto loadedRes = cynsdf::deserializeSdfAsset(bytes);
    REQUIRE(loadedRes.ok());
    const auto& loaded = loadedRes.value();
    CHECK(loaded.meta.preset == cynsdf::SdfPreset::Tiny);
    CHECK(loaded.meta.domain.scale == doctest::Approx(domain.scale));
    CHECK(loaded.coarseGrid.resX() == 16u);
    CHECK(loaded.coarseGrid.sampleWorld({0.0f, 0.0f, 0.0f}) ==
          doctest::Approx(asset.coarseGrid.sampleWorld({0.0f, 0.0f, 0.0f})));
    CHECK(loaded.metrics.surfaceMaeNorm == doctest::Approx(0.0012f));
    CHECK(loaded.metrics.compressionVs256Fp16 > 20.0f);

    // Corrupted header byte -> ChecksumMismatch
    {
        std::vector<uint8_t> bad = bytes;
        bad[16] ^= 0xFFu; // flags/sectionCount
        auto r = cynsdf::deserializeSdfAsset(bad);
        CHECK_FALSE(r.ok());
        CHECK(r.status().code == cynsdf::StatusCode::ChecksumMismatch);
    }

    // Corrupted payload byte -> ChecksumMismatch
    {
        std::vector<uint8_t> bad = bytes;
        bad[bytes.size() - 17] ^= 0x01u;
        auto r = cynsdf::deserializeSdfAsset(bad);
        CHECK_FALSE(r.ok());
        CHECK(r.status().code == cynsdf::StatusCode::ChecksumMismatch);
    }

    // Truncated buffer -> InvalidFormat
    {
        std::vector<uint8_t> trunc(bytes.begin(), bytes.begin() + 100);
        auto r = cynsdf::deserializeSdfAsset(trunc);
        CHECK_FALSE(r.ok());
    }

    // Atomic file save & load
    const auto tmpPath = std::filesystem::temp_directory_path() / "cynsdf_test_roundtrip.cynsdf";
    REQUIRE(cynsdf::saveSdfAssetToFile(asset, tmpPath).ok());
    auto fileRes = cynsdf::loadSdfAssetFromFile(tmpPath);
    REQUIRE(fileRes.ok());
    CHECK(fileRes.value().coarseGrid.voxelCount() == 16u * 16u * 16u);
    std::error_code ec;
    std::filesystem::remove(tmpPath, ec);
}
