// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsdf/core/analytic_sdf.hpp"
#include "cynsdf/core/asset.hpp"
#include "cynsdf/core/eikonal_loss.hpp"
#include "cynsdf/core/mesh_sdf.hpp"
#include "cynsdf/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>

namespace cynsdf {

enum class BakeBackend : uint8_t {
    Auto = 0, // GPU if Vulkan runtime + device available, else CPU
    Gpu  = 1,
    Cpu  = 2
};

struct BakeOptions {
    SdfPreset preset = SdfPreset::Balanced;
    BakeBackend backend = BakeBackend::Auto;
    cynnl::Activation hiddenActivation = cynnl::Activation::SiLU;

    uint32_t totalSteps = 1800u;
    uint32_t sdfBatchSize = 2048u;
    uint32_t eikonalBatchSize = 512u; // 4 * eikonalBatchSize tetrahedral points appended per step
    float learningRate = 8.0e-3f;
    float encodingLearningRate = 1.5e-2f;
    // Below 1, both rates follow a cosine from their full value down to this fraction of it. Constant
    // by default: the baked weights are already an average over the last steps, and none of the decays
    // tried gave a better surface or volume error.
    float minLearningRateFactor = 1.0f;
    bool enableEma = true;

    // Stratified dataset pool sizes (60% near-surface |d|<0.02, 30% mid-band |d|<0.15, 10% uniform)
    uint32_t samplePoolSize = 393216u;
    float surfaceSampleRatio = 0.60f;
    float midBandSampleRatio = 0.30f;
    float nearSurfaceBandNorm = 0.02f;
    float midBandNorm = 0.15f;

    uint32_t coarseGridResolution = 0u; // 0 = preset default (16 for Tiny, 32 for Balanced/Ultra)
    float boundsPadding = 0.12f;
    uint32_t evalSampleCount = 8192u;   // validation samples for BakeMetrics
    uint64_t seed = 42ull;
    SdfEikonalLossParams lossParams{};
    bool verbose = false;
    std::string vkDeviceFilter;         // optional GPU substring when backend is Gpu/Auto
};

// Stratified sample pool in normalized [0, 1]^3 coordinates.
struct StratifiedSdfDataset {
    std::vector<float> pointsNorm;      // [count * 3]
    std::vector<float> distancesNorm;   // [count]
    uint32_t count = 0;
    uint32_t nearSurfaceCount = 0;
    uint32_t midBandCount = 0;
    uint32_t uniformCount = 0;
};

// Builds a stratified training sample pool (60% near surface |d|<0.02, 30% mid band, 10% uniform)
// from an arbitrary world-space SDF callback (plus optional surface point sampler for meshes).
[[nodiscard]] Result<StratifiedSdfDataset> generateStratifiedDataset(
    const SdfDomain& domain,
    const std::function<float(Vec3 worldPos)>& evalWorldSdf,
    const BakeOptions& options,
    const std::function<Vec3(cynnl::Rng&)>& optionalSurfaceSampler = {});

// Evaluates BakeMetrics (surface MAE/RMSE/Max, volume MAE, Eikonal error, normal error) on CPU.
[[nodiscard]] BakeMetrics evaluateBakedAssetMetrics(
    const SdfAsset& asset,
    const std::function<float(Vec3 worldPos)>& evalWorldSdf,
    uint32_t evalSampleCount = 4096u,
    uint64_t seed = 1337ull);

// Pure C++20 CPU baker (always available, including -DCYNSDF_ENABLE_VULKAN=OFF).
[[nodiscard]] Result<SdfAsset> bakeSdfCpu(
    const std::function<float(Vec3 worldPos)>& evalWorldSdf,
    const Aabb& tightWorldBounds,
    const BakeOptions& options = {},
    const std::function<Vec3(cynnl::Rng&)>& optionalSurfaceSampler = {});

// Unified baker: dispatches GPU (Vulkan/Slang) or CPU according to options.backend.
[[nodiscard]] Result<SdfAsset> bakeSdf(
    const std::function<float(Vec3 worldPos)>& evalWorldSdf,
    const Aabb& tightWorldBounds,
    const BakeOptions& options = {},
    const std::function<Vec3(cynnl::Rng&)>& optionalSurfaceSampler = {});

// Convenience entry points for .obj meshes and built-in analytic scenes.
[[nodiscard]] Result<SdfAsset> bakeMeshSdf(
    const std::filesystem::path& objPath,
    const BakeOptions& options = {},
    MeshSignMode signMode = MeshSignMode::Auto);

[[nodiscard]] Result<SdfAsset> bakeAnalyticSdf(
    AnalyticSceneType scene,
    const BakeOptions& options = {});

} // namespace cynsdf
