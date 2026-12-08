// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsdf/bake/baker.hpp"
#include "cynsdf/vk/shader_source.hpp"

#include <cynnl/vk/context.hpp>

#include <functional>

namespace cynsdf::vk {

// GPU baker using an externally owned VkContext + queue + cmdPool (engine-friendly, zero device creation).
// Uses CyNNL 0.4.0 split forward/backward (recordTrainForward -> Slang Eikonal loss -> recordTrainBackward).
[[nodiscard]] Result<SdfAsset> bakeSdfGpu(
    const cynnl::vk::VkContext& ctx,
    VkQueue queue,
    VkCommandPool cmdPool,
    const std::function<float(Vec3 worldPos)>& evalWorldSdf,
    const Aabb& tightWorldBounds,
    const BakeOptions& options = {},
    const std::function<Vec3(cynnl::Rng&)>& optionalSurfaceSampler = {},
    const IShaderBinarySource* shaderSource = nullptr);

// Convenience GPU baker that creates a temporary cynnl::vk::HeadlessHost (for CLI & standalone bakeSdf()).
[[nodiscard]] Result<SdfAsset> bakeSdfGpuAuto(
    const std::function<float(Vec3 worldPos)>& evalWorldSdf,
    const Aabb& tightWorldBounds,
    const BakeOptions& options = {},
    const std::function<Vec3(cynnl::Rng&)>& optionalSurfaceSampler = {});

} // namespace cynsdf::vk
