// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsdf/core/types.hpp"

#include <cstdint>
#include <string_view>

namespace cynsdf {

// Built-in complex analytic 3D signed distance fields for testing, baking & benchmarking.
enum class AnalyticSceneType : uint8_t {
    Sphere = 0,
    Torus = 1,
    PiercedBoxArch = 2,    // Rounded box with carved cylindrical arch & doorway
    OrganicGyroid = 3,     // Sphere intersected with bounded smooth gyroid cavern
    CaveOverhangScene = 4  // Multi-object scene: pierced arch + hovering torus + cave overhang
};

[[nodiscard]] constexpr const char* analyticSceneName(AnalyticSceneType type) noexcept {
    switch (type) {
    case AnalyticSceneType::Sphere:            return "sphere";
    case AnalyticSceneType::Torus:             return "torus";
    case AnalyticSceneType::PiercedBoxArch:    return "arch";
    case AnalyticSceneType::OrganicGyroid:     return "gyroid";
    case AnalyticSceneType::CaveOverhangScene: return "cave_scene";
    }
    return "unknown";
}

[[nodiscard]] Result<AnalyticSceneType> parseAnalyticSceneName(std::string_view name);

// Evaluates exact (or tight Lipschitz <= 1) world-space signed distance for a built-in scene.
[[nodiscard]] float evalAnalyticSdf(AnalyticSceneType type, Vec3 p) noexcept;

// Tetrahedral numerical normal of an analytic SDF (for ground-truth comparisons).
[[nodiscard]] Vec3 evalAnalyticNormal(AnalyticSceneType type, Vec3 p, float eps = 1e-4f) noexcept;

// Recommended tight world-space bounding box for each analytic scene.
[[nodiscard]] Aabb analyticSceneBounds(AnalyticSceneType type) noexcept;

} // namespace cynsdf
