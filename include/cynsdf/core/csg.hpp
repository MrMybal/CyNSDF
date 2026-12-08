// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsdf/core/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace cynsdf {

// ---------------------------------------------------------------------------
// Smooth & Exact CSG Operators (matched bit-for-bit in shaders/public/cynsdf.slang)
// ---------------------------------------------------------------------------
enum class CsgOp : uint32_t {
    Union           = 0u,
    SmoothUnion     = 1u,
    Subtract        = 2u, // removes current instance from accumulated SDF
    SmoothSubtract  = 3u,
    Intersect       = 4u,
    SmoothIntersect = 5u
};

// Polynomial smooth minimum (Inigo Quilez quadratic polynomial smin, C1 continuous).
[[nodiscard]] inline float smin(float a, float b, float k) noexcept {
    if (k <= 1e-7f) {
        return std::min(a, b);
    }
    const float h = std::max(k - std::fabs(a - b), 0.0f) / k;
    return std::min(a, b) - h * h * k * 0.25f;
}

[[nodiscard]] inline float smax(float a, float b, float k) noexcept {
    return -smin(-a, -b, k);
}

// Smooth or hard subtraction: removes `b` from `a` (max(a, -b)).
[[nodiscard]] inline float opSubtract(float a, float b, float k = 0.0f) noexcept {
    return smax(a, -b, k);
}

// Smooth or hard intersection: intersection of `a` and `b` (max(a, b)).
[[nodiscard]] inline float opIntersect(float a, float b, float k = 0.0f) noexcept {
    return smax(a, b, k);
}

[[nodiscard]] inline float applyCsgOp(CsgOp op, float accumDist, float instDist, float smoothness) noexcept {
    switch (op) {
    case CsgOp::Union:           return std::min(accumDist, instDist);
    case CsgOp::SmoothUnion:     return smin(accumDist, instDist, smoothness);
    case CsgOp::Subtract:        return std::max(accumDist, -instDist);
    case CsgOp::SmoothSubtract:  return opSubtract(accumDist, instDist, smoothness);
    case CsgOp::Intersect:       return std::max(accumDist, instDist);
    case CsgOp::SmoothIntersect: return opIntersect(accumDist, instDist, smoothness);
    }
    return std::min(accumDist, instDist);
}

// Multi-instance CSG scene entry combining one or more neural SDF assets.
struct SdfCsgInstance {
    uint32_t assetIndex = 0u;
    RigidTransform transform = RigidTransform::identity();
    CsgOp op = CsgOp::SmoothUnion;
    float smoothness = 0.05f; // k in world units (0 = sharp CSG)
};

} // namespace cynsdf
