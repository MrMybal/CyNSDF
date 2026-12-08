// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsdf/core/types.hpp"

#include <cstdint>
#include <functional>
#include <span>

namespace cynsdf {

// ---------------------------------------------------------------------------
// CoarseGrid3D: Compact FP16 3D signed-distance acceleration grid (16^3 = 8 KB,
// 32^3 = 64 KB). Enables O(1) early-out rejection for massive particle collisions
// and large empty-space skips during cone/sphere tracing.
//
// Values are stored as FP16 in normalized domain units (multiply by domain.scale
// to obtain world-space distance).
// ---------------------------------------------------------------------------
class CoarseGrid3D {
public:
    CoarseGrid3D() = default;

    // Builds the coarse grid by sampling a world-space SDF function at every cell center
    // across domain.bounds. Parallelized through cynnl::parallelFor.
    static Result<CoarseGrid3D> buildFromWorldSdf(
        const SdfDomain& domain,
        uint32_t resX, uint32_t resY, uint32_t resZ,
        const std::function<float(Vec3 worldPos)>& evalWorldSdf);

    static Result<CoarseGrid3D> createFromFp16(
        const SdfDomain& domain,
        uint32_t resX, uint32_t resY, uint32_t resZ,
        float maxErrorNormalized,
        std::span<const uint16_t> fp16NormalizedDistances);

    [[nodiscard]] bool valid() const noexcept {
        return resX_ > 0u && resY_ > 0u && resZ_ > 0u &&
               dataFp16_.size() == static_cast<size_t>(resX_) * resY_ * resZ_;
    }

    [[nodiscard]] uint32_t resX() const noexcept { return resX_; }
    [[nodiscard]] uint32_t resY() const noexcept { return resY_; }
    [[nodiscard]] uint32_t resZ() const noexcept { return resZ_; }
    [[nodiscard]] uint32_t voxelCount() const noexcept { return resX_ * resY_ * resZ_; }
    [[nodiscard]] uint64_t byteSize() const noexcept { return static_cast<uint64_t>(dataFp16_.size()) * sizeof(uint16_t); }

    [[nodiscard]] const SdfDomain& domain() const noexcept { return domain_; }
    [[nodiscard]] float cellHalfDiagWorld() const noexcept { return cellHalfDiagWorld_; }
    [[nodiscard]] float cellHalfDiagNorm() const noexcept { return cellHalfDiagWorld_ * domain_.invScale; }
    [[nodiscard]] float maxErrorNorm() const noexcept { return maxErrorNorm_; }

    // Safe conservative early-out margin in world units: if coarseDistWorld > radius + margin,
    // the query point is guaranteed outside the surface without evaluating the neural MLP.
    [[nodiscard]] float safeEarlyOutMarginWorld() const noexcept {
        return cellHalfDiagWorld_ + maxErrorNorm_ * domain_.scale;
    }

    // Trilinearly interpolated signed distance in world units (clamped to bounds, adding exact
    // exterior AABB distance when outside domain.bounds).
    [[nodiscard]] float sampleWorld(Vec3 worldPos) const noexcept;

    // Trilinearly interpolated signed distance in normalized domain units at UVW in [0, 1]^3
    // relative to domain.bounds.
    [[nodiscard]] float sampleBoundsUvwNormalized(Vec3 uvw) const noexcept;

    // Nearest-cell signed distance in normalized domain units.
    [[nodiscard]] float sampleNearestNormalized(Vec3 uvw) const noexcept;

    // Raw FP16 voxel storage [z * resY * resX + y * resX + x].
    [[nodiscard]] std::span<const uint16_t> dataFp16() const noexcept { return dataFp16_; }
    [[nodiscard]] const Vector<uint16_t>& storage() const noexcept { return dataFp16_; }

private:
    SdfDomain domain_{};
    uint32_t resX_ = 0;
    uint32_t resY_ = 0;
    uint32_t resZ_ = 0;
    float cellHalfDiagWorld_ = 0.0f;
    float maxErrorNorm_ = 0.0f;
    Vector<uint16_t> dataFp16_;
};

} // namespace cynsdf
