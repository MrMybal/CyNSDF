// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/core/coarse_grid.hpp"

#include <cynnl/core/thread_pool.hpp>

#include <algorithm>
#include <cmath>

namespace cynsdf {

namespace {

inline float computeCellHalfDiagWorld(const SdfDomain& domain, uint32_t rx, uint32_t ry, uint32_t rz) noexcept {
    const Vec3 ext = domain.bounds.extent();
    const Vec3 cellSize{ext.x / static_cast<float>(rx),
                        ext.y / static_cast<float>(ry),
                        ext.z / static_cast<float>(rz)};
    return 0.5f * length(cellSize);
}

} // namespace

Result<CoarseGrid3D> CoarseGrid3D::buildFromWorldSdf(
    const SdfDomain& domain,
    uint32_t resX, uint32_t resY, uint32_t resZ,
    const std::function<float(Vec3 worldPos)>& evalWorldSdf)
{
    if (!domain.valid()) {
        return Status::error(StatusCode::InvalidArgument, "CoarseGrid3D: invalid SdfDomain");
    }
    if (!evalWorldSdf) {
        return Status::error(StatusCode::InvalidArgument, "CoarseGrid3D: null SDF callback");
    }
    if (resX < 2u || resY < 2u || resZ < 2u || resX > 128u || resY > 128u || resZ > 128u) {
        return Status::error(StatusCode::InvalidArgument, "CoarseGrid3D: resolution must be in [2, 128]");
    }

    CoarseGrid3D grid;
    grid.domain_ = domain;
    grid.resX_ = resX;
    grid.resY_ = resY;
    grid.resZ_ = resZ;
    grid.cellHalfDiagWorld_ = computeCellHalfDiagWorld(domain, resX, resY, resZ);
    grid.dataFp16_.resize(static_cast<size_t>(resX) * resY * resZ);

    const Vec3 bMin = domain.bounds.min;
    const Vec3 ext = domain.bounds.extent();
    const float invRx = 1.0f / static_cast<float>(resX);
    const float invRy = 1.0f / static_cast<float>(resY);
    const float invRz = 1.0f / static_cast<float>(resZ);

    const uint32_t totalVoxels = resX * resY * resZ;
    cynnl::parallelFor(totalVoxels, [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t idx = begin; idx < end; ++idx) {
            const uint32_t ix = idx % resX;
            const uint32_t iy = (idx / resX) % resY;
            const uint32_t iz = idx / (resX * resY);

            const Vec3 p{
                bMin.x + (static_cast<float>(ix) + 0.5f) * invRx * ext.x,
                bMin.y + (static_cast<float>(iy) + 0.5f) * invRy * ext.y,
                bMin.z + (static_cast<float>(iz) + 0.5f) * invRz * ext.z
            };
            const float dWorld = evalWorldSdf(p);
            const float dNorm = std::isfinite(dWorld) ? domain.worldToNormDist(dWorld) : 0.0f;
            grid.dataFp16_[idx] = cynnl::floatToHalfBits(dNorm);
        }
    }, 64u);

    // Estimate conservative interpolation error bound on 2048 random interior points.
    cynnl::Rng rng(0xC0A5E6D1ull);
    float maxErr = 0.0f;
    for (uint32_t i = 0; i < 2048u; ++i) {
        const Vec3 uvw{rng.nextUniform01(), rng.nextUniform01(), rng.nextUniform01()};
        const Vec3 p = bMin + uvw * ext;
        const float exactNorm = domain.worldToNormDist(evalWorldSdf(p));
        const float approxNorm = grid.sampleBoundsUvwNormalized(uvw);
        maxErr = std::max(maxErr, std::fabs(exactNorm - approxNorm));
    }
    // Add a small FP16 quantization safety cushion.
    grid.maxErrorNorm_ = maxErr + 1e-3f;
    return grid;
}

Result<CoarseGrid3D> CoarseGrid3D::createFromFp16(
    const SdfDomain& domain,
    uint32_t resX, uint32_t resY, uint32_t resZ,
    float maxErrorNormalized,
    std::span<const uint16_t> fp16NormalizedDistances)
{
    if (!domain.valid()) {
        return Status::error(StatusCode::InvalidArgument, "CoarseGrid3D: invalid SdfDomain");
    }
    if (resX < 2u || resY < 2u || resZ < 2u || resX > 128u || resY > 128u || resZ > 128u) {
        return Status::error(StatusCode::InvalidArgument, "CoarseGrid3D: resolution must be in [2, 128]");
    }
    const size_t expected = static_cast<size_t>(resX) * resY * resZ;
    if (fp16NormalizedDistances.size() != expected) {
        return Status::error(StatusCode::InvalidArgument, "CoarseGrid3D: voxel count mismatch");
    }
    if (!std::isfinite(maxErrorNormalized) || maxErrorNormalized < 0.0f) {
        return Status::error(StatusCode::InvalidArgument, "CoarseGrid3D: invalid maxErrorNormalized");
    }

    CoarseGrid3D grid;
    grid.domain_ = domain;
    grid.resX_ = resX;
    grid.resY_ = resY;
    grid.resZ_ = resZ;
    grid.cellHalfDiagWorld_ = computeCellHalfDiagWorld(domain, resX, resY, resZ);
    grid.maxErrorNorm_ = maxErrorNormalized;
    grid.dataFp16_.assign(fp16NormalizedDistances.begin(), fp16NormalizedDistances.end());
    return grid;
}

float CoarseGrid3D::sampleBoundsUvwNormalized(Vec3 uvw) const noexcept {
    if (!valid()) {
        return 0.0f;
    }
    const float fx = std::clamp(uvw.x, 0.0f, 1.0f) * static_cast<float>(resX_) - 0.5f;
    const float fy = std::clamp(uvw.y, 0.0f, 1.0f) * static_cast<float>(resY_) - 0.5f;
    const float fz = std::clamp(uvw.z, 0.0f, 1.0f) * static_cast<float>(resZ_) - 0.5f;

    const int32_t x0 = std::clamp(static_cast<int32_t>(std::floor(fx)), 0, static_cast<int32_t>(resX_) - 1);
    const int32_t y0 = std::clamp(static_cast<int32_t>(std::floor(fy)), 0, static_cast<int32_t>(resY_) - 1);
    const int32_t z0 = std::clamp(static_cast<int32_t>(std::floor(fz)), 0, static_cast<int32_t>(resZ_) - 1);

    const int32_t x1 = std::min(x0 + 1, static_cast<int32_t>(resX_) - 1);
    const int32_t y1 = std::min(y0 + 1, static_cast<int32_t>(resY_) - 1);
    const int32_t z1 = std::min(z0 + 1, static_cast<int32_t>(resZ_) - 1);

    const float tx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);
    const float ty = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);
    const float tz = std::clamp(fz - static_cast<float>(z0), 0.0f, 1.0f);

    auto load = [&](int32_t x, int32_t y, int32_t z) noexcept -> float {
        const size_t idx = (static_cast<size_t>(z) * resY_ + static_cast<size_t>(y)) * resX_ + static_cast<size_t>(x);
        return cynnl::halfBitsToFloat(dataFp16_[idx]);
    };

    const float c000 = load(x0, y0, z0);
    const float c100 = load(x1, y0, z0);
    const float c010 = load(x0, y1, z0);
    const float c110 = load(x1, y1, z0);
    const float c001 = load(x0, y0, z1);
    const float c101 = load(x1, y0, z1);
    const float c011 = load(x0, y1, z1);
    const float c111 = load(x1, y1, z1);

    const float c00 = c000 + (c100 - c000) * tx;
    const float c10 = c010 + (c110 - c010) * tx;
    const float c01 = c001 + (c101 - c001) * tx;
    const float c11 = c011 + (c111 - c011) * tx;

    const float c0 = c00 + (c10 - c00) * ty;
    const float c1 = c01 + (c11 - c01) * ty;
    return c0 + (c1 - c0) * tz;
}

float CoarseGrid3D::sampleNearestNormalized(Vec3 uvw) const noexcept {
    if (!valid()) {
        return 0.0f;
    }
    const int32_t ix = std::clamp(static_cast<int32_t>(std::floor(std::clamp(uvw.x, 0.0f, 1.0f) * static_cast<float>(resX_))),
                                  0, static_cast<int32_t>(resX_) - 1);
    const int32_t iy = std::clamp(static_cast<int32_t>(std::floor(std::clamp(uvw.y, 0.0f, 1.0f) * static_cast<float>(resY_))),
                                  0, static_cast<int32_t>(resY_) - 1);
    const int32_t iz = std::clamp(static_cast<int32_t>(std::floor(std::clamp(uvw.z, 0.0f, 1.0f) * static_cast<float>(resZ_))),
                                  0, static_cast<int32_t>(resZ_) - 1);
    const size_t idx = (static_cast<size_t>(iz) * resY_ + static_cast<size_t>(iy)) * resX_ + static_cast<size_t>(ix);
    return cynnl::halfBitsToFloat(dataFp16_[idx]);
}

float CoarseGrid3D::sampleWorld(Vec3 worldPos) const noexcept {
    if (!valid()) {
        return 0.0f;
    }
    const float dBox = domain_.bounds.distanceOutside(worldPos);
    const Vec3 clamped = clampVec(worldPos, domain_.bounds.min, domain_.bounds.max);
    const Vec3 ext = domain_.bounds.extent();
    const Vec3 uvw = (clamped - domain_.bounds.min) / ext;
    const float dClamped = sampleBoundsUvwNormalized(uvw) * domain_.scale;
    if (dBox > 0.0f) {
        const float posClamped = std::max(dClamped, 0.0f);
        return std::sqrt(dBox * dBox + posClamped * posClamped);
    }
    return dClamped;
}

} // namespace cynsdf
