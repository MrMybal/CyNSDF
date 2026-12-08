// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cynnl/core/config.hpp>
#include <cynnl/core/executor.hpp>
#include <cynnl/core/host_allocator.hpp>
#include <cynnl/core/types.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace cynsdf {

// Reuse CyNNL's zero-exception status/result, host allocator and executor conventions.
using Status = cynnl::Status;
using StatusCode = cynnl::StatusCode;
template <typename T>
using Result = cynnl::Result<T>;
template <typename T>
using Vector = cynnl::Vector<T>;

using IParallelExecutor = cynnl::IParallelExecutor;
using HostAllocatorCallbacks = cynnl::HostAllocatorCallbacks;

inline void setParallelExecutor(IParallelExecutor* executor) { cynnl::setParallelExecutor(executor); }
inline IParallelExecutor* parallelExecutor() noexcept { return cynnl::parallelExecutor(); }
inline void setHostAllocator(const HostAllocatorCallbacks* callbacks) noexcept { cynnl::setHostAllocator(callbacks); }

// ---------------------------------------------------------------------------
// Basic 3D Math Types (MIT clean-room, scalar-layout friendly)
// ---------------------------------------------------------------------------
struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    constexpr Vec3() noexcept = default;
    constexpr Vec3(float vx, float vy, float vz) noexcept : x(vx), y(vy), z(vz) {}
    constexpr explicit Vec3(float s) noexcept : x(s), y(s), z(s) {}

    [[nodiscard]] constexpr float operator[](uint32_t i) const noexcept {
        return i == 0u ? x : (i == 1u ? y : z);
    }
    [[nodiscard]] constexpr float& operator[](uint32_t i) noexcept {
        return i == 0u ? x : (i == 1u ? y : z);
    }
};

struct Vec4 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;

    constexpr Vec4() noexcept = default;
    constexpr Vec4(float vx, float vy, float vz, float vw) noexcept : x(vx), y(vy), z(vz), w(vw) {}
    constexpr Vec4(Vec3 v, float vw) noexcept : x(v.x), y(v.y), z(v.z), w(vw) {}
};

[[nodiscard]] constexpr Vec3 operator+(Vec3 a, Vec3 b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
[[nodiscard]] constexpr Vec3 operator-(Vec3 a, Vec3 b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
[[nodiscard]] constexpr Vec3 operator-(Vec3 a) noexcept { return {-a.x, -a.y, -a.z}; }
[[nodiscard]] constexpr Vec3 operator*(Vec3 a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
[[nodiscard]] constexpr Vec3 operator*(float s, Vec3 a) noexcept { return {a.x * s, a.y * s, a.z * s}; }
[[nodiscard]] constexpr Vec3 operator*(Vec3 a, Vec3 b) noexcept { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
[[nodiscard]] constexpr Vec3 operator/(Vec3 a, float s) noexcept { return {a.x / s, a.y / s, a.z / s}; }
[[nodiscard]] constexpr Vec3 operator/(Vec3 a, Vec3 b) noexcept { return {a.x / b.x, a.y / b.y, a.z / b.z}; }

[[nodiscard]] constexpr float dot(Vec3 a, Vec3 b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
[[nodiscard]] constexpr Vec3 cross(Vec3 a, Vec3 b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
[[nodiscard]] inline float lengthSq(Vec3 v) noexcept { return dot(v, v); }
[[nodiscard]] inline float length(Vec3 v) noexcept { return std::sqrt(dot(v, v)); }
[[nodiscard]] inline Vec3 normalize(Vec3 v) noexcept {
    const float len = length(v);
    return (len > 1e-12f) ? (v * (1.0f / len)) : Vec3{0.0f, 1.0f, 0.0f};
}
[[nodiscard]] constexpr Vec3 minVec(Vec3 a, Vec3 b) noexcept {
    return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}
[[nodiscard]] constexpr Vec3 maxVec(Vec3 a, Vec3 b) noexcept {
    return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}
[[nodiscard]] constexpr Vec3 clampVec(Vec3 v, Vec3 lo, Vec3 hi) noexcept {
    return minVec(maxVec(v, lo), hi);
}
[[nodiscard]] inline Vec3 absVec(Vec3 v) noexcept { return {std::fabs(v.x), std::fabs(v.y), std::fabs(v.z)}; }

// ---------------------------------------------------------------------------
// Axis-Aligned Bounding Box & Isotropic Neural SDF Domain
// ---------------------------------------------------------------------------
struct Aabb {
    Vec3 min{0.0f, 0.0f, 0.0f};
    Vec3 max{0.0f, 0.0f, 0.0f};

    [[nodiscard]] constexpr Vec3 extent() const noexcept { return max - min; }
    [[nodiscard]] constexpr Vec3 center() const noexcept { return (min + max) * 0.5f; }
    [[nodiscard]] constexpr bool valid() const noexcept {
        return max.x > min.x && max.y > min.y && max.z > min.z;
    }

    // Exact Euclidean distance from p to the box (0 inside or on boundary).
    [[nodiscard]] inline float distanceOutside(Vec3 p) const noexcept {
        const Vec3 q = maxVec(min - p, maxVec(p - max, Vec3{0.0f}));
        return length(q);
    }

    // Exact signed distance to the AABB (negative inside, positive outside).
    [[nodiscard]] inline float signedDistance(Vec3 p) const noexcept {
        const Vec3 c = center();
        const Vec3 h = extent() * 0.5f;
        const Vec3 q = absVec(p - c) - h;
        const float outside = length(maxVec(q, Vec3{0.0f}));
        const float inside = std::min(std::max(q.x, std::max(q.y, q.z)), 0.0f);
        return outside + inside;
    }

    [[nodiscard]] inline Aabb expandedByFraction(float fraction) const noexcept {
        const Vec3 ext = extent();
        const float maxAxis = std::max(ext.x, std::max(ext.y, ext.z));
        const float pad = std::max(maxAxis * fraction, 1e-3f);
        return {min - Vec3{pad}, max + Vec3{pad}};
    }
};

// Isotropic mapping between world space and normalized [0, 1]^3 neural domain.
// Uniform scaling guarantees ||grad_{p_norm} d_hat|| == ||grad_{p_world} d_world|| (exact Eikonal).
struct SdfDomain {
    Aabb bounds{};          // Tight world-space AABB for culling & coarse grid
    Vec3 origin{};          // Min corner of the isotropic cube covering `bounds`
    float scale = 1.0f;     // Edge length of the isotropic cube (> 0)
    float invScale = 1.0f;  // 1 / scale

    [[nodiscard]] static SdfDomain fromBounds(const Aabb& worldBounds) noexcept;

    [[nodiscard]] inline Vec3 worldToNorm(Vec3 p) const noexcept {
        return (p - origin) * invScale;
    }
    [[nodiscard]] inline Vec3 normToWorld(Vec3 pNorm) const noexcept {
        return origin + pNorm * scale;
    }
    [[nodiscard]] inline float worldToNormDist(float dWorld) const noexcept {
        return dWorld * invScale;
    }
    [[nodiscard]] inline float normToWorldDist(float dNorm) const noexcept {
        return dNorm * scale;
    }
    [[nodiscard]] bool valid() const noexcept;
};

// ---------------------------------------------------------------------------
// Rigid Transform + Uniform Scale (3x4 row-major worldToLocal for CSG instances)
// ---------------------------------------------------------------------------
struct RigidTransform {
    // Row-major 3x4 affine matrix mapping world -> local (orthonormal rotation * invScale + translation).
    std::array<float, 12> worldToLocal{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f
    };
    float uniformScale = 1.0f; // local -> world uniform scale (> 0)

    [[nodiscard]] static RigidTransform identity() noexcept { return {}; }
    [[nodiscard]] static RigidTransform fromTranslationRotationScale(Vec3 translation,
                                                                     Vec3 eulerRadXYZ,
                                                                     float scale = 1.0f) noexcept;

    [[nodiscard]] inline Vec3 transformPointToLocal(Vec3 pWorld) const noexcept {
        return {
            worldToLocal[0] * pWorld.x + worldToLocal[1] * pWorld.y + worldToLocal[2] * pWorld.z + worldToLocal[3],
            worldToLocal[4] * pWorld.x + worldToLocal[5] * pWorld.y + worldToLocal[6] * pWorld.z + worldToLocal[7],
            worldToLocal[8] * pWorld.x + worldToLocal[9] * pWorld.y + worldToLocal[10] * pWorld.z + worldToLocal[11]
        };
    }
};

// ---------------------------------------------------------------------------
// CyNSDF Network Presets (on CyNNL 0.4.0 MultiResHashGrid3D + Tiny MLP)
// ---------------------------------------------------------------------------
enum class SdfPreset : uint8_t {
    Tiny = 0,     // 2x16 MLP + 8-level HashGrid3D (log2Hash=13)  -> ~420 KB
    Balanced = 1, // 2x32 MLP + 10-level HashGrid3D (log2Hash=14) -> ~1.1 MB
    Ultra = 2,    // 3x64 MLP + 12-level HashGrid3D (log2Hash=14) -> ~1.5 MB
    Custom = 255
};

[[nodiscard]] constexpr const char* sdfPresetName(SdfPreset preset) noexcept {
    switch (preset) {
    case SdfPreset::Tiny:     return "tiny";
    case SdfPreset::Balanced: return "balanced";
    case SdfPreset::Ultra:    return "ultra";
    case SdfPreset::Custom:   return "custom";
    }
    return "unknown";
}

[[nodiscard]] cynnl::NetworkConfig makePresetNetworkConfig(
    SdfPreset preset,
    cynnl::Activation hiddenActivation = cynnl::Activation::SiLU,
    uint64_t seed = 42ull);

[[nodiscard]] uint32_t defaultCoarseGridResolution(SdfPreset preset) noexcept;

} // namespace cynsdf
