// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsdf/core/asset.hpp"
#include "cynsdf/core/csg.hpp"
#include "cynsdf/core/types.hpp"

#include <cstdint>
#include <span>

namespace cynsdf {

// ---------------------------------------------------------------------------
// Runtime Query, Collision, Cone Soft Shadows & SDF AO Types
// ---------------------------------------------------------------------------
struct ParticleState {
    Vec3 position{};
    float radius = 0.02f;
    Vec3 velocity{};
    float restitution = 0.35f; // bounciness [0, 1]
    float friction = 0.1f;     // tangential velocity damping on contact [0, 1]
};

struct CollisionResult {
    float signedDistance = 0.0f; // signed distance from particle center to surface (world units)
    Vec3 contactNormal{0.0f, 1.0f, 0.0f};
    uint32_t penetrated = 0u;    // 1 if signedDistance < radius
};

// shadowMinT, shadowMaxT, aoStepSize and normalBias are world lengths, with defaults for an object
// about 2 units wide: multiply them for a scene in another unit. The rest does not depend on it.
struct ShadowAoParams {
    Vec3 lightDir{0.57735f, 0.57735f, 0.57735f}; // unit direction TOWARD the light
    float shadowPenumbraK = 12.0f;               // higher = sharper shadows, lower = softer penumbra
    float shadowMinT = 0.02f;
    float shadowMaxT = 4.0f;
    uint32_t shadowSteps = 16u;                  // 8-16 steps typical for real-time ARM64/Raster
    float aoStepSize = 0.06f;                    // world step along normal
    uint32_t aoSteps = 5u;                       // 4-6 samples along normal
    float aoIntensity = 1.0f;
    float normalBias = 0.005f;                   // ray origin bias along surface normal
    uint32_t useCoarseEarlyOut = 1u;
};

struct ShadowAoSample {
    float softShadow = 1.0f; // [0 = fully shadowed, 1 = fully lit]
    float ao = 1.0f;         // [0 = fully occluded, 1 = fully unoccluded]
};

struct SdfRay {
    Vec3 origin{};
    Vec3 direction{0.0f, 0.0f, 1.0f}; // any length: distances are in world units
    float maxDistance = 1e6f;
};

struct SdfRayHit {
    Vec3 position{};
    float distance = 0.0f;           // from the origin along the ray; the ray's maxDistance on a miss
    Vec3 normal{0.0f, 1.0f, 0.0f};
    uint32_t hit = 0u;               // 1 if the surface was reached
};

struct RaycastParams {
    uint32_t maxSteps = 192u;        // a ray that runs out of steps (grazing a surface) is a miss
    uint32_t useCoarseEarlyOut = 1u; // crosses empty space with CoarseGrid3D
};

// ---------------------------------------------------------------------------
// CpuSdfSession: Engine-agnostic CPU runtime (zero Vulkan)
// ---------------------------------------------------------------------------
class CpuSdfSession {
public:
    CpuSdfSession() = default;
    static Result<CpuSdfSession> create(SdfAsset asset);

    [[nodiscard]] bool valid() const noexcept { return asset_.valid(); }
    [[nodiscard]] const SdfAsset& asset() const noexcept { return asset_; }
    [[nodiscard]] const SdfDomain& domain() const noexcept { return asset_.meta.domain; }

    // Evaluates world-space signed distance at a single point.
    // When allowCoarseEarlyOut is true and p is far from the surface, skips MLP via CoarseGrid3D.
    [[nodiscard]] float evalDistance(Vec3 worldPos,
                                     bool allowCoarseEarlyOut = false,
                                     cynnl::CpuPrecisionMode mode = cynnl::CpuPrecisionMode::Fp32) const;

    // Exact 4-point regular tetrahedral normal (normalized gradient of neural SDF).
    [[nodiscard]] Vec3 evalNormalTetra(Vec3 worldPos,
                                       float stepNormalized = 0.0f,
                                       cynnl::CpuPrecisionMode mode = cynnl::CpuPrecisionMode::Fp32) const;

    // Batched distance (+ optional tetrahedral normal) query, parallelized via cynnl::parallelFor.
    Status queryDistancesBatch(std::span<const Vec3> positions,
                               std::span<float> outDistances,
                               std::span<Vec3> outNormals = {},
                               bool allowCoarseEarlyOut = false,
                               cynnl::CpuPrecisionMode mode = cynnl::CpuPrecisionMode::Fp32) const;

    // Batched particle collision detection and optional elastic position/velocity resolution.
    // If particles is mutable and resolveElastic is true, penetrating particles are pushed out
    // along contactNormal to signedDistance == radius and velocity is reflected with restitution/friction.
    // A particle whose centre is inside the solid is moved, in several steps, until its centre
    // is out; contactNormal is then the direction of the last one, signedDistance still where it was.
    Status resolveParticleCollisions(std::span<ParticleState> particles,
                                     std::span<CollisionResult> outResults,
                                     bool resolveElastic = true,
                                     bool useCoarseEarlyOut = true,
                                     cynnl::CpuPrecisionMode mode = cynnl::CpuPrecisionMode::Fp32) const;

    // First point where a ray enters the solid, with its normal. A ray starting inside hits at
    // distance 0. Solids thinner than 1/1000 of the domain can be missed.
    [[nodiscard]] SdfRayHit raycast(const SdfRay& ray,
                                    const RaycastParams& params = {},
                                    cynnl::CpuPrecisionMode mode = cynnl::CpuPrecisionMode::Fp32) const;

    // Batched raycasts, parallelized via cynnl::parallelFor.
    Status raycastBatch(std::span<const SdfRay> rays,
                        std::span<SdfRayHit> outHits,
                        const RaycastParams& params = {},
                        cynnl::CpuPrecisionMode mode = cynnl::CpuPrecisionMode::Fp32) const;

    // Cone-traced soft shadow factor in [0, 1] without hardware RT cores.
    [[nodiscard]] float traceSoftShadow(Vec3 worldPos, Vec3 surfaceNormal,
                                        const ShadowAoParams& params,
                                        cynnl::CpuPrecisionMode mode = cynnl::CpuPrecisionMode::Fp32) const;

    // Long-range SDF Ambient Occlusion in [0, 1] (4-6 samples along surface normal).
    [[nodiscard]] float evalAmbientOcclusion(Vec3 worldPos, Vec3 surfaceNormal,
                                             const ShadowAoParams& params,
                                             cynnl::CpuPrecisionMode mode = cynnl::CpuPrecisionMode::Fp32) const;

    // Evaluates soft shadow + AO over a G-Buffer (worldPositions + normals; invalid pixels with
    // zero normal are skipped and return {1, 1}).
    Status evaluateSoftShadowAo(std::span<const Vec3> worldPositions,
                                std::span<const Vec3> worldNormals,
                                std::span<ShadowAoSample> outSamples,
                                const ShadowAoParams& params,
                                cynnl::CpuPrecisionMode mode = cynnl::CpuPrecisionMode::Fp32) const;

    // Multi-instance smooth CSG evaluation across a set of loaded sessions.
    [[nodiscard]] static float evalCsgDistance(std::span<const CpuSdfSession* const> sessions,
                                               std::span<const SdfCsgInstance> instances,
                                               Vec3 worldPos,
                                               bool allowCoarseEarlyOut = false,
                                               cynnl::CpuPrecisionMode mode = cynnl::CpuPrecisionMode::Fp32);

    [[nodiscard]] static Vec3 evalCsgNormalTetra(std::span<const CpuSdfSession* const> sessions,
                                                 std::span<const SdfCsgInstance> instances,
                                                 Vec3 worldPos,
                                                 float stepWorld = 0.005f,
                                                 cynnl::CpuPrecisionMode mode = cynnl::CpuPrecisionMode::Fp32);

private:
    float evalNeuralNormalized(Vec3 pNorm, cynnl::CpuPrecisionMode mode) const;

    SdfAsset asset_;
};

} // namespace cynsdf
