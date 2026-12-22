// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsdf/core/cpu_session.hpp"
#include "cynsdf/core/csg.hpp"
#include "cynsdf/core/types.hpp"

#include <cynnl/vk/inline_eval.hpp>

#include <cstdint>

namespace cynsdf::vk {

// ---------------------------------------------------------------------------
// Scalar-layout POD structs shared identically between C++20 and Slang
// (compiled with -profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name).
// ---------------------------------------------------------------------------

struct GpuSdfDomainDesc {
    float boundsMin[3] = {0.0f, 0.0f, 0.0f};
    float domainScale = 1.0f;
    float boundsMax[3] = {0.0f, 0.0f, 0.0f};
    float invDomainScale = 1.0f;
    float domainOrigin[3] = {0.0f, 0.0f, 0.0f};
    float narrowBandNorm = 0.05f;
    uint32_t coarseResX = 0u;
    uint32_t coarseResY = 0u;
    uint32_t coarseResZ = 0u;
    uint32_t hasCoarseGrid = 0u;
    float eikonalStepNorm = 0.0025f;
    float coarseSafeMarginWorld = 0.0f;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
    uint64_t coarseGridAddr = 0ull; // BDA of packed uint16 FP16 CoarseGrid3D (0 if unbound)
};
static_assert(sizeof(GpuSdfDomainDesc) == 88, "GpuSdfDomainDesc must be 88 bytes");

// Self-contained BDA descriptor for one neural SDF asset (multi-instance CSG & path hooks).
struct GpuSdfAssetDesc {
    GpuSdfDomainDesc domain{};
    cynnl::vk::InlineEvalDesc nnDesc{};
    cynnl::vk::InlineInferAddresses nnAddr{};
};
static_assert(sizeof(GpuSdfAssetDesc) == 88 + 128 + 88, "GpuSdfAssetDesc must be 304 bytes");

struct GpuParticle {
    float posX = 0.0f, posY = 0.0f, posZ = 0.0f;
    float radius = 0.02f;
    float velX = 0.0f, velY = 0.0f, velZ = 0.0f;
    float restitution = 0.35f;
    float friction = 0.1f;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
    uint32_t pad2 = 0u;
};
static_assert(sizeof(GpuParticle) == 48, "GpuParticle must be 48 bytes");

struct GpuCollisionResult {
    float signedDistance = 0.0f;
    float normalX = 0.0f;
    float normalY = 1.0f;
    float normalZ = 0.0f;
    uint32_t penetrated = 0u;
    uint32_t usedNeural = 0u; // 1 if MLP was evaluated, 0 if early-out via AABB/CoarseGrid3D
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
};
static_assert(sizeof(GpuCollisionResult) == 32, "GpuCollisionResult must be 32 bytes");

struct GpuRay {
    float originX = 0.0f, originY = 0.0f, originZ = 0.0f;
    float maxDistance = 1e6f;
    float directionX = 0.0f, directionY = 0.0f, directionZ = 1.0f; // any length
    uint32_t pad0 = 0u;
};
static_assert(sizeof(GpuRay) == 32, "GpuRay must be 32 bytes");

struct GpuRayHit {
    float positionX = 0.0f, positionY = 0.0f, positionZ = 0.0f;
    float distance = 0.0f; // the ray's maxDistance on a miss
    float normalX = 0.0f, normalY = 1.0f, normalZ = 0.0f;
    uint32_t hit = 0u;
};
static_assert(sizeof(GpuRayHit) == 32, "GpuRayHit must be 32 bytes");

struct GpuShadowAoParams {
    float lightDirX = 0.57735f;
    float lightDirY = 0.57735f;
    float lightDirZ = 0.57735f;
    float shadowPenumbraK = 12.0f;
    float shadowMinT = 0.02f;
    float shadowMaxT = 4.0f;
    uint32_t shadowSteps = 16u;
    float aoStepSize = 0.06f;
    uint32_t aoSteps = 5u;
    float aoIntensity = 1.0f;
    float normalBias = 0.005f;
    uint32_t useCoarseEarlyOut = 1u;
    uint32_t pixelCount = 0u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
    uint32_t pad2 = 0u;
};
static_assert(sizeof(GpuShadowAoParams) == 64, "GpuShadowAoParams must be 64 bytes");

struct GpuCsgInstance {
    float row0[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float row1[4] = {0.0f, 1.0f, 0.0f, 0.0f};
    float row2[4] = {0.0f, 0.0f, 1.0f, 0.0f};
    float uniformScale = 1.0f;
    uint32_t assetIndex = 0u;
    uint32_t csgOp = 0u;
    float smoothness = 0.05f;
};
static_assert(sizeof(GpuCsgInstance) == 64, "GpuCsgInstance must be 64 bytes");

[[nodiscard]] inline GpuParticle toGpuParticle(const ParticleState& p) noexcept {
    return {p.position.x, p.position.y, p.position.z, p.radius,
            p.velocity.x, p.velocity.y, p.velocity.z, p.restitution, p.friction, 0u, 0u, 0u};
}

[[nodiscard]] inline ParticleState fromGpuParticle(const GpuParticle& p) noexcept {
    return {{p.posX, p.posY, p.posZ}, p.radius, {p.velX, p.velY, p.velZ}, p.restitution, p.friction};
}

[[nodiscard]] inline GpuRay toGpuRay(const SdfRay& r) noexcept {
    return {r.origin.x, r.origin.y, r.origin.z, r.maxDistance, r.direction.x, r.direction.y, r.direction.z, 0u};
}

[[nodiscard]] inline GpuCsgInstance toGpuCsgInstance(const SdfCsgInstance& inst) noexcept {
    GpuCsgInstance g{};
    for (int i = 0; i < 4; ++i) {
        g.row0[i] = inst.transform.worldToLocal[i];
        g.row1[i] = inst.transform.worldToLocal[4 + i];
        g.row2[i] = inst.transform.worldToLocal[8 + i];
    }
    g.uniformScale = inst.transform.uniformScale;
    g.assetIndex = inst.assetIndex;
    g.csgOp = static_cast<uint32_t>(inst.op);
    g.smoothness = inst.smoothness;
    return g;
}

[[nodiscard]] inline GpuShadowAoParams toGpuShadowAoParams(const ShadowAoParams& p, uint32_t pixelCount) noexcept {
    const Vec3 L = normalize(p.lightDir);
    return {L.x, L.y, L.z, p.shadowPenumbraK, p.shadowMinT, p.shadowMaxT, p.shadowSteps,
            p.aoStepSize, p.aoSteps, p.aoIntensity, p.normalBias, p.useCoarseEarlyOut,
            pixelCount, 0u, 0u, 0u};
}

} // namespace cynsdf::vk
