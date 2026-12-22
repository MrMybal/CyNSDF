// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsdf/core/asset.hpp"
#include "cynsdf/vk/sdf_gpu_types.hpp"
#include "cynsdf/vk/shader_source.hpp"

#include <cynnl/vk/buffer.hpp>
#include <cynnl/vk/compute_kernel.hpp>
#include <cynnl/vk/context.hpp>
#include <cynnl/vk/inline_eval.hpp>
#include <cynnl/vk/network.hpp>

#include <cstdint>
#include <memory>
#include <span>

namespace cynsdf::vk {

struct VkSdfSessionCreateInfo {
    cynnl::ExecutionBackend inferBackend = cynnl::ExecutionBackend::Auto;
    bool useEmaWeights = true;
    bool enableDeviceAddress = true;           // BDA for CynnlInlineAddresses & multi-instance CSG
    uint32_t maxBatchInferSize = 65536u;       // Used only by batch VkNetwork::recordInfer path (CoopMat)
    uint32_t maxFramesInFlight = 3u;
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;
    const IShaderBinarySource* shaderSource = nullptr; // nullptr => embedded SPIR-V
};

struct CollisionDispatchOptions {
    bool resolveElastic = true;
    bool useCoarseEarlyOut = true;
};

// ---------------------------------------------------------------------------
// VkSdfSession: Non-owning Vulkan 1.3/1.4 + Slang Neural SDF runtime on CyNNL 0.4.0
//
// Zero ownership of VkInstance / VkDevice (injected via cynnl::vk::VkContext).
// Exposes:
//   1. recordQueryDistance / recordQueryDistanceBatchNetwork (FP16, DP4a, CoopMat, CoopVec)
//   2. recordResolveParticleCollisions (direct & indirect, with/without CoarseGrid3D early-out)
//   3. recordSoftShadowAo (G-Buffer WorldPos/Normal -> Cone Soft Shadows + SDF AO)
//   4. recordEvalCsg (multi-instance smooth CSG via BDA CynnlInlineAddresses)
//   5. Zero-copy inline descriptors (assetDesc(), coarseGridBuffer(), network())
// ---------------------------------------------------------------------------
class VkSdfSession {
public:
    VkSdfSession();
    ~VkSdfSession();

    VkSdfSession(const VkSdfSession&) = delete;
    VkSdfSession& operator=(const VkSdfSession&) = delete;
    VkSdfSession(VkSdfSession&&) noexcept;
    VkSdfSession& operator=(VkSdfSession&&) noexcept;

    // Creates GPU resources and uploads weights + CoarseGrid3D synchronously via queue/cmdPool.
    static Result<VkSdfSession> create(const cynnl::vk::VkContext& ctx,
                                       VkQueue queue,
                                       VkCommandPool cmdPool,
                                       const SdfAsset& asset,
                                       const VkSdfSessionCreateInfo& info = {});

    // Non-blocking creation: creates GPU resources without submitting; call recordUpload() with
    // a host-owned StagingRange of >= uploadStagingBytes().
    static Result<VkSdfSession> createUnuploaded(const cynnl::vk::VkContext& ctx,
                                                 const SdfAsset& asset,
                                                 const VkSdfSessionCreateInfo& info = {});

    [[nodiscard]] uint64_t uploadStagingBytes() const noexcept;
    Status recordUpload(VkCommandBuffer cmd, const SdfAsset& asset, const cynnl::vk::StagingRange& staging);

    void beginFrame(uint32_t frameSlot) noexcept;
    void setSyncScope(const cynnl::vk::SyncScope& scope) noexcept;

    // 1a. Inline distance (+ optional tetrahedral normal) query via cynnlEvalInline (FP16/DP4a/CoopVec).
    //     positionsBuf: [count * 4] floats (Vec4 xyz, w unused) or [count * 3] floats? -> Vec4 (16-byte aligned xyz, w).
    //     outDistNormalBuf: [count * 4] floats (x=nx, y=ny, z=nz, w=signedDistance).
    Status recordQueryDistance(VkCommandBuffer cmd,
                               cynnl::vk::BufferSlice positionsVec4Buf,
                               cynnl::vk::BufferSlice outNormalDistVec4Buf,
                               uint32_t count,
                               bool computeNormals = true,
                               bool allowCoarseEarlyOut = false);

    // 1b. Batch VkNetwork::recordInfer distance query (exercises GpuCoopMat / fused batch backends).
    //     positionsNormBuf: [count * 3] floats in [0,1]^3; outDistNormBuf: [count] floats.
    Status recordQueryNormalizedBatch(VkCommandBuffer cmd,
                                      cynnl::vk::BufferSlice positionsNormBuf,
                                      cynnl::vk::BufferSlice outDistNormBuf,
                                      uint32_t count);

    // 2a. Massive GPU particle collision + optional elastic resolution (direct dispatch).
    //     particlesBuf: RWStructuredBuffer<GpuParticle> [particleCount]
    //     resultsBuf  : RWStructuredBuffer<GpuCollisionResult> [particleCount]
    Status recordResolveParticleCollisions(VkCommandBuffer cmd,
                                           cynnl::vk::BufferSlice particlesBuf,
                                           cynnl::vk::BufferSlice resultsBuf,
                                           uint32_t particleCount,
                                           const CollisionDispatchOptions& opts = {});

    // 2b. Indirect massive particle collision (count read on GPU from indirectCountBuf[0] uint32).
    Status recordResolveParticleCollisionsIndirect(VkCommandBuffer cmd,
                                                   cynnl::vk::BufferSlice particlesBuf,
                                                   cynnl::vk::BufferSlice resultsBuf,
                                                   cynnl::vk::BufferSlice indirectCountBuf,
                                                   uint32_t maxParticles,
                                                   const CollisionDispatchOptions& opts = {});

    // 3. Cone-Traced Soft Shadows + Long-Range SDF AO from G-Buffer.
    //    worldPosBuf    : StructuredBuffer<float4> (xyz = worldPos, w unused)
    //    worldNormalBuf : StructuredBuffer<float4> (xyz = unit normal, w == 0 => invalid/sky pixel)
    //    outShadowAoBuf : RWStructuredBuffer<float2> (x = softShadow [0,1], y = ao [0,1])
    Status recordSoftShadowAo(VkCommandBuffer cmd,
                              cynnl::vk::BufferSlice worldPosVec4Buf,
                              cynnl::vk::BufferSlice worldNormalVec4Buf,
                              cynnl::vk::BufferSlice outShadowAoVec2Buf,
                              uint32_t pixelCount,
                              const ShadowAoParams& params);

    // 3b. Raycasts: first point where each ray enters the solid, with its normal (same rules as
    //     CpuSdfSession::raycast).
    //     raysBuf : StructuredBuffer<GpuRay> [rayCount]
    //     hitsBuf : RWStructuredBuffer<GpuRayHit> [rayCount]
    Status recordRaycast(VkCommandBuffer cmd,
                         cynnl::vk::BufferSlice raysBuf,
                         cynnl::vk::BufferSlice hitsBuf,
                         uint32_t rayCount,
                         const RaycastParams& params = {});

    // 4. Multi-instance smooth CSG evaluation (requires BDA enabled on sessions).
    //    assetsDescBuf  : StructuredBuffer<GpuSdfAssetDesc> [assetCount]
    //    instancesBuf   : StructuredBuffer<GpuCsgInstance>  [instanceCount]
    //    positionsBuf   : StructuredBuffer<float4> [pointCount]
    //    outNormalDist  : RWStructuredBuffer<float4> (xyz = normal, w = signedDist)
    //    Instances of an asset that does not exist are skipped, as in CpuSdfSession::evalCsgDistance:
    //    index beyond assetsDescBuf (or beyond assetCount, when only its first descriptors are in
    //    use), or descriptor filled with zeros.
    Status recordEvalCsg(VkCommandBuffer cmd,
                         cynnl::vk::BufferSlice assetsDescBuf,
                         cynnl::vk::BufferSlice instancesBuf,
                         uint32_t instanceCount,
                         cynnl::vk::BufferSlice positionsVec4Buf,
                         cynnl::vk::BufferSlice outNormalDistVec4Buf,
                         uint32_t pointCount,
                         bool computeNormals = true,
                         float normalStepWorld = 0.005f,
                         uint32_t assetCount = UINT32_MAX);

    // Inspection & inline host-shader integration
    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] const SdfAssetMeta& meta() const noexcept;
    [[nodiscard]] const GpuSdfAssetDesc& assetDesc() const noexcept;
    [[nodiscard]] cynnl::ExecutionBackend activeInferBackend() const noexcept;
    [[nodiscard]] bool usingCoopVecInline() const noexcept;
    [[nodiscard]] bool usingDp4aInline() const noexcept;
    [[nodiscard]] bool deviceAddressEnabled() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice domainDescBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice coarseGridBuffer() const noexcept;
    [[nodiscard]] const cynnl::vk::VkNetwork& network() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynsdf::vk
