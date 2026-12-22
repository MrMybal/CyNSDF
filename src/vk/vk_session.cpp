// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/vk/vk_session.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

namespace cynsdf::vk {

namespace {

Result<std::span<const uint32_t>> resolveSpirv(const IShaderBinarySource* src, std::string_view name) {
    if (src != nullptr) {
        auto s = src->spirv(name);
        if (!s.empty()) {
            return s;
        }
    }
    auto emb = embeddedSpirv(name);
    if (!emb.empty()) {
        return emb;
    }
    return Status::error(StatusCode::Unsupported,
                         "CyNSDF SPIR-V program unavailable (CYNSDF_EMBED_SPIRV=OFF and not in SpirvLibrary): " +
                         std::string(name));
}

GpuSdfDomainDesc buildDomainDesc(const SdfAssetMeta& meta, const CoarseGrid3D& grid, VkDeviceAddress coarseAddr) {
    GpuSdfDomainDesc d{};
    d.boundsMin[0] = meta.domain.bounds.min.x;
    d.boundsMin[1] = meta.domain.bounds.min.y;
    d.boundsMin[2] = meta.domain.bounds.min.z;
    d.domainScale = meta.domain.scale;
    d.boundsMax[0] = meta.domain.bounds.max.x;
    d.boundsMax[1] = meta.domain.bounds.max.y;
    d.boundsMax[2] = meta.domain.bounds.max.z;
    d.invDomainScale = meta.domain.invScale;
    d.domainOrigin[0] = meta.domain.origin.x;
    d.domainOrigin[1] = meta.domain.origin.y;
    d.domainOrigin[2] = meta.domain.origin.z;
    d.narrowBandNorm = meta.narrowBandNorm;
    d.eikonalStepNorm = meta.eikonalStepNorm;
    if (grid.valid()) {
        d.coarseResX = grid.resX();
        d.coarseResY = grid.resY();
        d.coarseResZ = grid.resZ();
        d.hasCoarseGrid = 1u;
        d.coarseSafeMarginWorld = grid.safeEarlyOutMarginWorld();
        d.coarseGridAddr = coarseAddr;
    }
    return d;
}

} // namespace

struct VkSdfSession::Impl {
    cynnl::vk::VkContext ctx;
    SdfAssetMeta meta{};
    bool useEma = true;
    bool useCoopVec = false;
    bool useDp4a = false;
    bool bdaEnabled = false;

    cynnl::vk::VkNetwork network;
    cynnl::vk::InlineEvalDescBuffer nnDescBuf;
    cynnl::vk::GpuBuffer domainDescBuf;
    cynnl::vk::GpuBuffer coarseGridBuf;
    cynnl::vk::GpuBuffer dummyU32Buf;      // 16-byte dummy buffer for unused bindings
    cynnl::vk::GpuBuffer indirectArgsBuf;  // 16-byte VkDispatchIndirectCommand

    GpuSdfAssetDesc cachedAssetDesc{};
    uint64_t coarseGridBytes = 0;

    cynnl::vk::DescriptorArena arena;
    const IShaderBinarySource* shaderSource = nullptr;
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;
    cynnl::vk::ComputeKernel queryKernel;
    cynnl::vk::ComputeKernel collisionKernel;
    cynnl::vk::ComputeKernel shadowAoKernel;
    cynnl::vk::ComputeKernel raycastKernel;
    cynnl::vk::ComputeKernel csgKernel;
    cynnl::vk::ComputeKernel indirectDispatchKernel;

    Status ensureKernel(cynnl::vk::ComputeKernel& dst, std::string_view progName,
                        uint32_t bufCount, uint32_t pcBytes) {
        if (dst.valid()) return Status::success();
        auto spvRes = resolveSpirv(shaderSource, progName);
        if (!spvRes.ok()) return spvRes.status();
        cynnl::vk::ComputeKernelDesc kd{};
        kd.spirv = spvRes.value();
        kd.entryPoint = "main";
        kd.storageBufferCount = bufCount;
        kd.pushConstantBytes = pcBytes;
        kd.pipelineCache = pipelineCache;
        auto k = cynnl::vk::ComputeKernel::create(ctx, kd);
        if (!k.ok()) return k.status();
        dst = std::move(k.value());
        return Status::success();
    }
};

VkSdfSession::VkSdfSession() = default;
VkSdfSession::~VkSdfSession() = default;
VkSdfSession::VkSdfSession(VkSdfSession&&) noexcept = default;
VkSdfSession& VkSdfSession::operator=(VkSdfSession&&) noexcept = default;

Result<VkSdfSession> VkSdfSession::createUnuploaded(
    const cynnl::vk::VkContext& ctx,
    const SdfAsset& asset,
    const VkSdfSessionCreateInfo& info)
{
    if (!ctx.valid() || !asset.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkSdfSession::create: invalid VkContext or SdfAsset");
    }

    auto impl = std::make_unique<Impl>();
    impl->ctx = ctx;
    impl->meta = asset.meta;
    impl->useEma = info.useEmaWeights;

    const auto& caps = ctx.capabilities();
    impl->bdaEnabled = info.enableDeviceAddress && caps.supportsBufferDeviceAddress && caps.supportsInt64;

    // 1. Create underlying CyNNL 0.4.0 VkNetwork (inference-only, zero optimizer VRAM)
    cynnl::vk::VkNetworkCreateInfo netInfo{};
    netInfo.config = asset.network.config();
    netInfo.maxBatchSize = std::max(info.maxBatchInferSize, 1024u);
    netInfo.inferBackend = info.inferBackend;
    netInfo.trainBackend = cynnl::ExecutionBackend::Auto;
    netInfo.enableTraining = false;
    netInfo.enableFusedInference = true;
    netInfo.maxFramesInFlight = info.maxFramesInFlight;
    netInfo.pipelineCache = info.pipelineCache;
    netInfo.deviceAddressBuffers = impl->bdaEnabled;

    auto netRes = cynnl::vk::VkNetwork::create(ctx, netInfo);
    if (!netRes.ok()) {
        return netRes.status();
    }
    impl->network = std::move(netRes.value());

    const auto activeBackend = impl->network.activeInferBackend();
    const auto inlineCompat = cynnl::vk::queryInlineCompatibility(asset.network.config(), caps);
    impl->useCoopVec = (activeBackend == cynnl::ExecutionBackend::GpuCoopVec) && inlineCompat.coopVec.supported;
    impl->useDp4a = (activeBackend == cynnl::ExecutionBackend::GpuDp4a) && inlineCompat.dp4a.supported;

    // 2. InlineEvalDesc buffer
    auto nnDescRes = cynnl::vk::InlineEvalDescBuffer::create(ctx, impl->network, impl->useEma);
    if (!nnDescRes.ok()) {
        return nnDescRes.status();
    }
    impl->nnDescBuf = std::move(nnDescRes.value());

    // 3. CoarseGrid3D device-local buffer (or 64-byte dummy if absent)
    VkBufferUsageFlags coarseUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (impl->bdaEnabled) {
        coarseUsage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    impl->coarseGridBytes = asset.coarseGrid.valid() ? cynnl::alignUp64(asset.coarseGrid.byteSize(), 4ull) : 64ull;
    auto cgBufRes = cynnl::vk::GpuBuffer::create(
        ctx, impl->coarseGridBytes, coarseUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!cgBufRes.ok()) {
        return cgBufRes.status();
    }
    impl->coarseGridBuf = std::move(cgBufRes.value());

    // 4. Domain descriptor buffer (host-visible for immediate fill)
    auto domBufRes = cynnl::vk::GpuBuffer::create(
        ctx, sizeof(GpuSdfDomainDesc),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!domBufRes.ok()) {
        return domBufRes.status();
    }
    impl->domainDescBuf = std::move(domBufRes.value());

    const GpuSdfDomainDesc domDesc = buildDomainDesc(
        asset.meta, asset.coarseGrid, impl->bdaEnabled ? impl->coarseGridBuf.deviceAddress() : 0ull);
    if (auto st = impl->domainDescBuf.uploadHost(&domDesc, sizeof(domDesc)); !st.ok()) {
        return st;
    }

    // Populate cached GpuSdfAssetDesc (BDA)
    impl->cachedAssetDesc.domain = domDesc;
    impl->cachedAssetDesc.nnDesc = impl->nnDescBuf.desc();
    if (impl->bdaEnabled) {
        auto addrRes = cynnl::vk::inlineInferAddresses(impl->network, impl->useEma);
        if (!addrRes.ok()) {
            return addrRes.status();
        }
        impl->cachedAssetDesc.nnAddr = addrRes.value();
    }

    // 5. Dummy buffer & indirect dispatch args buffer
    auto dummyRes = cynnl::vk::GpuBuffer::create(
        ctx, 64u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!dummyRes.ok()) {
        return dummyRes.status();
    }
    impl->dummyU32Buf = std::move(dummyRes.value());
    const uint32_t zeros[16] = {};
    (void)impl->dummyU32Buf.uploadHost(zeros, sizeof(zeros));

    auto indRes = cynnl::vk::GpuBuffer::create(
        ctx, 16u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!indRes.ok()) {
        return indRes.status();
    }
    impl->indirectArgsBuf = std::move(indRes.value());

    // 6. Descriptor arena
    cynnl::vk::DescriptorArenaDesc arenaDesc{};
    arenaDesc.frameSlots = std::max(info.maxFramesInFlight, 3u);
    arenaDesc.maxBuffersPerSet = 16u;
    auto arenaRes = cynnl::vk::DescriptorArena::create(ctx, arenaDesc);
    if (!arenaRes.ok()) {
        return arenaRes.status();
    }
    impl->arena = std::move(arenaRes.value());

    // 7. Store shader source & pipeline cache for lazy pipeline creation (zero upfront compile stall)
    impl->shaderSource = info.shaderSource;
    impl->pipelineCache = info.pipelineCache;

    VkSdfSession sess;
    sess.impl_ = std::move(impl);
    return sess;
}

uint64_t VkSdfSession::uploadStagingBytes() const noexcept {
    if (!impl_) return 0ull;
    const uint64_t nnBytes = cynnl::alignUp64(impl_->network.uploadStagingBytes(), 64ull);
    return nnBytes + impl_->coarseGridBytes;
}

Status VkSdfSession::recordUpload(
    VkCommandBuffer cmd, const SdfAsset& asset, const cynnl::vk::StagingRange& staging)
{
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "VkSdfSession: uninitialized");
    }
    const uint64_t nnAligned = cynnl::alignUp64(impl_->network.uploadStagingBytes(), 64ull);
    const uint64_t totalNeeded = nnAligned + impl_->coarseGridBytes;
    if (!staging.buffer.valid() || staging.mapped == nullptr || staging.buffer.size < totalNeeded) {
        return Status::error(StatusCode::InvalidArgument, "VkSdfSession::recordUpload: staging range too small");
    }

    cynnl::vk::StagingRange nnStage{
        {staging.buffer.buffer, staging.buffer.offset, impl_->network.uploadStagingBytes(), 0},
        staging.mapped
    };
    if (auto st = impl_->network.recordUploadFromCpu(cmd, asset.network, nnStage); !st.ok()) {
        return st;
    }

    if (asset.coarseGrid.valid()) {
        auto* dstBytes = static_cast<uint8_t*>(staging.mapped) + nnAligned;
        const auto fp16 = asset.coarseGrid.dataFp16();
        std::memcpy(dstBytes, fp16.data(), fp16.size() * sizeof(uint16_t));
        if (impl_->coarseGridBytes > fp16.size() * sizeof(uint16_t)) {
            std::memset(dstBytes + fp16.size() * sizeof(uint16_t), 0,
                        impl_->coarseGridBytes - fp16.size() * sizeof(uint16_t));
        }

        VkBufferCopy copy{};
        copy.srcOffset = staging.buffer.offset + nnAligned;
        copy.dstOffset = 0;
        copy.size = impl_->coarseGridBytes;
        impl_->ctx.table().vkCmdCopyBuffer(cmd, staging.buffer.buffer, impl_->coarseGridBuf.handle(), 1u, &copy);
        impl_->ctx.barrierTransferToCompute(cmd);
    }

    return Status::success();
}

Result<VkSdfSession> VkSdfSession::create(
    const cynnl::vk::VkContext& ctx,
    VkQueue queue,
    VkCommandPool cmdPool,
    const SdfAsset& asset,
    const VkSdfSessionCreateInfo& info)
{
    auto sessRes = createUnuploaded(ctx, asset, info);
    if (!sessRes.ok()) {
        return sessRes.status();
    }
    VkSdfSession sess = std::move(sessRes.value());

    // Upload network weights via CyNNL's synchronous upload
    if (auto st = sess.impl_->network.uploadFromCpu(queue, cmdPool, asset.network); !st.ok()) {
        return st;
    }
    // Refresh InlineEvalDesc after upload (updates CoopVec/DP4a flags)
    if (auto st = sess.impl_->nnDescBuf.update(sess.impl_->network, sess.impl_->useEma); !st.ok()) {
        return st;
    }
    sess.impl_->cachedAssetDesc.nnDesc = sess.impl_->nnDescBuf.desc();

    // Upload CoarseGrid3D via temporary host staging buffer
    if (asset.coarseGrid.valid()) {
        auto stgRes = cynnl::vk::GpuBuffer::create(
            ctx, sess.impl_->coarseGridBytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!stgRes.ok()) {
            return stgRes.status();
        }
        std::vector<uint8_t> tmp(static_cast<size_t>(sess.impl_->coarseGridBytes), 0u);
        std::memcpy(tmp.data(), asset.coarseGrid.dataFp16().data(), asset.coarseGrid.byteSize());
        if (auto st = stgRes.value().uploadHost(tmp.data(), tmp.size()); !st.ok()) {
            return st;
        }
        auto subSt = cynnl::vk::submitOneShot(ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
            VkBufferCopy copy{0, 0, sess.impl_->coarseGridBytes};
            ctx.table().vkCmdCopyBuffer(cmd, stgRes.value().handle(), sess.impl_->coarseGridBuf.handle(), 1u, &copy);
            ctx.barrierTransferToCompute(cmd);
        });
        if (!subSt.ok()) {
            return subSt;
        }
    }

    return sess;
}

void VkSdfSession::beginFrame(uint32_t frameSlot) noexcept {
    if (!impl_) return;
    impl_->network.beginFrame(frameSlot);
    impl_->arena.beginFrame(frameSlot % impl_->arena.frameSlotCount());
}

void VkSdfSession::setSyncScope(const cynnl::vk::SyncScope& scope) noexcept {
    if (!impl_) return;
    impl_->network.setSyncScope(scope);
}

Status VkSdfSession::recordQueryDistance(
    VkCommandBuffer cmd,
    cynnl::vk::BufferSlice positionsVec4Buf,
    cynnl::vk::BufferSlice outNormalDistVec4Buf,
    uint32_t count,
    bool computeNormals,
    bool allowCoarseEarlyOut)
{
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkSdfSession: uninitialized");
    if (count == 0u) return Status::success();

    std::string_view qProg = impl_->useCoopVec ? "sdf_query_coopvec"
                           : (impl_->useDp4a ? "sdf_query_dp4a" : "sdf_query_fp16");
    if (auto st = impl_->ensureKernel(impl_->queryKernel, qProg, impl_->useDp4a ? 12u : 13u, 16u); !st.ok()) {
        return st;
    }

    const auto bindings = cynnl::vk::inlineInferBindings(impl_->network, impl_->useEma);
    auto validOrDummy = [&](cynnl::vk::InlineBinding b) -> cynnl::vk::BufferSlice {
        const auto s = bindings[b];
        return s.valid() ? s : impl_->dummyU32Buf.slice();
    };

    struct { uint32_t count, computeNormals, allowCoarse, pad0; } pc{
        count, computeNormals ? 1u : 0u, allowCoarseEarlyOut ? 1u : 0u, 0u
    };

    impl_->ctx.barrierAllComputeTransfer(cmd);

    if (impl_->useDp4a) {
        const cynnl::vk::BufferSlice bufs[12] = {
            impl_->domainDescBuf.slice(),
            impl_->nnDescBuf.slice(),
            impl_->coarseGridBuf.slice(),
            validOrDummy(cynnl::vk::InlineBinding::EncodingSlices),
            validOrDummy(cynnl::vk::InlineBinding::GridLevels),
            validOrDummy(cynnl::vk::InlineBinding::EncodingParamsFp16),
            validOrDummy(cynnl::vk::InlineBinding::MlpLayers),
            validOrDummy(cynnl::vk::InlineBinding::Int8Weights),
            validOrDummy(cynnl::vk::InlineBinding::Int8Scales),
            validOrDummy(cynnl::vk::InlineBinding::MlpFp32),
            positionsVec4Buf,
            outNormalDistVec4Buf
        };
        if (auto st = impl_->queryKernel.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
            return st;
        }
    } else {
        const cynnl::vk::BufferSlice bufs[13] = {
            impl_->domainDescBuf.slice(),
            impl_->nnDescBuf.slice(),
            impl_->coarseGridBuf.slice(),
            validOrDummy(cynnl::vk::InlineBinding::EncodingSlices),
            validOrDummy(cynnl::vk::InlineBinding::GridLevels),
            validOrDummy(cynnl::vk::InlineBinding::EncodingParamsFp16),
            validOrDummy(cynnl::vk::InlineBinding::MlpLayers),
            validOrDummy(cynnl::vk::InlineBinding::MlpFp16),
            validOrDummy(cynnl::vk::InlineBinding::CoopLayers),
            validOrDummy(cynnl::vk::InlineBinding::CoopWeights),
            validOrDummy(cynnl::vk::InlineBinding::CoopBiases),
            positionsVec4Buf,
            outNormalDistVec4Buf
        };
        if (auto st = impl_->queryKernel.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
            return st;
        }
    }

    const uint64_t groups = (static_cast<uint64_t>(count) + 63ull) / 64ull;
    impl_->queryKernel.dispatchLinear(cmd, groups);
    return Status::success();
}

Status VkSdfSession::recordQueryNormalizedBatch(
    VkCommandBuffer cmd,
    cynnl::vk::BufferSlice positionsNormBuf,
    cynnl::vk::BufferSlice outDistNormBuf,
    uint32_t count)
{
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkSdfSession: uninitialized");
    return impl_->network.recordInfer(cmd, positionsNormBuf, outDistNormBuf, count, impl_->useEma, 0u);
}

Status VkSdfSession::recordResolveParticleCollisions(
    VkCommandBuffer cmd,
    cynnl::vk::BufferSlice particlesBuf,
    cynnl::vk::BufferSlice resultsBuf,
    uint32_t particleCount,
    const CollisionDispatchOptions& opts)
{
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkSdfSession: uninitialized");
    if (particleCount == 0u) return Status::success();
    if (auto st = impl_->ensureKernel(impl_->collisionKernel,
                                      impl_->useCoopVec ? "sdf_collision_coopvec" : "sdf_collision_fp16",
                                      14u, 16u); !st.ok()) {
        return st;
    }

    const auto bindings = cynnl::vk::inlineInferBindings(impl_->network, impl_->useEma);
    auto validOrDummy = [&](cynnl::vk::InlineBinding b) -> cynnl::vk::BufferSlice {
        const auto s = bindings[b];
        return s.valid() ? s : impl_->dummyU32Buf.slice();
    };

    const cynnl::vk::BufferSlice bufs[14] = {
        impl_->domainDescBuf.slice(),
        impl_->nnDescBuf.slice(),
        impl_->coarseGridBuf.slice(),
        validOrDummy(cynnl::vk::InlineBinding::EncodingSlices),
        validOrDummy(cynnl::vk::InlineBinding::GridLevels),
        validOrDummy(cynnl::vk::InlineBinding::EncodingParamsFp16),
        validOrDummy(cynnl::vk::InlineBinding::MlpLayers),
        validOrDummy(cynnl::vk::InlineBinding::MlpFp16),
        validOrDummy(cynnl::vk::InlineBinding::CoopLayers),
        validOrDummy(cynnl::vk::InlineBinding::CoopWeights),
        validOrDummy(cynnl::vk::InlineBinding::CoopBiases),
        particlesBuf,
        resultsBuf,
        impl_->dummyU32Buf.slice()
    };

    struct { uint32_t maxCount, resolveElastic, useCoarse, useIndirect; } pc{
        particleCount, opts.resolveElastic ? 1u : 0u, opts.useCoarseEarlyOut ? 1u : 0u, 0u
    };

    impl_->ctx.barrierAllComputeTransfer(cmd);
    if (auto st = impl_->collisionKernel.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
        return st;
    }
    const uint64_t groups = (static_cast<uint64_t>(particleCount) + 63ull) / 64ull;
    impl_->collisionKernel.dispatchLinear(cmd, groups);
    return Status::success();
}

Status VkSdfSession::recordResolveParticleCollisionsIndirect(
    VkCommandBuffer cmd,
    cynnl::vk::BufferSlice particlesBuf,
    cynnl::vk::BufferSlice resultsBuf,
    cynnl::vk::BufferSlice indirectCountBuf,
    uint32_t maxParticles,
    const CollisionDispatchOptions& opts)
{
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkSdfSession: uninitialized");
    if (maxParticles == 0u) return Status::success();
    if (auto st = impl_->ensureKernel(impl_->indirectDispatchKernel, "sdf_indirect_dispatch", 2u, 16u); !st.ok()) {
        return st;
    }
    if (auto st = impl_->ensureKernel(impl_->collisionKernel,
                                      impl_->useCoopVec ? "sdf_collision_coopvec" : "sdf_collision_fp16",
                                      14u, 16u); !st.ok()) {
        return st;
    }

    impl_->ctx.barrierAllComputeTransfer(cmd);

    // 1. Build VkDispatchIndirectCommand on GPU
    {
        struct { uint32_t maxCount, groupSize, maxGroupsX, pad0; } ipc{
            maxParticles, 64u, cynnl::vk::effectiveMaxGroupCountX(impl_->ctx.limits()), 0u
        };
        const cynnl::vk::BufferSlice ibufs[2] = { indirectCountBuf, impl_->indirectArgsBuf.slice() };
        if (auto st = impl_->indirectDispatchKernel.bind(cmd, ibufs, &ipc, sizeof(ipc), &impl_->arena); !st.ok()) {
            return st;
        }
        impl_->indirectDispatchKernel.dispatch(cmd, 1u, 1u, 1u);
        impl_->ctx.barrierComputeToIndirectAndCompute(cmd);
    }

    // 2. Dispatch collision kernel indirectly
    const auto bindings = cynnl::vk::inlineInferBindings(impl_->network, impl_->useEma);
    auto validOrDummy = [&](cynnl::vk::InlineBinding b) -> cynnl::vk::BufferSlice {
        const auto s = bindings[b];
        return s.valid() ? s : impl_->dummyU32Buf.slice();
    };
    const cynnl::vk::BufferSlice bufs[14] = {
        impl_->domainDescBuf.slice(),
        impl_->nnDescBuf.slice(),
        impl_->coarseGridBuf.slice(),
        validOrDummy(cynnl::vk::InlineBinding::EncodingSlices),
        validOrDummy(cynnl::vk::InlineBinding::GridLevels),
        validOrDummy(cynnl::vk::InlineBinding::EncodingParamsFp16),
        validOrDummy(cynnl::vk::InlineBinding::MlpLayers),
        validOrDummy(cynnl::vk::InlineBinding::MlpFp16),
        validOrDummy(cynnl::vk::InlineBinding::CoopLayers),
        validOrDummy(cynnl::vk::InlineBinding::CoopWeights),
        validOrDummy(cynnl::vk::InlineBinding::CoopBiases),
        particlesBuf,
        resultsBuf,
        indirectCountBuf
    };

    struct { uint32_t maxCount, resolveElastic, useCoarse, useIndirect; } pc{
        maxParticles, opts.resolveElastic ? 1u : 0u, opts.useCoarseEarlyOut ? 1u : 0u, 1u
    };
    if (auto st = impl_->collisionKernel.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
        return st;
    }
    impl_->ctx.table().vkCmdDispatchIndirect(cmd, impl_->indirectArgsBuf.handle(), 0u);
    return Status::success();
}

Status VkSdfSession::recordSoftShadowAo(
    VkCommandBuffer cmd,
    cynnl::vk::BufferSlice worldPosVec4Buf,
    cynnl::vk::BufferSlice worldNormalVec4Buf,
    cynnl::vk::BufferSlice outShadowAoVec2Buf,
    uint32_t pixelCount,
    const ShadowAoParams& params)
{
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkSdfSession: uninitialized");
    if (pixelCount == 0u) return Status::success();
    if (auto st = impl_->ensureKernel(impl_->shadowAoKernel,
                                      impl_->useCoopVec ? "sdf_shadow_ao_coopvec" : "sdf_shadow_ao_fp16",
                                      14u, sizeof(GpuShadowAoParams)); !st.ok()) {
        return st;
    }

    const auto bindings = cynnl::vk::inlineInferBindings(impl_->network, impl_->useEma);
    auto validOrDummy = [&](cynnl::vk::InlineBinding b) -> cynnl::vk::BufferSlice {
        const auto s = bindings[b];
        return s.valid() ? s : impl_->dummyU32Buf.slice();
    };

    const cynnl::vk::BufferSlice bufs[14] = {
        impl_->domainDescBuf.slice(),
        impl_->nnDescBuf.slice(),
        impl_->coarseGridBuf.slice(),
        validOrDummy(cynnl::vk::InlineBinding::EncodingSlices),
        validOrDummy(cynnl::vk::InlineBinding::GridLevels),
        validOrDummy(cynnl::vk::InlineBinding::EncodingParamsFp16),
        validOrDummy(cynnl::vk::InlineBinding::MlpLayers),
        validOrDummy(cynnl::vk::InlineBinding::MlpFp16),
        validOrDummy(cynnl::vk::InlineBinding::CoopLayers),
        validOrDummy(cynnl::vk::InlineBinding::CoopWeights),
        validOrDummy(cynnl::vk::InlineBinding::CoopBiases),
        worldPosVec4Buf,
        worldNormalVec4Buf,
        outShadowAoVec2Buf
    };

    const GpuShadowAoParams pc = toGpuShadowAoParams(params, pixelCount);
    impl_->ctx.barrierAllComputeTransfer(cmd);
    if (auto st = impl_->shadowAoKernel.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
        return st;
    }
    const uint64_t groups = (static_cast<uint64_t>(pixelCount) + 63ull) / 64ull;
    impl_->shadowAoKernel.dispatchLinear(cmd, groups);
    return Status::success();
}

Status VkSdfSession::recordRaycast(
    VkCommandBuffer cmd,
    cynnl::vk::BufferSlice raysBuf,
    cynnl::vk::BufferSlice hitsBuf,
    uint32_t rayCount,
    const RaycastParams& params)
{
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkSdfSession: uninitialized");
    if (rayCount == 0u) return Status::success();
    if (auto st = impl_->ensureKernel(impl_->raycastKernel,
                                      impl_->useCoopVec ? "sdf_raycast_coopvec" : "sdf_raycast_fp16",
                                      13u, 16u); !st.ok()) {
        return st;
    }

    const auto bindings = cynnl::vk::inlineInferBindings(impl_->network, impl_->useEma);
    auto validOrDummy = [&](cynnl::vk::InlineBinding b) -> cynnl::vk::BufferSlice {
        const auto s = bindings[b];
        return s.valid() ? s : impl_->dummyU32Buf.slice();
    };

    const cynnl::vk::BufferSlice bufs[13] = {
        impl_->domainDescBuf.slice(),
        impl_->nnDescBuf.slice(),
        impl_->coarseGridBuf.slice(),
        validOrDummy(cynnl::vk::InlineBinding::EncodingSlices),
        validOrDummy(cynnl::vk::InlineBinding::GridLevels),
        validOrDummy(cynnl::vk::InlineBinding::EncodingParamsFp16),
        validOrDummy(cynnl::vk::InlineBinding::MlpLayers),
        validOrDummy(cynnl::vk::InlineBinding::MlpFp16),
        validOrDummy(cynnl::vk::InlineBinding::CoopLayers),
        validOrDummy(cynnl::vk::InlineBinding::CoopWeights),
        validOrDummy(cynnl::vk::InlineBinding::CoopBiases),
        raysBuf,
        hitsBuf
    };
    struct { uint32_t rayCount, maxSteps, useCoarse, pad0; } pc{
        rayCount, params.maxSteps, params.useCoarseEarlyOut, 0u
    };

    impl_->ctx.barrierAllComputeTransfer(cmd);
    if (auto st = impl_->raycastKernel.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
        return st;
    }
    const uint64_t groups = (static_cast<uint64_t>(rayCount) + 63ull) / 64ull;
    impl_->raycastKernel.dispatchLinear(cmd, groups);
    return Status::success();
}

Status VkSdfSession::recordEvalCsg(
    VkCommandBuffer cmd,
    cynnl::vk::BufferSlice assetsDescBuf,
    cynnl::vk::BufferSlice instancesBuf,
    uint32_t instanceCount,
    cynnl::vk::BufferSlice positionsVec4Buf,
    cynnl::vk::BufferSlice outNormalDistVec4Buf,
    uint32_t pointCount,
    bool computeNormals,
    float normalStepWorld,
    uint32_t assetCount)
{
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkSdfSession: uninitialized");
    if (!impl_->bdaEnabled) {
        return Status::error(StatusCode::Unsupported, "recordEvalCsg requires bufferDeviceAddress + shaderInt64");
    }
    if (pointCount == 0u || instanceCount == 0u) return Status::success();
    if (auto st = impl_->ensureKernel(impl_->csgKernel,
                                      impl_->useCoopVec ? "sdf_csg_eval_coopvec" : "sdf_csg_eval_fp16",
                                      4u, 20u); !st.ok()) {
        return st;
    }

    const cynnl::vk::BufferSlice bufs[4] = {
        assetsDescBuf,
        instancesBuf,
        positionsVec4Buf,
        outNormalDistVec4Buf
    };
    struct { uint32_t pointCount, instanceCount, computeNormals; float normalStepWorld; uint32_t assetCount; } pc{
        pointCount, instanceCount, computeNormals ? 1u : 0u, normalStepWorld,
        static_cast<uint32_t>(std::min<uint64_t>(assetCount, assetsDescBuf.size / sizeof(GpuSdfAssetDesc)))
    };

    impl_->ctx.barrierAllComputeTransfer(cmd);
    if (auto st = impl_->csgKernel.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
        return st;
    }
    const uint64_t groups = (static_cast<uint64_t>(pointCount) + 63ull) / 64ull;
    impl_->csgKernel.dispatchLinear(cmd, groups);
    return Status::success();
}

bool VkSdfSession::valid() const noexcept { return impl_ != nullptr; }
const SdfAssetMeta& VkSdfSession::meta() const noexcept { return impl_->meta; }
const GpuSdfAssetDesc& VkSdfSession::assetDesc() const noexcept { return impl_->cachedAssetDesc; }
cynnl::ExecutionBackend VkSdfSession::activeInferBackend() const noexcept {
    return impl_ ? impl_->network.activeInferBackend() : cynnl::ExecutionBackend::CpuRef;
}
bool VkSdfSession::usingCoopVecInline() const noexcept { return impl_ && impl_->useCoopVec; }
bool VkSdfSession::usingDp4aInline() const noexcept { return impl_ && impl_->useDp4a; }
bool VkSdfSession::deviceAddressEnabled() const noexcept { return impl_ && impl_->bdaEnabled; }
cynnl::vk::BufferSlice VkSdfSession::domainDescBuffer() const noexcept {
    return impl_ ? impl_->domainDescBuf.slice() : cynnl::vk::BufferSlice{};
}
cynnl::vk::BufferSlice VkSdfSession::coarseGridBuffer() const noexcept {
    return impl_ ? impl_->coarseGridBuf.slice() : cynnl::vk::BufferSlice{};
}
const cynnl::vk::VkNetwork& VkSdfSession::network() const noexcept { return impl_->network; }

} // namespace cynsdf::vk
