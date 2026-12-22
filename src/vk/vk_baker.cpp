// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/vk/vk_baker.hpp"

#include "../bake/learning_rate.hpp"

#include <cynnl/vk/buffer.hpp>
#include <cynnl/vk/compute_kernel.hpp>
#include <cynnl/vk/network.hpp>

#if CYNSDF_HAS_HEADLESS_HOST
#include <cynnl/vk/headless_host.hpp>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>

namespace cynsdf::vk {

namespace {

Result<std::span<const uint32_t>> resolveBakerSpirv(const IShaderBinarySource* src, std::string_view name) {
    if (src != nullptr) {
        auto s = src->spirv(name);
        if (!s.empty()) return s;
    }
    auto emb = embeddedSpirv(name);
    if (!emb.empty()) return emb;
    return Status::error(StatusCode::Unsupported, "Missing CyNSDF baker SPIR-V: " + std::string(name));
}

// The host's pipeline cache, or a temporary one when it has none.
class PipelineCacheScope {
public:
    explicit PipelineCacheScope(const cynnl::vk::VkContext& ctx) : ctx_(ctx), handle_(ctx.pipelineCache()) {
        if (handle_ != VK_NULL_HANDLE) return;
        VkPipelineCacheCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        owned_ = ctx_.table().vkCreatePipelineCache(ctx_.device(), &info, nullptr, &handle_) == VK_SUCCESS;
        if (!owned_) handle_ = VK_NULL_HANDLE; // only slower
    }
    ~PipelineCacheScope() {
        if (owned_) ctx_.table().vkDestroyPipelineCache(ctx_.device(), handle_, nullptr);
    }
    PipelineCacheScope(const PipelineCacheScope&) = delete;
    PipelineCacheScope& operator=(const PipelineCacheScope&) = delete;

    [[nodiscard]] VkPipelineCache handle() const noexcept { return handle_; }

private:
    cynnl::vk::VkContext ctx_;
    VkPipelineCache handle_ = VK_NULL_HANDLE;
    bool owned_ = false;
};

} // namespace

Result<SdfAsset> bakeSdfGpu(
    const cynnl::vk::VkContext& ctx,
    VkQueue queue,
    VkCommandPool cmdPool,
    const std::function<float(Vec3 worldPos)>& evalWorldSdf,
    const Aabb& tightWorldBounds,
    const BakeOptions& options,
    const std::function<Vec3(cynnl::Rng&)>& optionalSurfaceSampler,
    const IShaderBinarySource* shaderSource)
{
    if (!ctx.valid() || !evalWorldSdf || !tightWorldBounds.valid()) {
        return Status::error(StatusCode::InvalidArgument, "bakeSdfGpu: invalid context, SDF callback, or bounds");
    }

    const auto t0 = std::chrono::steady_clock::now();

    const Aabb paddedBounds = tightWorldBounds.expandedByFraction(options.boundsPadding);
    const SdfDomain domain = SdfDomain::fromBounds(paddedBounds);

    // 1. Build CoarseGrid3D on CPU (16^3 or 32^3 is sub-millisecond in parallel)
    const uint32_t coarseRes = (options.coarseGridResolution > 0u)
                                   ? options.coarseGridResolution
                                   : defaultCoarseGridResolution(options.preset);
    auto coarseResObj = CoarseGrid3D::buildFromWorldSdf(domain, coarseRes, coarseRes, coarseRes, evalWorldSdf);
    if (!coarseResObj.ok()) {
        return coarseResObj.status();
    }

    // 2. Generate stratified training sample pool (60% near-surface, 30% mid-band, 10% uniform)
    auto dsRes = generateStratifiedDataset(domain, evalWorldSdf, options, optionalSurfaceSampler);
    if (!dsRes.ok()) {
        return dsRes.status();
    }
    const auto& ds = dsRes.value();

    // 3. Create CPU + GPU CyNNL 0.4.0 network
    cynnl::NetworkConfig netCfg = makePresetNetworkConfig(options.preset, options.hiddenActivation, options.seed);
    netCfg.optimizer.learningRate = options.learningRate;
    netCfg.optimizer.encodingLearningRate = options.encodingLearningRate;
    netCfg.ema.enabled = options.enableEma;
    if (options.totalSteps < 500u && options.totalSteps > 0u) {
        netCfg.ema.decay = std::min(netCfg.ema.decay, std::max(0.90f, 1.0f - 6.0f / static_cast<float>(options.totalSteps)));
    }

    auto cpuNetRes = cynnl::CpuNetwork::create(netCfg);
    if (!cpuNetRes.ok()) {
        return cpuNetRes.status();
    }
    cynnl::CpuNetwork cpuNet = std::move(cpuNetRes.value());

    const uint32_t sdfB = std::min(options.sdfBatchSize, ds.count);
    const uint32_t eikB = options.eikonalBatchSize;
    const uint32_t totalB = sdfB + 4u * eikB;

    cynnl::vk::VkNetworkCreateInfo vkNetInfo{};
    vkNetInfo.maxBatchSize = totalB;
    vkNetInfo.maxTrainBatchSize = totalB;
    vkNetInfo.maxInferBatchSize = totalB;
    vkNetInfo.inferBackend = cynnl::ExecutionBackend::Auto;
    vkNetInfo.trainBackend = cynnl::ExecutionBackend::Auto;
    vkNetInfo.enableTraining = true;
    vkNetInfo.enableFusedInference = true;

    // The networks of the successive learning rates use the same pipelines: compiled once.
    const PipelineCacheScope pipelineCache(ctx);
    vkNetInfo.pipelineCache = pipelineCache.handle();
    cynnl::vk::VkNetwork vkNet;

    // 4. Create GPU kernels (batch packer + Eikonal split loss)
    cynnl::vk::DescriptorArenaDesc arenaDesc{};
    arenaDesc.frameSlots = 3u;
    arenaDesc.setsPerPool = 512u;
    arenaDesc.maxBuffersPerSet = 8u;
    auto arenaRes = cynnl::vk::DescriptorArena::create(ctx, arenaDesc);
    if (!arenaRes.ok()) return arenaRes.status();
    auto arena = std::move(arenaRes.value());

    auto packSpv = resolveBakerSpirv(shaderSource, "sdf_pack_eikonal_batch");
    if (!packSpv.ok()) return packSpv.status();
    auto lossSpv = resolveBakerSpirv(shaderSource, "sdf_eikonal_loss");
    if (!lossSpv.ok()) return lossSpv.status();

    cynnl::vk::ComputeKernelDesc packKd{};
    packKd.spirv = packSpv.value();
    packKd.entryPoint = "main";
    packKd.storageBufferCount = 4u;
    packKd.pushConstantBytes = 32u;
    auto packKernelRes = cynnl::vk::ComputeKernel::create(ctx, packKd);
    if (!packKernelRes.ok()) return packKernelRes.status();
    auto packKernel = std::move(packKernelRes.value());

    cynnl::vk::ComputeKernelDesc lossKd{};
    lossKd.spirv = lossSpv.value();
    lossKd.entryPoint = "main";
    lossKd.storageBufferCount = 3u;
    lossKd.pushConstantBytes = 32u;
    auto lossKernelRes = cynnl::vk::ComputeKernel::create(ctx, lossKd);
    if (!lossKernelRes.ok()) return lossKernelRes.status();
    auto lossKernel = std::move(lossKernelRes.value());

    // 5. Upload stratified dataset pool to DEVICE_LOCAL buffers
    const VkDeviceSize poolPtsBytes = static_cast<VkDeviceSize>(ds.pointsNorm.size()) * sizeof(float);
    const VkDeviceSize poolTgtBytes = static_cast<VkDeviceSize>(ds.distancesNorm.size()) * sizeof(float);

    auto makeDevBuf = [&](VkDeviceSize bytes) {
        return cynnl::vk::GpuBuffer::create(
            ctx, bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    };
    auto poolPtsBufRes = makeDevBuf(poolPtsBytes);
    auto poolTgtBufRes = makeDevBuf(poolTgtBytes);
    auto batchInBufRes = makeDevBuf(static_cast<VkDeviceSize>(totalB) * 3ull * sizeof(float));
    auto batchTgtBufRes = makeDevBuf(static_cast<VkDeviceSize>(sdfB) * sizeof(float));
    auto batchDLdOutBufRes = makeDevBuf(static_cast<VkDeviceSize>(totalB) * sizeof(float));
    if (!poolPtsBufRes.ok()) return poolPtsBufRes.status();
    if (!poolTgtBufRes.ok()) return poolTgtBufRes.status();
    if (!batchInBufRes.ok()) return batchInBufRes.status();
    if (!batchTgtBufRes.ok()) return batchTgtBufRes.status();
    if (!batchDLdOutBufRes.ok()) return batchDLdOutBufRes.status();

    auto poolPtsBuf = std::move(poolPtsBufRes.value());
    auto poolTgtBuf = std::move(poolTgtBufRes.value());
    auto batchInBuf = std::move(batchInBufRes.value());
    auto batchTgtBuf = std::move(batchTgtBufRes.value());
    auto batchDLdOutBuf = std::move(batchDLdOutBufRes.value());

    // Staging upload of pool
    {
        auto stgRes = cynnl::vk::GpuBuffer::create(
            ctx, poolPtsBytes + poolTgtBytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!stgRes.ok()) return stgRes.status();
        auto& stg = stgRes.value();
        if (auto st = stg.uploadHost(ds.pointsNorm.data(), poolPtsBytes, 0); !st.ok()) return st;
        if (auto st = stg.uploadHost(ds.distancesNorm.data(), poolTgtBytes, poolPtsBytes); !st.ok()) return st;

        auto subSt = cynnl::vk::submitOneShot(ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
            VkBufferCopy c0{0, 0, poolPtsBytes};
            VkBufferCopy c1{poolPtsBytes, 0, poolTgtBytes};
            ctx.table().vkCmdCopyBuffer(cmd, stg.handle(), poolPtsBuf.handle(), 1u, &c0);
            ctx.table().vkCmdCopyBuffer(cmd, stg.handle(), poolTgtBuf.handle(), 1u, &c1);
            ctx.barrierTransferToCompute(cmd);
        });
        if (!subSt.ok()) return subSt;
    }

    // 6. GPU training loop, several steps per submission (zero CPU stall per step)
    const uint32_t totalTasks = sdfB + eikB;
    const uint64_t taskGroups = (static_cast<uint64_t>(totalTasks) + 63ull) / 64ull;
    const cynnl::vk::BufferSlice packBufs[4] = {
        poolPtsBuf.slice(), poolTgtBuf.slice(), batchInBuf.slice(), batchTgtBuf.slice()
    };

    struct PackPC {
        uint32_t poolCount, sdfCount, eikCount, seedLo, seedHi;
        float eikStep;
        uint32_t pad0, pad1;
    };
    struct LossPC {
        uint32_t sdfCount, eikCount;
        float huberDelta, surfaceWeight, surfaceBand, eikonalWeight, eikonalStep, eikonalEpsilon;
    };
    const LossPC lossPc{
        sdfB, eikB,
        options.lossParams.huberDelta,
        options.lossParams.surfaceWeight,
        options.lossParams.surfaceBand,
        options.lossParams.eikonalWeight,
        options.lossParams.eikonalStep,
        options.lossParams.eikonalEpsilon
    };

    auto runStage = [&](cynnl::vk::VkNetwork& net, uint32_t startStep, uint32_t endStep) -> Status {
        const cynnl::vk::BufferSlice lossBufs[3] = {
            net.trainOutputsBuffer(), batchTgtBuf.slice(), batchDLdOutBuf.slice()
        };
        constexpr uint32_t kStepsPerSubmit = 16u; // TDR-safe on iGPUs & ARM64 mobile GPUs
        Status recordErr = Status::success();
        for (uint32_t stepBase = startStep; stepBase < endStep; stepBase += kStepsPerSubmit) {
            const uint32_t stepEnd = std::min(stepBase + kStepsPerSubmit, endStep);
            arena.beginFrame((stepBase / kStepsPerSubmit) % arena.frameSlotCount());

            auto subSt = cynnl::vk::submitOneShot(ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
                for (uint32_t step = stepBase; step < stepEnd; ++step) {
                    const uint64_t stepSeed = options.seed ^ (0x9e3779b97f4a7c15ull * static_cast<uint64_t>(step + 1u));
                    const PackPC packPc{
                        ds.count, sdfB, eikB,
                        static_cast<uint32_t>(stepSeed & 0xFFFFFFFFull),
                        static_cast<uint32_t>(stepSeed >> 32u),
                        options.lossParams.eikonalStep, 0u, 0u
                    };

                    if (auto st = packKernel.bind(cmd, packBufs, &packPc, sizeof(packPc), &arena,
                                                  cynnl::vk::BindingHint::Static); !st.ok()) {
                        recordErr = st;
                        return;
                    }
                    packKernel.dispatchLinear(cmd, taskGroups);
                    ctx.barrierComputeToCompute(cmd);

                    if (auto st = net.recordTrainForward(cmd, batchInBuf.slice(), {}, totalB, 0u); !st.ok()) {
                        recordErr = st;
                        return;
                    }
                    ctx.barrierComputeToCompute(cmd);

                    if (auto st = lossKernel.bind(cmd, lossBufs, &lossPc, sizeof(lossPc), &arena,
                                                  cynnl::vk::BindingHint::Static); !st.ok()) {
                        recordErr = st;
                        return;
                    }
                    lossKernel.dispatchLinear(cmd, taskGroups);
                    ctx.barrierComputeToCompute(cmd);

                    if (auto st = net.recordTrainBackward(cmd, batchInBuf.slice(), batchDLdOutBuf.slice(),
                                                          totalB, 0u, 1.0f); !st.ok()) {
                        recordErr = st;
                        return;
                    }
                    ctx.barrierComputeToCompute(cmd);
                }
            });
            if (!subSt.ok()) return subSt;
            if (!recordErr.ok()) return recordErr;
        }
        return Status::success();
    };

    const auto stages = detail::learningRateStages(options.totalSteps, options.minLearningRateFactor);
    for (size_t i = 0; i < stages.size(); ++i) {
        if (i > 0u) { // next learning rates: same training, in a new network
            if (auto st = vkNet.downloadToCpu(queue, cmdPool, cpuNet); !st.ok()) {
                return st;
            }
            vkNet = {};
        }
        vkNetInfo.config = detail::withLearningRate(netCfg, stages[i].factor);
        auto vkNetRes = cynnl::vk::VkNetwork::create(ctx, vkNetInfo);
        if (!vkNetRes.ok()) {
            return vkNetRes.status();
        }
        vkNet = std::move(vkNetRes.value());
        if (auto st = vkNet.uploadFromCpu(queue, cmdPool, cpuNet); !st.ok()) {
            return st;
        }
        if (auto st = runStage(vkNet, stages[i].firstStep, stages[i].endStep); !st.ok()) {
            return st;
        }
    }
    if (auto st = vkNet.downloadToCpu(queue, cmdPool, cpuNet); !st.ok()) {
        return st;
    }

    // 7. Fold final EMA weights into master for compact serialization
    if (cpuNet.config().ema.enabled) {
        cpuNet.mlpMasterParams() = cpuNet.mlpEmaParams();
        cpuNet.encMasterParams() = cpuNet.encEmaParams();
        cpuNet.syncDerivedWeights();
    }

    const auto t1 = std::chrono::steady_clock::now();
    const float bakeMs = std::chrono::duration<float, std::milli>(t1 - t0).count();

    SdfAsset asset;
    asset.meta.domain = domain;
    asset.meta.preset = options.preset;
    asset.meta.narrowBandNorm = std::max(0.04f, coarseResObj.value().cellHalfDiagNorm() * 1.5f);
    asset.meta.eikonalStepNorm = options.lossParams.eikonalStep;
    asset.coarseGrid = std::move(coarseResObj.value());
    asset.network = std::move(cpuNet);

    asset.metrics = evaluateBakedAssetMetrics(asset, evalWorldSdf, options.evalSampleCount, options.seed ^ 0xBEEFull);
    asset.metrics.trainingSteps = options.totalSteps;
    asset.metrics.bakeTimeMs = bakeMs;

    if (auto bytesRes = serializeSdfAsset(asset); bytesRes.ok()) {
        asset.updateCompressionMetrics(bytesRes.value().size());
    }

    if (options.verbose) {
        auto ts = vkNet.readTrainState(queue, cmdPool, 0u);
        std::printf("[cynsdf-bake GPU (%s)] %u steps in %.1f ms | surfMAE=%.5f eikErr=%.4f normErr=%.2f deg",
                    ctx.capabilities().deviceName.c_str(), options.totalSteps, bakeMs,
                    asset.metrics.surfaceMaeNorm, asset.metrics.eikonalMeanAbsErr,
                    asset.metrics.normalMeanAngleDeg);
        if (ts.ok()) {
            std::printf(" | applied=%llu skipped=%u ls=%.1f",
                        static_cast<unsigned long long>(ts.value().mlpStep),
                        ts.value().skippedSteps, ts.value().lossScale);
        }
        std::printf("\n");
    }

    return asset;
}

Result<SdfAsset> bakeSdfGpuAuto(
    const std::function<float(Vec3 worldPos)>& evalWorldSdf,
    const Aabb& tightWorldBounds,
    const BakeOptions& options,
    const std::function<Vec3(cynnl::Rng&)>& optionalSurfaceSampler)
{
#if CYNSDF_HAS_HEADLESS_HOST
    cynnl::vk::HeadlessHostOptions hopts{};
    hopts.deviceNameFilter = options.vkDeviceFilter;
    auto hostRes = cynnl::vk::HeadlessHost::create(hopts);
    if (!hostRes.ok()) {
        return hostRes.status();
    }
    auto& host = *hostRes.value();
    return bakeSdfGpu(host.ctx(), host.queue(), host.commandPool(),
                      evalWorldSdf, tightWorldBounds, options, optionalSurfaceSampler);
#else
    (void)evalWorldSdf;
    (void)tightWorldBounds;
    (void)options;
    (void)optionalSurfaceSampler;
    return Status::error(StatusCode::Unsupported, "HeadlessHost not available for bakeSdfGpuAuto");
#endif
}

} // namespace cynsdf::vk
