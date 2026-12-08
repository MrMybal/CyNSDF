// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/bake/baker.hpp"
#include "cynsdf/core/cpu_session.hpp"
#include "cynsdf/vk/shader_source.hpp"
#include "cynsdf/vk/vk_baker.hpp"
#include "cynsdf/vk/vk_session.hpp"

#include <cynnl/vk/buffer.hpp>
#include <cynnl/vk/headless_host.hpp>
#include <doctest/doctest.h>

#include <cmath>
#include <cstdio>
#include <vector>

TEST_CASE("CPU vs GPU parity across FP16, DP4a, CoopMat, CoopVec and SpirvLibrary/StagingRange") {
    cynnl::vk::HeadlessHostOptions hopts{};
    auto hostRes = cynnl::vk::HeadlessHost::create(hopts);
    REQUIRE(hostRes.ok());
    auto& host = *hostRes.value();
    const auto& ctx = host.ctx();
    const auto& caps = ctx.capabilities();

    // Bake a Balanced Torus on GPU quickly
    cynsdf::BakeOptions bopts{};
    bopts.preset = cynsdf::SdfPreset::Balanced;
    bopts.totalSteps = 450u;
    bopts.sdfBatchSize = 2048u;
    bopts.eikonalBatchSize = 512u;
    bopts.samplePoolSize = 32768u;
    bopts.evalSampleCount = 2048u;

    auto assetRes = cynsdf::vk::bakeSdfGpu(
        ctx, host.queue(), host.commandPool(),
        [](cynsdf::Vec3 p) { return cynsdf::evalAnalyticSdf(cynsdf::AnalyticSceneType::Torus, p); },
        cynsdf::analyticSceneBounds(cynsdf::AnalyticSceneType::Torus),
        bopts);
    REQUIRE(assetRes.ok());

    auto assetBytesRes = cynsdf::serializeSdfAsset(assetRes.value());
    REQUIRE(assetBytesRes.ok());
    auto cpuAssetRes = cynsdf::deserializeSdfAsset(assetBytesRes.value());
    REQUIRE(cpuAssetRes.ok());
    auto cpuSessRes = cynsdf::CpuSdfSession::create(std::move(cpuAssetRes.value()));
    REQUIRE(cpuSessRes.ok());
    const auto& cpuSess = cpuSessRes.value();
    const auto& asset = assetRes.value();

    // Test points across domain
    constexpr uint32_t kN = 1024u;
    std::vector<cynsdf::Vec3> pts(kN);
    std::vector<cynsdf::Vec4> pts4(kN);
    std::vector<float> ptsNorm(kN * 3u);
    cynnl::Rng rng(4242ull);
    const auto& dom = asset.meta.domain;
    for (uint32_t i = 0; i < kN; ++i) {
        const cynsdf::Vec3 p = dom.bounds.min +
            cynsdf::Vec3{rng.nextUniform01(), rng.nextUniform01(), rng.nextUniform01()} * dom.bounds.extent();
        pts[i] = p;
        pts4[i] = {p, 0.0f};
        const cynsdf::Vec3 pn = dom.worldToNorm(p);
        ptsNorm[3u * i + 0u] = pn.x;
        ptsNorm[3u * i + 1u] = pn.y;
        ptsNorm[3u * i + 2u] = pn.z;
    }

    std::vector<float> cpuDistFp32(kN), cpuDistFp16(kN), cpuDistDp4a(kN);
    std::vector<cynsdf::Vec3> cpuNormFp32(kN);
    REQUIRE(cpuSess.queryDistancesBatch(pts, cpuDistFp32, cpuNormFp32, false, cynnl::CpuPrecisionMode::Fp32).ok());
    REQUIRE(cpuSess.queryDistancesBatch(pts, cpuDistFp16, {}, false, cynnl::CpuPrecisionMode::Fp16Emulated).ok());
    REQUIRE(cpuSess.queryDistancesBatch(pts, cpuDistDp4a, {}, false, cynnl::CpuPrecisionMode::Int8Dp4aEmulated).ok());

    auto inBufRes = cynnl::vk::GpuBuffer::create(
        ctx, kN * sizeof(cynsdf::Vec4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    auto outBufRes = cynnl::vk::GpuBuffer::create(
        ctx, kN * sizeof(cynsdf::Vec4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    REQUIRE(inBufRes.ok());
    REQUIRE(outBufRes.ok());
    REQUIRE(inBufRes.value().uploadHost(pts4.data(), kN * sizeof(cynsdf::Vec4)).ok());

    // Load SPIR-V from disk via SpirvLibrary to verify external shader source (CYNSDF_EMBED_SPIRV=OFF path)
    cynsdf::vk::SpirvLibrary spvLib;
    auto loadedCount = spvLib.loadDirectory(CYNSDF_SPIRV_DIR, true);
    REQUIRE(loadedCount.ok());
    CHECK(loadedCount.value() == cynsdf::vk::spirvPrograms().size());

    auto runInlineParity = [&](cynnl::ExecutionBackend backend, const std::vector<float>& cpuRef,
                               float distTol, float normalDotMin, bool useExternalSpv, bool useStagingUpload) {
        cynsdf::vk::VkSdfSessionCreateInfo ci{};
        ci.inferBackend = backend;
        ci.shaderSource = useExternalSpv ? &spvLib : nullptr;

        cynsdf::vk::VkSdfSession vkSess;
        if (useStagingUpload) {
            auto sRes = cynsdf::vk::VkSdfSession::createUnuploaded(ctx, asset, ci);
            REQUIRE(sRes.ok());
            vkSess = std::move(sRes.value());
            const uint64_t stgBytes = vkSess.uploadStagingBytes();
            auto stgBufRes = cynnl::vk::GpuBuffer::create(
                ctx, stgBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            REQUIRE(stgBufRes.ok());
            void* mapped = nullptr;
            REQUIRE(ctx.table().vkMapMemory(ctx.device(), stgBufRes.value().memory(), 0, stgBytes, 0, &mapped) == VK_SUCCESS);
            cynnl::vk::StagingRange range{stgBufRes.value().slice(0, stgBytes), mapped};
            cynsdf::Status recSt = cynsdf::Status::success();
            REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
                recSt = vkSess.recordUpload(cmd, asset, range);
            }).ok());
            ctx.table().vkUnmapMemory(ctx.device(), stgBufRes.value().memory());
            REQUIRE(recSt.ok());
        } else {
            auto sRes = cynsdf::vk::VkSdfSession::create(ctx, host.queue(), host.commandPool(), asset, ci);
            REQUIRE(sRes.ok());
            vkSess = std::move(sRes.value());
        }

        cynsdf::Status recSt = cynsdf::Status::success();
        REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
            recSt = vkSess.recordQueryDistance(cmd, inBufRes.value().slice(), outBufRes.value().slice(), kN, true, false);
            ctx.barrierToHost(cmd);
        }).ok());
        REQUIRE(recSt.ok());

        std::vector<cynsdf::Vec4> gpuOut(kN);
        REQUIRE(outBufRes.value().downloadHost(gpuOut.data(), kN * sizeof(cynsdf::Vec4)).ok());

        float maxDistDiff = 0.0f;
        float meanNormalDot = 0.0f;
        for (uint32_t i = 0; i < kN; ++i) {
            maxDistDiff = std::max(maxDistDiff, std::fabs(gpuOut[i].w - cpuRef[i]));
            const cynsdf::Vec3 gn{gpuOut[i].x, gpuOut[i].y, gpuOut[i].z};
            meanNormalDot += cynsdf::dot(cynsdf::normalize(gn), cpuNormFp32[i]);
        }
        meanNormalDot /= static_cast<float>(kN);
        std::printf("  [Parity %s] maxDistDiff=%.6f meanNormalDot=%.5f (coopVec=%d dp4a=%d)\n",
                    cynnl::executionBackendName(vkSess.activeInferBackend()),
                    maxDistDiff, meanNormalDot,
                    vkSess.usingCoopVecInline() ? 1 : 0,
                    vkSess.usingDp4aInline() ? 1 : 0);
        CHECK(maxDistDiff < distTol);
        CHECK(meanNormalDot > normalDotMin);
    };

    // 1. FP16 inline parity (also tests SpirvLibrary + StagingRange non-blocking upload)
    runInlineParity(cynnl::ExecutionBackend::GpuFp16, cpuDistFp16, 3e-3f, 0.995f, true, true);

    // 2. DP4a inline parity (when supported)
    if (caps.supportsDp4a) {
        runInlineParity(cynnl::ExecutionBackend::GpuDp4a, cpuDistDp4a, 1.5e-2f, 0.95f, false, false);
    }

    // 3. CoopVec inline parity (when supported, e.g. RTX 3090)
    if (caps.supportsCoopVec) {
        runInlineParity(cynnl::ExecutionBackend::GpuCoopVec, cpuDistFp32, 8e-3f, 0.99f, false, false);
    }

    // 4. CoopMat batch parity (via VkNetwork::recordInfer when supported)
    if (caps.supportsCoopMat) {
        cynsdf::vk::VkSdfSessionCreateInfo ci{};
        ci.inferBackend = cynnl::ExecutionBackend::GpuCoopMat;
        auto sRes = cynsdf::vk::VkSdfSession::create(ctx, host.queue(), host.commandPool(), asset, ci);
        REQUIRE(sRes.ok());
        auto inNormBuf = cynnl::vk::GpuBuffer::create(
            ctx, kN * 3u * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        auto outNormBuf = cynnl::vk::GpuBuffer::create(
            ctx, kN * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        REQUIRE(inNormBuf.ok());
        REQUIRE(outNormBuf.ok());
        REQUIRE(inNormBuf.value().uploadHost(ptsNorm.data(), kN * 3u * sizeof(float)).ok());

        cynsdf::Status recSt = cynsdf::Status::success();
        REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
            recSt = sRes.value().recordQueryNormalizedBatch(cmd, inNormBuf.value().slice(), outNormBuf.value().slice(), kN);
            ctx.barrierToHost(cmd);
        }).ok());
        REQUIRE(recSt.ok());

        std::vector<float> gpuNormOut(kN);
        REQUIRE(outNormBuf.value().downloadHost(gpuNormOut.data(), kN * sizeof(float)).ok());
        float maxDiff = 0.0f;
        for (uint32_t i = 0; i < kN; ++i) {
            maxDiff = std::max(maxDiff, std::fabs(gpuNormOut[i] * dom.scale - cpuDistFp32[i]));
        }
        std::printf("  [Parity %s batch] maxDistDiff=%.6f\n",
                    cynnl::executionBackendName(sRes.value().activeInferBackend()), maxDiff);
        CHECK(maxDiff < 5e-3f);
    }
}
