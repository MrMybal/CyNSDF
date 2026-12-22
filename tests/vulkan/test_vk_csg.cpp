// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/core/cpu_session.hpp"

#include "../common/baked_sphere.hpp"
#include "../common/csg_scene.hpp"
#include "gpu_test_utils.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <string>
#include <vector>

TEST_CASE("O2: the GPU CSG of a scattered scene matches the CPU evaluation of every instance") {
    auto hostRes = cynnl::vk::HeadlessHost::create({});
    REQUIRE(hostRes.ok());
    auto& host = *hostRes.value();
    const auto& ctx = host.ctx();
    auto assetRes = cynsdf_test::bakeSphere();
    REQUIRE(assetRes.ok());

    const auto instances = cynsdf_test::scatteredInstances(64u, 8.0f);
    std::vector<cynsdf::vk::GpuCsgInstance> gpuInstances;
    for (const auto& inst : instances) gpuInstances.push_back(cynsdf::vk::toGpuCsgInstance(inst));
    const auto points = cynsdf_test::scatteredPoints(200000u, 10.0f, instances);
    std::vector<cynsdf::Vec4> points4;
    for (const auto& p : points) points4.push_back({p, 0.0f});
    const auto count = static_cast<uint32_t>(points.size());

    std::vector<std::vector<cynsdf::Vec4>> results;
    for (const auto backend : {cynnl::ExecutionBackend::GpuFp16, cynnl::ExecutionBackend::Auto}) {
        cynsdf::vk::VkSdfSessionCreateInfo info{};
        info.inferBackend = backend;
        auto session = cynsdf::vk::VkSdfSession::create(ctx, host.queue(), host.commandPool(), assetRes.value(), info);
        REQUIRE(session.ok());
        if (!session.value().deviceAddressEnabled()) {
            return;
        }
        const cynsdf::vk::GpuSdfAssetDesc assets[1] = {session.value().assetDesc()};
        const auto assetBuf = cynsdf_test::hostBuffer<cynsdf::vk::GpuSdfAssetDesc>(ctx, assets);
        const auto instBuf = cynsdf_test::hostBuffer<cynsdf::vk::GpuCsgInstance>(ctx, gpuInstances);
        const auto posBuf = cynsdf_test::hostBuffer<cynsdf::Vec4>(ctx, points4);
        const auto outBuf = cynsdf_test::hostBuffer<cynsdf::Vec4>(ctx, points4);

        double best = 1e9;
        for (int run = 0; run < 4; ++run) { // the first one creates the pipeline
            cynsdf::Status status = cynsdf::Status::success();
            const auto t0 = std::chrono::steady_clock::now();
            REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
                status = session.value().recordEvalCsg(cmd, assetBuf.slice(), instBuf.slice(),
                                                       static_cast<uint32_t>(instances.size()), posBuf.slice(),
                                                       outBuf.slice(), count, true, 0.005f);
                ctx.barrierToHost(cmd);
            }).ok());
            REQUIRE(status.ok());
            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        const std::string backendName = cynnl::executionBackendName(session.value().activeInferBackend());
        MESSAGE(backendName << ": " << count << " points with normals, "
                << instances.size() << " instances, " << best << " ms");
        results.push_back(cynsdf_test::readBack<cynsdf::Vec4>(outBuf, count));
    }

    auto cpuSession = cynsdf::CpuSdfSession::create(std::move(assetRes.value()));
    REQUIRE(cpuSession.ok());
    const cynnl::CpuPrecisionMode modes[2] = {cynnl::CpuPrecisionMode::Fp16Emulated, cynnl::CpuPrecisionMode::Fp32};
    for (size_t r = 0; r < results.size(); ++r) {
        float worst = 0.0f;
        for (size_t i = 0; i < 2000u; ++i) {
            const float cpu = cynsdf_test::csgOfAllInstances(cpuSession.value(), instances, points[i], modes[r]);
            worst = std::max(worst, std::fabs(results[r][i].w - cpu));
        }
        CAPTURE(r);
        CHECK(worst < 0.01f);
    }
}

TEST_CASE("B7: the GPU CSG skips the instances of an asset that does not exist, like the CPU") {
    auto hostRes = cynnl::vk::HeadlessHost::create({});
    REQUIRE(hostRes.ok());
    auto& host = *hostRes.value();
    const auto& ctx = host.ctx();
    auto assetRes = cynsdf_test::bakeSphere();
    REQUIRE(assetRes.ok());

    // Asset 0 exists. Assets 1 to 3 were removed: their instances stayed, one of them in first place.
    std::vector<cynsdf::SdfCsgInstance> instances;
    std::vector<cynsdf::vk::GpuCsgInstance> gpuInstances;
    const uint32_t assetIndices[] = {2u, 0u, 1u, 0u, 3u};
    const cynsdf::CsgOp ops[] = {cynsdf::CsgOp::Union, cynsdf::CsgOp::Subtract, cynsdf::CsgOp::Union,
                                 cynsdf::CsgOp::SmoothUnion, cynsdf::CsgOp::Subtract};
    for (size_t i = 0; i < std::size(ops); ++i) {
        cynsdf::SdfCsgInstance inst{};
        inst.transform = cynsdf::RigidTransform::fromTranslationRotationScale(
            {0.4f * static_cast<float>(i) - 0.8f, 0.0f, 0.0f}, {}, 1.0f);
        inst.assetIndex = assetIndices[i];
        inst.op = ops[i];
        instances.push_back(inst);
        gpuInstances.push_back(cynsdf::vk::toGpuCsgInstance(inst));
    }
    cynnl::Rng rng(5ull);
    std::vector<cynsdf::Vec3> points;
    std::vector<cynsdf::Vec4> points4;
    for (int i = 0; i < 500; ++i) {
        points.push_back({rng.nextUniform(-1.5f, 1.5f), rng.nextUniform(-1.0f, 1.0f), rng.nextUniform(-1.0f, 1.0f)});
        points4.push_back({points.back(), 0.0f});
    }
    const auto count = static_cast<uint32_t>(points.size());

    auto cpuSession = cynsdf::CpuSdfSession::create(std::move(assetRes.value()));
    REQUIRE(cpuSession.ok());
    const cynsdf::CpuSdfSession* cpuSessions[1] = {&cpuSession.value()};

    const auto instBuf = cynsdf_test::hostBuffer<cynsdf::vk::GpuCsgInstance>(ctx, gpuInstances);
    const auto posBuf = cynsdf_test::hostBuffer<cynsdf::Vec4>(ctx, points4);
    const auto outBuf = cynsdf_test::hostBuffer<cynsdf::Vec4>(ctx, points4);
    auto worstError = [&](cynsdf::vk::VkSdfSession& session, cynnl::vk::BufferSlice assets, uint32_t assetCount) {
        cynsdf::Status status = cynsdf::Status::success();
        REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
            status = session.recordEvalCsg(cmd, assets, instBuf.slice(), static_cast<uint32_t>(instances.size()),
                                           posBuf.slice(), outBuf.slice(), count, true, 0.005f, assetCount);
            ctx.barrierToHost(cmd);
        }).ok());
        REQUIRE(status.ok());
        const auto results = cynsdf_test::readBack<cynsdf::Vec4>(outBuf, count);
        float worst = 0.0f;
        for (size_t i = 0; i < points.size(); ++i) {
            const float cpu = cynsdf::CpuSdfSession::evalCsgDistance(cpuSessions, instances, points[i], false,
                                                                     cynnl::CpuPrecisionMode::Fp16Emulated);
            worst = std::max(worst, std::fabs(results[i].w - cpu));
            worst = std::max(worst, std::fabs(cynsdf::length(cynsdf::Vec3{results[i].x, results[i].y, results[i].z}) - 1.0f));
        }
        return worst;
    };

    cynsdf::vk::SpirvLibrary publicKernels;
    cynsdf_test::useTestKernel(publicKernels, "sdf_csg_eval_fp16", "public_csg");
    for (const bool publicFunctions : {false, true}) {
        CAPTURE(publicFunctions);
        cynsdf::vk::VkSdfSessionCreateInfo info{};
        info.inferBackend = cynnl::ExecutionBackend::GpuFp16;
        info.shaderSource = publicFunctions ? &publicKernels : nullptr;
        auto session = cynsdf::vk::VkSdfSession::create(ctx, host.queue(), host.commandPool(),
                                                        cpuSession.value().asset(), info);
        REQUIRE(session.ok());
        if (!session.value().deviceAddressEnabled()) {
            return;
        }

        // Descriptors of the removed assets still in the buffer. REQUIRE: without the check of the index,
        // the next cases would read invalid addresses and could lose the device.
        const auto desc = session.value().assetDesc();
        const std::vector<cynsdf::vk::GpuSdfAssetDesc> stale(4u, desc);
        const auto staleBuf = cynsdf_test::hostBuffer<cynsdf::vk::GpuSdfAssetDesc>(ctx, stale);
        REQUIRE(worstError(session.value(), staleBuf.slice(), 1u) < 0.01f);
        // The size of the slice is a limit too
        auto first = staleBuf.slice();
        first.size = sizeof(cynsdf::vk::GpuSdfAssetDesc);
        CHECK(worstError(session.value(), first, UINT32_MAX) < 0.01f);
        // Descriptors erased
        std::vector<cynsdf::vk::GpuSdfAssetDesc> erased(4u);
        std::memset(erased.data(), 0, erased.size() * sizeof(erased[0]));
        erased[0] = desc;
        const auto erasedBuf = cynsdf_test::hostBuffer<cynsdf::vk::GpuSdfAssetDesc>(ctx, erased);
        CHECK(worstError(session.value(), erasedBuf.slice(), UINT32_MAX) < 0.01f);
    }
}
