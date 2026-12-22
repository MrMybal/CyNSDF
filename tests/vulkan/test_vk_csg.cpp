// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/core/cpu_session.hpp"

#include "../common/baked_sphere.hpp"
#include "../common/csg_scene.hpp"
#include "gpu_test_utils.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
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
