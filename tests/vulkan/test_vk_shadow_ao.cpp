// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/core/cpu_session.hpp"

#include "../common/baked_sphere.hpp"
#include "gpu_test_utils.hpp"

#include <string>
#include <vector>

namespace {

struct ShadowVariant {
    const char* name;
    cynnl::ExecutionBackend backend;
    bool publicFunctions;
};

// The built-in kernel, and the public functions of cynsdf.slang.
constexpr ShadowVariant kVariants[] = {
    {"built-in kernel", cynnl::ExecutionBackend::Auto, false},
    {"built-in kernel, FP16", cynnl::ExecutionBackend::GpuFp16, false},
    {"public functions", cynnl::ExecutionBackend::GpuFp16, true},
};

std::vector<cynsdf::ShadowAoSample> shadowAoOnGpu(
    cynnl::vk::HeadlessHost& host, cynsdf::vk::VkSdfSession& session, const std::vector<cynsdf::Vec3>& positions,
    const std::vector<cynsdf::Vec3>& normals, const cynsdf::ShadowAoParams& params)
{
    const auto count = static_cast<uint32_t>(positions.size());
    std::vector<cynsdf::Vec4> pos4, nrm4;
    for (uint32_t i = 0; i < count; ++i) {
        pos4.push_back({positions[i], 1.0f});
        nrm4.push_back({normals[i], 1.0f});
    }
    const std::vector<cynsdf::ShadowAoSample> empty(count);
    const auto posBuf = cynsdf_test::hostBuffer<cynsdf::Vec4>(host.ctx(), pos4);
    const auto nrmBuf = cynsdf_test::hostBuffer<cynsdf::Vec4>(host.ctx(), nrm4);
    const auto outBuf = cynsdf_test::hostBuffer<cynsdf::ShadowAoSample>(host.ctx(), empty);

    cynsdf::Status status = cynsdf::Status::success();
    REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
        status = session.recordSoftShadowAo(cmd, posBuf.slice(), nrmBuf.slice(), outBuf.slice(), count, params);
        host.ctx().barrierToHost(cmd);
    }).ok());
    REQUIRE(status.ok());
    return cynsdf_test::readBack<cynsdf::ShadowAoSample>(outBuf, count);
}

} // namespace

TEST_CASE("B3: the coarse grid does not darken soft shadows on the GPU") {
    auto hostRes = cynnl::vk::HeadlessHost::create({});
    REQUIRE(hostRes.ok());
    auto& host = *hostRes.value();
    auto assetRes = cynsdf_test::bakeSphere();
    REQUIRE(assetRes.ok());

    cynsdf::vk::SpirvLibrary publicKernels;
    cynsdf_test::useTestKernel(publicKernels, "sdf_shadow_ao_fp16", "public_shadow_ao");

    // Vertical rays passing beside the sphere, further and further away from it.
    std::vector<cynsdf::Vec3> positions, normals;
    for (int i = 0; i <= 40; ++i) {
        positions.push_back({0.60f + 0.01f * static_cast<float>(i), -1.2f, 0.0f});
        normals.push_back({0.0f, 1.0f, 0.0f});
    }
    cynsdf::ShadowAoParams params{};
    params.lightDir = {0.0f, 1.0f, 0.0f};
    params.shadowSteps = 64u;

    for (const auto& variant : kVariants) {
        const std::string name = variant.name;
        CAPTURE(name);
        cynsdf::vk::VkSdfSessionCreateInfo info{};
        info.inferBackend = variant.backend;
        info.shaderSource = variant.publicFunctions ? &publicKernels : nullptr;
        auto session = cynsdf::vk::VkSdfSession::create(host.ctx(), host.queue(), host.commandPool(),
                                                        assetRes.value(), info);
        REQUIRE(session.ok());

        params.useCoarseEarlyOut = 0u;
        const auto network = shadowAoOnGpu(host, session.value(), positions, normals, params);
        params.useCoarseEarlyOut = 1u;
        const auto withGrid = shadowAoOnGpu(host, session.value(), positions, normals, params);
        for (size_t i = 0; i < positions.size(); ++i) {
            CAPTURE(positions[i].x);
            CHECK(withGrid[i].softShadow == doctest::Approx(network[i].softShadow).epsilon(0.05));
        }
    }
}
