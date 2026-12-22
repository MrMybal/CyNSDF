// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/core/cpu_session.hpp"

#include "../common/baked_sphere.hpp"
#include "../common/raycast_rays.hpp"
#include "gpu_test_utils.hpp"

#include <cmath>
#include <string>
#include <vector>

TEST_CASE("A1: GPU raycasts match the CPU ones") {
    auto hostRes = cynnl::vk::HeadlessHost::create({});
    REQUIRE(hostRes.ok());
    auto& host = *hostRes.value();
    const auto& ctx = host.ctx();
    auto assetRes = cynsdf_test::bakeSphere();
    REQUIRE(assetRes.ok());

    auto rays = cynsdf_test::raysAround({}, cynsdf_test::kSphereRadius, 20000u);
    rays[0] = {{0.0f, 0.3f, 0.0f}, {1.0f, 0.0f, 0.0f}};          // from inside
    rays[1] = {{-4.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, 3.49f};  // too short
    rays[2] = {{-4.0f, 0.0f, 0.0f}, {}};                         // no direction
    rays[3] = {{0.0f, 4.0f, 0.0f}, {0.0f, -1.0f, 0.0f}};         // along an axis
    const auto count = static_cast<uint32_t>(rays.size());
    std::vector<cynsdf::vk::GpuRay> gpuRays;
    for (const auto& r : rays) gpuRays.push_back(cynsdf::vk::toGpuRay(r));

    cynsdf::vk::SpirvLibrary bdaKernels;
    cynsdf_test::useTestKernel(bdaKernels, "sdf_csg_eval_fp16", "public_raycast_bda");

    struct Variant {
        const char* name;
        cynnl::ExecutionBackend backend;
        bool useCoarse;
        bool addresses; // cynsdfRaycast over buffer addresses instead of the built-in kernel
        std::vector<cynsdf::vk::GpuRayHit> hits;
    };
    Variant variants[] = {
        {"default backend", cynnl::ExecutionBackend::Auto, true, false, {}},
        {"fp16", cynnl::ExecutionBackend::GpuFp16, true, false, {}},
        {"fp16, no coarse grid", cynnl::ExecutionBackend::GpuFp16, false, false, {}},
        {"fp16, buffer addresses", cynnl::ExecutionBackend::GpuFp16, true, true, {}},
    };
    for (auto& v : variants) {
        cynsdf::vk::VkSdfSessionCreateInfo info{};
        info.inferBackend = v.backend;
        info.shaderSource = v.addresses ? &bdaKernels : nullptr;
        auto session = cynsdf::vk::VkSdfSession::create(ctx, host.queue(), host.commandPool(), assetRes.value(), info);
        REQUIRE(session.ok());
        if (v.addresses && !session.value().deviceAddressEnabled()) {
            continue;
        }
        const auto rayBuf = cynsdf_test::hostBuffer<cynsdf::vk::GpuRay>(ctx, gpuRays);
        const auto hitBuf = cynsdf_test::hostBuffer<cynsdf::vk::GpuRayHit>(ctx, std::vector<cynsdf::vk::GpuRayHit>(count));
        const cynsdf::vk::GpuSdfAssetDesc assets[1] = {session.value().assetDesc()};
        const auto assetBuf = cynsdf_test::hostBuffer<cynsdf::vk::GpuSdfAssetDesc>(ctx, assets);
        cynsdf::RaycastParams params{};
        params.useCoarseEarlyOut = v.useCoarse ? 1u : 0u;
        cynsdf::Status status = cynsdf::Status::success();
        REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
            status = v.addresses
                ? session.value().recordEvalCsg(cmd, assetBuf.slice(), rayBuf.slice(), count, assetBuf.slice(), hitBuf.slice(), count)
                : session.value().recordRaycast(cmd, rayBuf.slice(), hitBuf.slice(), count, params);
            ctx.barrierToHost(cmd);
        }).ok());
        REQUIRE(status.ok());
        v.hits = cynsdf_test::readBack<cynsdf::vk::GpuRayHit>(hitBuf, count);
    }

    auto cpu = cynsdf::CpuSdfSession::create(std::move(assetRes.value()));
    REQUIRE(cpu.ok());
    std::vector<cynsdf::SdfRayHit> expected(count);
    REQUIRE(cpu.value().raycastBatch(rays, expected, {}, cynnl::CpuPrecisionMode::Fp16Emulated).ok());
    CHECK(expected[0].distance == 0.0f);
    CHECK(expected[1].hit == 0u);
    CHECK(expected[3].hit == 1u);

    for (const auto& v : variants) {
        if (v.hits.empty()) continue;
        const std::string name = v.name;
        CAPTURE(name);
        uint32_t hitCount = 0u, otherOutcome = 0u, farApart = 0u, otherNormal = 0u;
        for (uint32_t i = 0; i < count; ++i) {
            const auto& g = v.hits[i];
            const auto& c = expected[i];
            float depth = 0.0f;
            (void)cynsdf_test::raySphere(rays[i], cynsdf_test::kSphereRadius, depth);
            const bool grazing = std::fabs(depth) < 0.02f || std::fabs(cynsdf::length(rays[i].origin) - 0.5f) < 0.005f;
            otherOutcome += (g.hit != c.hit && !grazing) ? 1u : 0u;
            if (g.hit == 0u) {
                otherOutcome += g.distance != rays[i].maxDistance ? 1u : 0u;
            }
            if (g.hit == 0u || c.hit == 0u) continue;
            ++hitCount;
            farApart += (!grazing && std::fabs(g.distance - c.distance) > 0.01f) ? 1u : 0u;
            otherNormal += (!grazing && g.normalX * c.normal.x + g.normalY * c.normal.y + g.normalZ * c.normal.z < 0.98f) ? 1u : 0u;
        }
        CHECK(hitCount > 8000u);
        CHECK(otherOutcome == 0u);
        CHECK(farApart == 0u);
        CHECK(otherNormal == 0u);
    }
}
