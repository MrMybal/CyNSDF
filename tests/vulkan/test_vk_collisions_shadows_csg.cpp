// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/core/analytic_sdf.hpp"
#include "cynsdf/core/cpu_session.hpp"
#include "cynsdf/vk/vk_baker.hpp"
#include "cynsdf/vk/vk_session.hpp"

#include "gpu_test_utils.hpp"

#include <cynnl/vk/buffer.hpp>
#include <cynnl/vk/headless_host.hpp>
#include <doctest/doctest.h>

#include <cmath>
#include <cstdio>
#include <vector>

TEST_CASE("GPU 100k particle collisions (direct & indirect) yield zero residual penetration") {
    cynnl::vk::HeadlessHostOptions hopts{};
    auto hostRes = cynnl::vk::HeadlessHost::create(hopts);
    REQUIRE(hostRes.ok());
    auto& host = *hostRes.value();
    const auto& ctx = host.ctx();

    cynsdf::BakeOptions bopts{};
    bopts.preset = cynsdf::SdfPreset::Balanced;
    bopts.totalSteps = 800u;
    bopts.sdfBatchSize = 4096u;
    bopts.eikonalBatchSize = 1024u;
    bopts.samplePoolSize = 65536u;
    bopts.evalSampleCount = 2048u;

    auto assetRes = cynsdf::vk::bakeSdfGpu(
        ctx, host.queue(), host.commandPool(),
        [](cynsdf::Vec3 p) { return cynsdf::evalAnalyticSdf(cynsdf::AnalyticSceneType::PiercedBoxArch, p); },
        cynsdf::analyticSceneBounds(cynsdf::AnalyticSceneType::PiercedBoxArch),
        bopts);
    REQUIRE(assetRes.ok());

    auto sessRes = cynsdf::vk::VkSdfSession::create(ctx, host.queue(), host.commandPool(), assetRes.value());
    REQUIRE(sessRes.ok());
    auto& sess = sessRes.value();

    constexpr uint32_t kCount = 100000u;
    std::vector<cynsdf::vk::GpuParticle> particles(kCount);
    // Several draws. One could pass by luck: a particle deep in the solid went from side to side.
    for (uint64_t draw = 0u; draw < 4u; ++draw) {
    CAPTURE(draw);
    cynnl::Rng rng(7777ull + draw);
    const auto& dom = assetRes.value().meta.domain;
    // Scatter 100k particles in an expanded 2.5x volume so both near-surface collisions and coarse early-outs occur
    const cynsdf::Vec3 center = dom.bounds.center();
    const cynsdf::Vec3 halfExt = dom.bounds.extent() * 1.25f;

    for (uint32_t i = 0; i < kCount; ++i) {
        cynsdf::ParticleState p{};
        p.position = center + cynsdf::Vec3{
            rng.nextUniform(-halfExt.x, halfExt.x),
            rng.nextUniform(-halfExt.y, halfExt.y),
            rng.nextUniform(-halfExt.z, halfExt.z)
        };
        p.radius = 0.03f;
        p.velocity = {rng.nextUniform(-1.0f, 1.0f), -2.0f, rng.nextUniform(-1.0f, 1.0f)};
        p.restitution = 0.4f;
        p.friction = 0.15f;
        particles[i] = cynsdf::vk::toGpuParticle(p);
    }

    auto pBufRes = cynnl::vk::GpuBuffer::create(
        ctx, kCount * sizeof(cynsdf::vk::GpuParticle), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    auto rBufRes = cynnl::vk::GpuBuffer::create(
        ctx, kCount * sizeof(cynsdf::vk::GpuCollisionResult), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    auto cntBufRes = cynnl::vk::GpuBuffer::create(
        ctx, sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    REQUIRE(pBufRes.ok());
    REQUIRE(rBufRes.ok());
    REQUIRE(cntBufRes.ok());

    REQUIRE(pBufRes.value().uploadHost(particles.data(), kCount * sizeof(cynsdf::vk::GpuParticle)).ok());
    REQUIRE(cntBufRes.value().uploadHost(&kCount, sizeof(uint32_t)).ok());

    // Run 6 relaxation sub-steps (first via indirect dispatch) to resolve deep medial-axis interior particles
    for (int iter = 0; iter < 6; ++iter) {
        cynsdf::Status recSt = cynsdf::Status::success();
        REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
            cynsdf::vk::CollisionDispatchOptions dopts{};
            dopts.resolveElastic = true;
            dopts.useCoarseEarlyOut = true;
            if (iter == 0) {
                recSt = sess.recordResolveParticleCollisionsIndirect(
                    cmd, pBufRes.value().slice(), rBufRes.value().slice(), cntBufRes.value().slice(), kCount, dopts);
            } else {
                recSt = sess.recordResolveParticleCollisions(
                    cmd, pBufRes.value().slice(), rBufRes.value().slice(), kCount, dopts);
            }
            ctx.barrierToHost(cmd);
        }).ok());
        REQUIRE(recSt.ok());
    }

    // Verification pass (read-only, no early-out) to verify ZERO residual penetration
    cynsdf::Status recSt = cynsdf::Status::success();
    REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
        cynsdf::vk::CollisionDispatchOptions dopts{};
        dopts.resolveElastic = false;
        dopts.useCoarseEarlyOut = false;
        recSt = sess.recordResolveParticleCollisions(
            cmd, pBufRes.value().slice(), rBufRes.value().slice(), kCount, dopts);
        ctx.barrierToHost(cmd);
    }).ok());
    REQUIRE(recSt.ok());

    std::vector<cynsdf::vk::GpuCollisionResult> postRes(kCount);
    REQUIRE(rBufRes.value().downloadHost(postRes.data(), kCount * sizeof(cynsdf::vk::GpuCollisionResult)).ok());

    uint32_t residualDeep = 0u;
    float worstPenetration = 0.0f;
    for (uint32_t i = 0; i < kCount; ++i) {
        const float pen = 0.03f - postRes[i].signedDistance;
        if (pen > worstPenetration) worstPenetration = pen;
        if (pen > 0.005f) residualDeep += 1u;
    }
    std::printf("  [100k Particle Collisions] residualPen(>0.005)=%u / %u (worstPen=%.5f)\n",
                residualDeep, kCount, worstPenetration);
    CHECK(residualDeep == 0u);
    }
}

// The case that failed at random. Particles all over the solid's box, so that thousands start
// deep inside: one pass brings every centre out, on the GPU and on the processor.
TEST_CASE("A particle deep inside a solid leaves it in one pass, on the GPU and the CPU") {
    cynnl::vk::HeadlessHostOptions hopts{};
    auto hostRes = cynnl::vk::HeadlessHost::create(hopts);
    REQUIRE(hostRes.ok());
    auto& host = *hostRes.value();
    const auto& ctx = host.ctx();

    cynsdf::BakeOptions bopts{};
    bopts.preset = cynsdf::SdfPreset::Balanced;
    bopts.totalSteps = 800u;
    bopts.sdfBatchSize = 4096u;
    bopts.eikonalBatchSize = 1024u;
    bopts.samplePoolSize = 65536u;
    bopts.evalSampleCount = 256u;
    auto assetRes = cynsdf::vk::bakeSdfGpu(
        ctx, host.queue(), host.commandPool(),
        [](cynsdf::Vec3 p) { return cynsdf::evalAnalyticSdf(cynsdf::AnalyticSceneType::PiercedBoxArch, p); },
        cynsdf::analyticSceneBounds(cynsdf::AnalyticSceneType::PiercedBoxArch), bopts);
    REQUIRE(assetRes.ok());
    auto gpuRes = cynsdf::vk::VkSdfSession::create(ctx, host.queue(), host.commandPool(), assetRes.value());
    REQUIRE(gpuRes.ok());
    const cynsdf::Aabb box = assetRes.value().meta.domain.bounds;
    auto cpuRes = cynsdf::CpuSdfSession::create(std::move(assetRes.value()));
    REQUIRE(cpuRes.ok());

    constexpr uint32_t kCount = 50000u;
    std::vector<cynsdf::ParticleState> start(kCount);
    std::vector<cynsdf::vk::GpuParticle> gpuStart(kCount);
    cynnl::Rng rng(41ull);
    for (uint32_t i = 0; i < kCount; ++i) {
        start[i].position.x = rng.nextUniform(box.min.x, box.max.x);
        start[i].position.y = rng.nextUniform(box.min.y, box.max.y);
        start[i].position.z = rng.nextUniform(box.min.z, box.max.z);
        start[i].radius = 0.03f;
        start[i].velocity = {0.0f, -1.0f, 0.0f};
        gpuStart[i] = cynsdf::vk::toGpuParticle(start[i]);
    }

    // The processor: one pass, then where the centres are.
    std::vector<cynsdf::ParticleState> moved = start;
    std::vector<cynsdf::CollisionResult> first(kCount), after(kCount);
    REQUIRE(cpuRes.value().resolveParticleCollisions(moved, first).ok());
    std::vector<cynsdf::ParticleState> still = moved;
    REQUIRE(cpuRes.value().resolveParticleCollisions(still, after, false, false).ok());

    // The same on the GPU.
    auto makeBuffer = [&](size_t bytes) {
        return cynnl::vk::GpuBuffer::create(ctx, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    };
    auto pBuf = makeBuffer(kCount * sizeof(cynsdf::vk::GpuParticle));
    auto rBuf = makeBuffer(kCount * sizeof(cynsdf::vk::GpuCollisionResult));
    REQUIRE(pBuf.ok());
    REQUIRE(rBuf.ok());
    REQUIRE(pBuf.value().uploadHost(gpuStart.data(), kCount * sizeof(cynsdf::vk::GpuParticle)).ok());
    const auto pass = [&](bool resolve) {
        cynsdf::Status status = cynsdf::Status::success();
        REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
            cynsdf::vk::CollisionDispatchOptions options{};
            options.resolveElastic = resolve;
            options.useCoarseEarlyOut = resolve;
            status = gpuRes.value().recordResolveParticleCollisions(cmd, pBuf.value().slice(), rBuf.value().slice(), kCount, options);
            ctx.barrierToHost(cmd);
        }).ok());
        REQUIRE(status.ok());
    };
    pass(true);
    std::vector<cynsdf::vk::GpuParticle> gpuMoved(kCount);
    REQUIRE(pBuf.value().downloadHost(gpuMoved.data(), kCount * sizeof(cynsdf::vk::GpuParticle)).ok());
    pass(false);
    std::vector<cynsdf::vk::GpuCollisionResult> gpuAfter(kCount);
    REQUIRE(rBuf.value().downloadHost(gpuAfter.data(), kCount * sizeof(cynsdf::vk::GpuCollisionResult)).ok());

    uint32_t deep = 0u, cpuInside = 0u, gpuInside = 0u, contacts = 0u, apart = 0u;
    for (uint32_t i = 0; i < kCount; ++i) {
        const float d = first[i].signedDistance;
        if (d < 0.0f) {
            ++deep;
            cpuInside += after[i].signedDistance < 0.0f ? 1u : 0u;
            gpuInside += gpuAfter[i].signedDistance < 0.0f ? 1u : 0u;
        } else if (first[i].penetrated != 0u) { // an ordinary contact: moved once, the same on both
            ++contacts;
            const cynsdf::Vec3 there{gpuMoved[i].posX, gpuMoved[i].posY, gpuMoved[i].posZ};
            apart += cynsdf::length(there - moved[i].position) > 0.005f ? 1u : 0u;
        }
    }
    std::printf("  [Deep particles] %u start inside; still inside after one pass: CPU %u, GPU %u; %u contacts, %u apart\n",
                       deep, cpuInside, gpuInside, contacts, apart);
    CHECK(deep > 5000u);
    CHECK(cpuInside == 0u);
    CHECK(gpuInside == 0u);
    CHECK(contacts > 500u);
    CHECK(apart * 100u <= contacts); // the normal may differ where two faces meet
}

TEST_CASE("GPU Soft Shadows + AO match exact analytic reference and GPU CSG matches CPU") {
    cynnl::vk::HeadlessHostOptions hopts{};
    auto hostRes = cynnl::vk::HeadlessHost::create(hopts);
    REQUIRE(hostRes.ok());
    auto& host = *hostRes.value();
    const auto& ctx = host.ctx();

    cynsdf::BakeOptions bopts{};
    bopts.preset = cynsdf::SdfPreset::Balanced;
    bopts.totalSteps = 1400u;
    bopts.sdfBatchSize = 4096u;
    bopts.eikonalBatchSize = 1024u;
    bopts.samplePoolSize = 262144u;
    bopts.evalSampleCount = 2048u;

    auto assetRes = cynsdf::vk::bakeSdfGpu(
        ctx, host.queue(), host.commandPool(),
        [](cynsdf::Vec3 p) { return cynsdf::evalAnalyticSdf(cynsdf::AnalyticSceneType::CaveOverhangScene, p); },
        cynsdf::analyticSceneBounds(cynsdf::AnalyticSceneType::CaveOverhangScene),
        bopts);
    REQUIRE(assetRes.ok());

    auto vkSessRes = cynsdf::vk::VkSdfSession::create(ctx, host.queue(), host.commandPool(), assetRes.value());
    REQUIRE(vkSessRes.ok());
    auto& vkSess = vkSessRes.value();

    // Build a 64x64 G-Buffer by sphere-tracing the EXACT analytic scene
    constexpr uint32_t kW = 64u, kH = 64u, kPx = kW * kH;
    std::vector<cynsdf::Vec4> gPos(kPx), gNorm(kPx);
    std::vector<cynsdf::Vec3> cpuPos(kPx), cpuNorm(kPx);
    std::vector<float> exactShadow(kPx, 1.0f), exactAo(kPx, 1.0f);
    std::vector<cynsdf::vk::GpuRay> cameraRays(kPx);

    cynsdf::ShadowAoParams sp{};
    sp.lightDir = cynsdf::normalize({0.6f, 0.75f, 0.4f});
    sp.shadowPenumbraK = 10.0f;
    sp.shadowMinT = 0.025f;
    sp.shadowMaxT = 3.0f;
    sp.shadowSteps = 16u;
    sp.aoStepSize = 0.06f;
    sp.aoSteps = 5u;
    sp.aoIntensity = 1.0f;
    sp.normalBias = 0.008f;
    sp.useCoarseEarlyOut = 1u;

    const cynsdf::Vec3 camPos{0.0f, 0.45f, 2.35f};
    const cynsdf::Vec3 camTarget{0.0f, -0.15f, 0.0f};
    const cynsdf::Vec3 fwd = cynsdf::normalize(camTarget - camPos);
    const cynsdf::Vec3 right = cynsdf::normalize(cynsdf::cross(fwd, {0.0f, 1.0f, 0.0f}));
    const cynsdf::Vec3 up = cynsdf::cross(right, fwd);

    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const float u = ((static_cast<float>(x) + 0.5f) / static_cast<float>(kW) * 2.0f - 1.0f) * 0.65f;
            const float v = (1.0f - (static_cast<float>(y) + 0.5f) / static_cast<float>(kH) * 2.0f) * 0.65f;
            const cynsdf::Vec3 rd = cynsdf::normalize(fwd + right * u + up * v);

            float t = 0.0f;
            bool hit = false;
            for (int s = 0; s < 96 && t < 6.0f; ++s) {
                const float d = cynsdf::evalAnalyticSdf(cynsdf::AnalyticSceneType::CaveOverhangScene, camPos + rd * t);
                if (d < 5e-4f) { hit = true; break; }
                t += d;
            }
            const uint32_t idx = y * kW + x;
            cameraRays[idx] = cynsdf::vk::toGpuRay({camPos, rd});
            if (hit) {
                const cynsdf::Vec3 p = camPos + rd * t;
                const cynsdf::Vec3 n = cynsdf::evalAnalyticNormal(cynsdf::AnalyticSceneType::CaveOverhangScene, p);
                gPos[idx] = {p, 1.0f};
                gNorm[idx] = {n, 1.0f};
                cpuPos[idx] = p;
                cpuNorm[idx] = n;

                // Exact analytic cone soft shadow
                float sh = 1.0f;
                float st = sp.shadowMinT;
                const cynsdf::Vec3 ro = p + n * sp.normalBias;
                for (uint32_t k = 0; k < sp.shadowSteps && st < sp.shadowMaxT; ++k) {
                    const float d = cynsdf::evalAnalyticSdf(cynsdf::AnalyticSceneType::CaveOverhangScene, ro + sp.lightDir * st);
                    if (d < 1e-4f) { sh = 0.0f; break; }
                    sh = std::min(sh, std::clamp(sp.shadowPenumbraK * d / st, 0.0f, 1.0f));
                    st += std::max(d, 0.005f);
                }
                exactShadow[idx] = sh;

                // Exact analytic SDF AO
                float occ = 0.0f, w = 1.0f;
                for (uint32_t k = 1; k <= sp.aoSteps; ++k) {
                    const float h = sp.aoStepSize * static_cast<float>(k);
                    const float d = cynsdf::evalAnalyticSdf(cynsdf::AnalyticSceneType::CaveOverhangScene, p + n * h);
                    occ += std::max(h - d, 0.0f) * w;
                    w *= 0.65f;
                }
                exactAo[idx] = std::clamp(1.0f - sp.aoIntensity * occ, 0.0f, 1.0f);
            } else {
                gPos[idx] = {0.0f, 0.0f, 0.0f, 0.0f};
                gNorm[idx] = {0.0f, 0.0f, 0.0f, 0.0f};
                cpuPos[idx] = {0.0f, 0.0f, 0.0f};
                cpuNorm[idx] = {0.0f, 0.0f, 0.0f};
            }
        }
    }

    auto posBuf = cynnl::vk::GpuBuffer::create(ctx, kPx * sizeof(cynsdf::Vec4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    auto nrmBuf = cynnl::vk::GpuBuffer::create(ctx, kPx * sizeof(cynsdf::Vec4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    auto outBuf = cynnl::vk::GpuBuffer::create(ctx, kPx * sizeof(float) * 2u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    REQUIRE(posBuf.ok()); REQUIRE(nrmBuf.ok()); REQUIRE(outBuf.ok());
    REQUIRE(posBuf.value().uploadHost(gPos.data(), kPx * sizeof(cynsdf::Vec4)).ok());
    REQUIRE(nrmBuf.value().uploadHost(gNorm.data(), kPx * sizeof(cynsdf::Vec4)).ok());

    cynsdf::Status recSt = cynsdf::Status::success();
    REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
        recSt = vkSess.recordSoftShadowAo(cmd, posBuf.value().slice(), nrmBuf.value().slice(),
                                          outBuf.value().slice(), kPx, sp);
        ctx.barrierToHost(cmd);
    }).ok());
    REQUIRE(recSt.ok());

    std::vector<float> gpuSA(kPx * 2u);
    REQUIRE(outBuf.value().downloadHost(gpuSA.data(), kPx * 2u * sizeof(float)).ok());

    double shadowMae = 0.0, aoMae = 0.0;
    uint32_t validPx = 0u;
    for (uint32_t i = 0; i < kPx; ++i) {
        if (gNorm[i].w == 0.0f) continue;
        shadowMae += std::fabs(gpuSA[2u * i + 0u] - exactShadow[i]);
        aoMae += std::fabs(gpuSA[2u * i + 1u] - exactAo[i]);
        validPx += 1u;
    }
    REQUIRE(validPx > 200u);
    shadowMae /= static_cast<double>(validPx);
    aoMae /= static_cast<double>(validPx);
    std::printf("  [Soft Shadows & AO vs Analytic Ref] validPx=%u shadowMAE=%.4f aoMAE=%.4f\n",
                validPx, shadowMae, aoMae);
    CHECK(shadowMae < 0.05);
    CHECK(aoMae < 0.03);

    // A1: raycasts from the camera
    const auto rayBuf = cynsdf_test::hostBuffer<cynsdf::vk::GpuRay>(ctx, cameraRays);
    const auto hitBuf = cynsdf_test::hostBuffer<cynsdf::vk::GpuRayHit>(ctx, std::vector<cynsdf::vk::GpuRayHit>(kPx));
    REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
        recSt = vkSess.recordRaycast(cmd, rayBuf.slice(), hitBuf.slice(), kPx);
        ctx.barrierToHost(cmd);
    }).ok());
    REQUIRE(recSt.ok());
    const auto rayHits = cynsdf_test::readBack<cynsdf::vk::GpuRayHit>(hitBuf, kPx);

    // Reference on the same network: tiny steps along each ray, up to the first point inside.
    auto marchBytes = cynsdf::serializeSdfAsset(assetRes.value());
    REQUIRE(marchBytes.ok());
    auto marchAsset = cynsdf::deserializeSdfAsset(marchBytes.value());
    REQUIRE(marchAsset.ok());
    auto marchSess = cynsdf::CpuSdfSession::create(std::move(marchAsset.value()));
    REQUIRE(marchSess.ok());
    constexpr float kMarchStep = 0.002f, kMarchEnd = 4.0f;
    std::vector<float> marched(kPx, -1.0f);
    cynnl::parallelFor(kPx, [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t i = begin; i < end; ++i) {
            const cynsdf::Vec3 rd = cynsdf::normalize({cameraRays[i].directionX, cameraRays[i].directionY, cameraRays[i].directionZ});
            for (float t = 0.0f; t < kMarchEnd && marched[i] < 0.0f; t += kMarchStep) {
                if (marchSess.value().evalDistance(camPos + rd * t, true, cynnl::CpuPrecisionMode::Fp16Emulated) <= 0.0f) {
                    marched[i] = t;
                }
            }
        }
    }, 16u);

    uint32_t otherOutcome = 0u, missed = 0u, elsewhere = 0u, hitCount = 0u;
    double offSurface = 0.0, normalDot = 0.0;
    for (uint32_t i = 0; i < kPx; ++i) {
        const bool exactHit = gNorm[i].w != 0.0f;
        otherOutcome += (rayHits[i].hit != 0u) != exactHit ? 1u : 0u;
        missed += (rayHits[i].hit != 0u) != (marched[i] >= 0.0f) ? 1u : 0u;
        if (rayHits[i].hit != 0u && marched[i] >= 0.0f) {
            elsewhere += std::fabs(rayHits[i].distance - marched[i]) > 0.01f ? 1u : 0u;
        }
        if (exactHit && rayHits[i].hit != 0u) {
            const cynsdf::Vec3 p{rayHits[i].positionX, rayHits[i].positionY, rayHits[i].positionZ};
            const cynsdf::Vec3 n{rayHits[i].normalX, rayHits[i].normalY, rayHits[i].normalZ};
            ++hitCount;
            offSurface += std::fabs(cynsdf::evalAnalyticSdf(cynsdf::AnalyticSceneType::CaveOverhangScene, p));
            normalDot += cynsdf::dot(n, cpuNorm[i]);
        }
    }
    REQUIRE(hitCount > 200u);
    offSurface /= hitCount;
    normalDot /= hitCount;
    std::printf("  [Raycast] %u rays; vs fine march: missed=%u elsewhere=%u; vs exact scene: otherOutcome=%u offSurface=%.5f normalDot=%.4f\n",
                kPx, missed, elsewhere, otherOutcome, offSurface, normalDot);
    CHECK(missed < kPx / 200u);       // the finest details
    CHECK(elsewhere < validPx / 100u);
    CHECK(otherOutcome < kPx / 100u); // silhouettes
    CHECK(offSurface < 0.01);         // surface error of the network
    CHECK(normalDot > 0.9);

    // Multi-instance smooth CSG GPU (BDA) vs CPU parity
    if (vkSess.deviceAddressEnabled()) {
        auto bytesRes = cynsdf::serializeSdfAsset(assetRes.value());
        REQUIRE(bytesRes.ok());
        auto cpuAssetRes = cynsdf::deserializeSdfAsset(bytesRes.value());
        REQUIRE(cpuAssetRes.ok());
        auto cpuSessRes = cynsdf::CpuSdfSession::create(std::move(cpuAssetRes.value()));
        REQUIRE(cpuSessRes.ok());

        const cynsdf::vk::GpuSdfAssetDesc assetDescs[1] = { vkSess.assetDesc() };
        const cynsdf::SdfCsgInstance cpuInsts[2] = {
            {0u, cynsdf::RigidTransform::fromTranslationRotationScale({-0.3f, 0.0f, 0.0f}, {0, 0, 0}, 0.8f),
             cynsdf::CsgOp::Union, 0.0f},
            {0u, cynsdf::RigidTransform::fromTranslationRotationScale({ 0.3f, 0.1f, 0.0f}, {0, 0.6f, 0}, 0.7f),
             cynsdf::CsgOp::SmoothUnion, 0.12f}
        };
        const cynsdf::vk::GpuCsgInstance gpuInsts[2] = {
            cynsdf::vk::toGpuCsgInstance(cpuInsts[0]),
            cynsdf::vk::toGpuCsgInstance(cpuInsts[1])
        };

        constexpr uint32_t kCsgN = 256u;
        std::vector<cynsdf::Vec4> csgPts(kCsgN);
        cynnl::Rng rng(31415ull);
        for (uint32_t i = 0; i < kCsgN; ++i) {
            csgPts[i] = {rng.nextUniform(-1.0f, 1.0f), rng.nextUniform(-1.0f, 1.0f), rng.nextUniform(-1.0f, 1.0f), 0.0f};
        }

        auto aBuf = cynnl::vk::GpuBuffer::create(ctx, sizeof(assetDescs), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        auto iBuf = cynnl::vk::GpuBuffer::create(ctx, sizeof(gpuInsts), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        auto cpBuf = cynnl::vk::GpuBuffer::create(ctx, kCsgN * sizeof(cynsdf::Vec4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        auto coBuf = cynnl::vk::GpuBuffer::create(ctx, kCsgN * sizeof(cynsdf::Vec4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        REQUIRE(aBuf.ok()); REQUIRE(iBuf.ok()); REQUIRE(cpBuf.ok()); REQUIRE(coBuf.ok());
        REQUIRE(aBuf.value().uploadHost(assetDescs, sizeof(assetDescs)).ok());
        REQUIRE(iBuf.value().uploadHost(gpuInsts, sizeof(gpuInsts)).ok());
        REQUIRE(cpBuf.value().uploadHost(csgPts.data(), kCsgN * sizeof(cynsdf::Vec4)).ok());

        REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
            recSt = vkSess.recordEvalCsg(cmd, aBuf.value().slice(), iBuf.value().slice(), 2u,
                                         cpBuf.value().slice(), coBuf.value().slice(), kCsgN, true, 0.005f);
            ctx.barrierToHost(cmd);
        }).ok());
        REQUIRE(recSt.ok());

        std::vector<cynsdf::Vec4> csgOut(kCsgN);
        REQUIRE(coBuf.value().downloadHost(csgOut.data(), kCsgN * sizeof(cynsdf::Vec4)).ok());

        const cynsdf::CpuSdfSession* cpuSessPtrs[1] = { &cpuSessRes.value() };
        float maxCsgDiff = 0.0f;
        for (uint32_t i = 0; i < kCsgN; ++i) {
            const float cd = cynsdf::CpuSdfSession::evalCsgDistance(
                cpuSessPtrs, cpuInsts, {csgPts[i].x, csgPts[i].y, csgPts[i].z}, false, cynnl::CpuPrecisionMode::Fp16Emulated);
            maxCsgDiff = std::max(maxCsgDiff, std::fabs(csgOut[i].w - cd));
        }
        std::printf("  [Multi-Instance BDA CSG Parity] maxDistDiff=%.6f\n", maxCsgDiff);
        CHECK(maxCsgDiff < 6e-3f);
    }
}
