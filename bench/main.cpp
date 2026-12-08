// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/core/analytic_sdf.hpp"
#include "cynsdf/core/asset.hpp"
#include "cynsdf/core/cpu_session.hpp"
#include "cynsdf/version.hpp"
#include "cynsdf/vk/vk_baker.hpp"
#include "cynsdf/vk/vk_session.hpp"

#include <cynnl/vk/buffer.hpp>
#include <cynnl/vk/headless_host.hpp>
#include <cynnl/vk/profiler.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using cynsdf::Vec3;
using cynsdf::Vec4;

void writePpm(const std::filesystem::path& path, uint32_t w, uint32_t h, const std::vector<uint8_t>& rgb) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "Warning: failed to write %s\n", path.string().c_str());
        return;
    }
    char hdr[64];
    const int n = std::snprintf(hdr, sizeof(hdr), "P6\n%u %u\n255\n", w, h);
    ofs.write(hdr, n);
    ofs.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    std::printf("  [PPM] Wrote %s (%ux%u)\n", path.string().c_str(), w, h);
}

uint8_t toU8(float v) noexcept {
    const float c = std::clamp(v, 0.0f, 1.0f);
    return static_cast<uint8_t>(std::round(c * 255.0f));
}

// Viridis-like perceptual heatmap for error visualization [0, 1]
Vec3 heatmapColor(float t) noexcept {
    t = std::clamp(t, 0.0f, 1.0f);
    if (t < 0.25f) {
        const float u = t * 4.0f;
        return {0.08f + 0.08f * u, 0.04f + 0.25f * u, 0.22f + 0.35f * u};
    }
    if (t < 0.5f) {
        const float u = (t - 0.25f) * 4.0f;
        return {0.16f - 0.04f * u, 0.29f + 0.30f * u, 0.57f - 0.05f * u};
    }
    if (t < 0.75f) {
        const float u = (t - 0.5f) * 4.0f;
        return {0.12f + 0.58f * u, 0.59f + 0.24f * u, 0.52f - 0.34f * u};
    }
    const float u = (t - 0.75f) * 4.0f;
    return {0.70f + 0.29f * u, 0.83f + 0.14f * u, 0.18f - 0.06f * u};
}

// Builds a raster-style G-Buffer (WorldPos + WorldNormal) for an analytic scene at W x H
// using fast parallel raymarching against the exact scene geometry.
void buildGBuffer(cynsdf::AnalyticSceneType scene,
                  uint32_t w, uint32_t h,
                  std::vector<Vec4>& outPos,
                  std::vector<Vec4>& outNorm)
{
    outPos.resize(static_cast<size_t>(w) * h);
    outNorm.resize(static_cast<size_t>(w) * h);

    const Vec3 camPos{0.15f, 0.48f, 2.30f};
    const Vec3 camTarget{0.0f, -0.14f, 0.0f};
    const Vec3 fwd = cynsdf::normalize(camTarget - camPos);
    const Vec3 right = cynsdf::normalize(cynsdf::cross(fwd, {0.0f, 1.0f, 0.0f}));
    const Vec3 up = cynsdf::cross(right, fwd);
    const float aspect = static_cast<float>(w) / static_cast<float>(h);

    cynnl::parallelFor(h, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            const float ny = 1.0f - (static_cast<float>(y) + 0.5f) / static_cast<float>(h) * 2.0f;
            for (uint32_t x = 0; x < w; ++x) {
                const float nx = (static_cast<float>(x) + 0.5f) / static_cast<float>(w) * 2.0f - 1.0f;
                const Vec3 rd = cynsdf::normalize(fwd + right * (nx * 0.58f * aspect) + up * (ny * 0.58f));

                float t = 0.0f;
                bool hit = false;
                for (int s = 0; s < 96 && t < 6.0f; ++s) {
                    const float d = cynsdf::evalAnalyticSdf(scene, camPos + rd * t);
                    if (d < 4e-4f) { hit = true; break; }
                    t += d;
                }
                const size_t idx = static_cast<size_t>(y) * w + x;
                if (hit) {
                    const Vec3 p = camPos + rd * t;
                    const Vec3 n = cynsdf::evalAnalyticNormal(scene, p);
                    outPos[idx] = {p, 1.0f};
                    outNorm[idx] = {n, 1.0f};
                } else {
                    outPos[idx] = {0.0f, 0.0f, 0.0f, 0.0f};
                    outNorm[idx] = {0.0f, 0.0f, 0.0f, 0.0f};
                }
            }
        }
    }, 4u);
}

// GPU-timed helper: runs `warmup` iterations then averages `iters` GPU timestamp measurements.
double benchmarkGpuMs(const cynnl::vk::HeadlessHost& host,
                      cynnl::vk::VkTimestampProfiler& prof,
                      uint32_t warmup,
                      uint32_t iters,
                      const std::function<void(VkCommandBuffer)>& recordPass)
{
    for (uint32_t i = 0; i < warmup; ++i) {
        (void)host.submitAndWait(recordPass);
    }
    double sumMs = 0.0;
    for (uint32_t i = 0; i < iters; ++i) {
        (void)host.submitAndWait([&](VkCommandBuffer cmd) {
            prof.reset(cmd, 2u);
            prof.writeTimestamp(cmd, 0u, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);
            recordPass(cmd);
            prof.writeTimestamp(cmd, 1u, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
        });
        auto ticks = prof.readResults(2u);
        if (ticks.ok() && ticks.value().size() >= 2u) {
            sumMs += prof.ticksToMs(ticks.value()[0], ticks.value()[1]);
        }
    }
    return sumMs / static_cast<double>(std::max(iters, 1u));
}

// Generates all 5 required PPM visual dumps using the GPU runtime.
void dumpBenchmarkImages(const cynnl::vk::HeadlessHost& host,
                         const cynsdf::SdfAsset& sceneAsset,
                         cynsdf::vk::VkSdfSession& sceneSess,
                         const std::filesystem::path& outDir)
{
    std::error_code ec;
    std::filesystem::create_directories(outDir, ec);
    const auto& ctx = host.ctx();

    constexpr uint32_t kW = 640u, kH = 360u, kPx = kW * kH;
    std::vector<Vec4> gPos, gNorm;
    buildGBuffer(cynsdf::AnalyticSceneType::CaveOverhangScene, kW, kH, gPos, gNorm);

    auto makeHostBuf = [&](VkDeviceSize bytes) {
        return cynnl::vk::GpuBuffer::create(
            ctx, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    };

    auto posBuf = makeHostBuf(kPx * sizeof(Vec4)).value();
    auto nrmBuf = makeHostBuf(kPx * sizeof(Vec4)).value();
    auto queryOutBuf = makeHostBuf(kPx * sizeof(Vec4)).value();
    auto saOutBuf = makeHostBuf(kPx * sizeof(float) * 2u).value();

    (void)posBuf.uploadHost(gPos.data(), kPx * sizeof(Vec4));
    (void)nrmBuf.uploadHost(gNorm.data(), kPx * sizeof(Vec4));

    // 1. Neural tetrahedral normals on GPU
    (void)host.submitAndWait([&](VkCommandBuffer cmd) {
        (void)sceneSess.recordQueryDistance(cmd, posBuf.slice(), queryOutBuf.slice(), kPx, true, false);
        ctx.barrierToHost(cmd);
    });
    std::vector<Vec4> neuralND(kPx);
    (void)queryOutBuf.downloadHost(neuralND.data(), kPx * sizeof(Vec4));

    // 2. Cone-traced Soft Shadows + SDF AO on GPU
    cynsdf::ShadowAoParams sp{};
    sp.lightDir = cynsdf::normalize({0.58f, 0.72f, 0.38f});
    sp.shadowPenumbraK = 10.0f;
    sp.shadowMinT = 0.02f;
    sp.shadowMaxT = 3.5f;
    sp.shadowSteps = 16u;
    sp.aoStepSize = 0.055f;
    sp.aoSteps = 5u;
    sp.aoIntensity = 1.15f;
    sp.normalBias = 0.008f;
    sp.useCoarseEarlyOut = 1u;

    (void)host.submitAndWait([&](VkCommandBuffer cmd) {
        (void)sceneSess.recordSoftShadowAo(cmd, posBuf.slice(), nrmBuf.slice(), saOutBuf.slice(), kPx, sp);
        ctx.barrierToHost(cmd);
    });
    std::vector<float> saOut(kPx * 2u);
    (void)saOutBuf.downloadHost(saOut.data(), kPx * 2u * sizeof(float));

    std::vector<uint8_t> imgNormals(kPx * 3u);
    std::vector<uint8_t> imgShadows(kPx * 3u);
    std::vector<uint8_t> imgAo(kPx * 3u);

    const Vec3 L = cynsdf::normalize(sp.lightDir);
    for (uint32_t i = 0; i < kPx; ++i) {
        const uint32_t y = i / kW;
        const float skyT = static_cast<float>(y) / static_cast<float>(kH);
        const Vec3 sky{0.10f + 0.06f * (1.0f - skyT), 0.13f + 0.09f * (1.0f - skyT), 0.20f + 0.14f * (1.0f - skyT)};

        if (gNorm[i].w == 0.0f) {
            imgNormals[3u * i + 0u] = toU8(sky.x);
            imgNormals[3u * i + 1u] = toU8(sky.y);
            imgNormals[3u * i + 2u] = toU8(sky.z);

            imgShadows[3u * i + 0u] = toU8(sky.x);
            imgShadows[3u * i + 1u] = toU8(sky.y);
            imgShadows[3u * i + 2u] = toU8(sky.z);

            imgAo[3u * i + 0u] = toU8(sky.x);
            imgAo[3u * i + 1u] = toU8(sky.y);
            imgAo[3u * i + 2u] = toU8(sky.z);
            continue;
        }

        const Vec3 n = cynsdf::normalize({neuralND[i].x, neuralND[i].y, neuralND[i].z});
        imgNormals[3u * i + 0u] = toU8(n.x * 0.5f + 0.5f);
        imgNormals[3u * i + 1u] = toU8(n.y * 0.5f + 0.5f);
        imgNormals[3u * i + 2u] = toU8(n.z * 0.5f + 0.5f);

        const float sh = saOut[2u * i + 0u];
        const float ao = saOut[2u * i + 1u];
        const float ndl = std::max(cynsdf::dot(n, L), 0.0f);
        const float lit = 0.14f * ao + 0.86f * ndl * sh;
        imgShadows[3u * i + 0u] = toU8(std::pow(std::clamp(lit * 1.02f, 0.0f, 1.0f), 1.0f / 2.2f));
        imgShadows[3u * i + 1u] = toU8(std::pow(std::clamp(lit * 0.98f, 0.0f, 1.0f), 1.0f / 2.2f));
        imgShadows[3u * i + 2u] = toU8(std::pow(std::clamp(lit * 0.92f, 0.0f, 1.0f), 1.0f / 2.2f));

        const float aoGamma = std::pow(std::clamp(ao, 0.0f, 1.0f), 1.0f / 2.2f);
        imgAo[3u * i + 0u] = toU8(aoGamma);
        imgAo[3u * i + 1u] = toU8(aoGamma);
        imgAo[3u * i + 2u] = toU8(aoGamma);
    }

    writePpm(outDir / "sdf_normals.ppm", kW, kH, imgNormals);
    writePpm(outDir / "sdf_soft_shadows.ppm", kW, kH, imgShadows);
    writePpm(outDir / "sdf_ao.ppm", kW, kH, imgAo);

    // 3. sdf_slice_error.ppm (512x256: left = neural SDF isolines on Y=-0.10 slice, right = |pred - exact| heatmap)
    {
        constexpr uint32_t sW = 512u, sH = 256u, halfW = 256u;
        const auto& dom = sceneAsset.meta.domain;
        std::vector<Vec4> slicePts(static_cast<size_t>(halfW) * sH);
        std::vector<float> exactD(static_cast<size_t>(halfW) * sH);
        const float sliceY = -0.10f;

        for (uint32_t y = 0; y < sH; ++y) {
            const float wz = dom.bounds.min.z + (static_cast<float>(y) + 0.5f) / static_cast<float>(sH) * dom.bounds.extent().z;
            for (uint32_t x = 0; x < halfW; ++x) {
                const float wx = dom.bounds.min.x + (static_cast<float>(x) + 0.5f) / static_cast<float>(halfW) * dom.bounds.extent().x;
                const size_t i = static_cast<size_t>(y) * halfW + x;
                slicePts[i] = {wx, sliceY, wz, 0.0f};
                exactD[i] = cynsdf::evalAnalyticSdf(cynsdf::AnalyticSceneType::CaveOverhangScene, {wx, sliceY, wz});
            }
        }
        const uint32_t sCount = halfW * sH;
        auto sIn = makeHostBuf(sCount * sizeof(Vec4)).value();
        auto sOut = makeHostBuf(sCount * sizeof(Vec4)).value();
        (void)sIn.uploadHost(slicePts.data(), sCount * sizeof(Vec4));
        (void)host.submitAndWait([&](VkCommandBuffer cmd) {
            (void)sceneSess.recordQueryDistance(cmd, sIn.slice(), sOut.slice(), sCount, false, false);
            ctx.barrierToHost(cmd);
        });
        std::vector<Vec4> predND(sCount);
        (void)sOut.downloadHost(predND.data(), sCount * sizeof(Vec4));

        std::vector<uint8_t> imgSlice(static_cast<size_t>(sW) * sH * 3u);
        for (uint32_t y = 0; y < sH; ++y) {
            for (uint32_t x = 0; x < halfW; ++x) {
                const size_t si = static_cast<size_t>(y) * halfW + x;
                const float d = predND[si].w;
                // Left half: IQ-style signed distance isoline visualization
                Vec3 col = (d > 0.0f) ? Vec3{0.92f, 0.56f, 0.24f} : Vec3{0.24f, 0.58f, 0.90f};
                col = col * (1.0f - std::exp(-6.0f * std::fabs(d)));
                col = col * (0.82f + 0.18f * std::cos(90.0f * d));
                const float zeroLine = 1.0f - std::clamp(std::fabs(d) / 0.012f, 0.0f, 1.0f);
                col = col * (1.0f - zeroLine) + Vec3{1.0f, 1.0f, 1.0f} * zeroLine;

                const size_t lIdx = (static_cast<size_t>(y) * sW + x) * 3u;
                imgSlice[lIdx + 0u] = toU8(col.x);
                imgSlice[lIdx + 1u] = toU8(col.y);
                imgSlice[lIdx + 2u] = toU8(col.z);

                // Right half: normalized absolute error heatmap (saturated at 0.01 normalized)
                const float errNorm = std::fabs(d - exactD[si]) * dom.invScale;
                const Vec3 hc = heatmapColor(errNorm / 0.01f);
                const size_t rIdx = (static_cast<size_t>(y) * sW + (x + halfW)) * 3u;
                imgSlice[rIdx + 0u] = toU8(hc.x);
                imgSlice[rIdx + 1u] = toU8(hc.y);
                imgSlice[rIdx + 2u] = toU8(hc.z);
            }
        }
        writePpm(outDir / "sdf_slice_error.ppm", sW, sH, imgSlice);
    }

    // 4. sdf_csg_demo.ppm (multi-instance smooth CSG combining baked Arch + Torus + smooth subtraction)
    if (sceneSess.deviceAddressEnabled()) {
        cynsdf::BakeOptions bopts{};
        bopts.preset = cynsdf::SdfPreset::Balanced;
        bopts.totalSteps = 1200u;
        bopts.sdfBatchSize = 4096u;
        bopts.eikonalBatchSize = 1024u;
        bopts.samplePoolSize = 131072u;
        bopts.evalSampleCount = 1024u;

        auto archAsset = cynsdf::vk::bakeSdfGpu(
            ctx, host.queue(), host.commandPool(),
            [](Vec3 p) { return cynsdf::evalAnalyticSdf(cynsdf::AnalyticSceneType::PiercedBoxArch, p); },
            cynsdf::analyticSceneBounds(cynsdf::AnalyticSceneType::PiercedBoxArch), bopts).value();
        auto torusAsset = cynsdf::vk::bakeSdfGpu(
            ctx, host.queue(), host.commandPool(),
            [](Vec3 p) { return cynsdf::evalAnalyticSdf(cynsdf::AnalyticSceneType::Torus, p); },
            cynsdf::analyticSceneBounds(cynsdf::AnalyticSceneType::Torus), bopts).value();

        auto archSess = cynsdf::vk::VkSdfSession::create(ctx, host.queue(), host.commandPool(), archAsset).value();
        auto torusSess = cynsdf::vk::VkSdfSession::create(ctx, host.queue(), host.commandPool(), torusAsset).value();

        const cynsdf::vk::GpuSdfAssetDesc assetsDesc[2] = { archSess.assetDesc(), torusSess.assetDesc() };
        const cynsdf::SdfCsgInstance csgInsts[3] = {
            // Base pierced arch
            {0u, cynsdf::RigidTransform::fromTranslationRotationScale({-0.15f, -0.05f, 0.0f}, {0.0f, 0.25f, 0.0f}, 0.95f),
             cynsdf::CsgOp::Union, 0.0f},
            // Smoothly blended tilted torus passing through the arch
            {1u, cynsdf::RigidTransform::fromTranslationRotationScale({ 0.35f,  0.12f, 0.18f}, {0.85f, 0.3f, 0.2f}, 0.80f),
             cynsdf::CsgOp::SmoothUnion, 0.10f},
            // Smoothly subtracted torus ring carving an organic groove into the top-left
            {1u, cynsdf::RigidTransform::fromTranslationRotationScale({-0.45f,  0.38f, 0.22f}, {0.3f, 0.0f, 0.9f}, 0.55f),
             cynsdf::CsgOp::SmoothSubtract, 0.06f}
        };
        const cynsdf::vk::GpuCsgInstance gpuInsts[3] = {
            cynsdf::vk::toGpuCsgInstance(csgInsts[0]),
            cynsdf::vk::toGpuCsgInstance(csgInsts[1]),
            cynsdf::vk::toGpuCsgInstance(csgInsts[2])
        };

        // Raymarch CSG scene on GPU iteratively (32 sphere-tracing passes over 400x300 pixels via recordEvalCsg!)
        constexpr uint32_t cW = 400u, cH = 300u, cPx = cW * cH;
        const Vec3 camPos{0.10f, 0.32f, 2.25f};
        const Vec3 fwd = cynsdf::normalize(Vec3{0.0f, 0.0f, 0.0f} - camPos);
        const Vec3 right = cynsdf::normalize(cynsdf::cross(fwd, {0.0f, 1.0f, 0.0f}));
        const Vec3 up = cynsdf::cross(right, fwd);
        const float aspect = static_cast<float>(cW) / static_cast<float>(cH);

        std::vector<Vec3> rayDirs(cPx);
        std::vector<float> rayT(cPx, 0.2f);
        std::vector<uint8_t> rayHit(cPx, 0u);
        std::vector<Vec4> marchPos(cPx);

        for (uint32_t y = 0; y < cH; ++y) {
            const float ny = 1.0f - (static_cast<float>(y) + 0.5f) / static_cast<float>(cH) * 2.0f;
            for (uint32_t x = 0; x < cW; ++x) {
                const float nx = (static_cast<float>(x) + 0.5f) / static_cast<float>(cW) * 2.0f - 1.0f;
                const uint32_t i = y * cW + x;
                rayDirs[i] = cynsdf::normalize(fwd + right * (nx * 0.55f * aspect) + up * (ny * 0.55f));
                marchPos[i] = {camPos + rayDirs[i] * rayT[i], 0.0f};
            }
        }

        auto aBuf = makeHostBuf(sizeof(assetsDesc)).value();
        auto iBuf = makeHostBuf(sizeof(gpuInsts)).value();
        auto pBuf = makeHostBuf(cPx * sizeof(Vec4)).value();
        auto oBuf = makeHostBuf(cPx * sizeof(Vec4)).value();
        (void)aBuf.uploadHost(assetsDesc, sizeof(assetsDesc));
        (void)iBuf.uploadHost(gpuInsts, sizeof(gpuInsts));

        std::vector<Vec4> stepOut(cPx);
        for (int step = 0; step < 40; ++step) {
            (void)pBuf.uploadHost(marchPos.data(), cPx * sizeof(Vec4));
            (void)host.submitAndWait([&](VkCommandBuffer cmd) {
                (void)archSess.recordEvalCsg(cmd, aBuf.slice(), iBuf.slice(), 3u,
                                             pBuf.slice(), oBuf.slice(), cPx, false, 0.005f);
                ctx.barrierToHost(cmd);
            });
            (void)oBuf.downloadHost(stepOut.data(), cPx * sizeof(Vec4));
            for (uint32_t i = 0; i < cPx; ++i) {
                if (rayHit[i] || rayT[i] > 5.0f) continue;
                const float d = stepOut[i].w;
                if (d < 2e-3f) {
                    rayHit[i] = 1u;
                } else {
                    rayT[i] += std::max(d * 0.9f, 2e-3f);
                    marchPos[i] = {camPos + rayDirs[i] * rayT[i], 0.0f};
                }
            }
        }

        // Final tetrahedral normal evaluation on GPU for hit points
        (void)pBuf.uploadHost(marchPos.data(), cPx * sizeof(Vec4));
        (void)host.submitAndWait([&](VkCommandBuffer cmd) {
            (void)archSess.recordEvalCsg(cmd, aBuf.slice(), iBuf.slice(), 3u,
                                         pBuf.slice(), oBuf.slice(), cPx, true, 0.005f);
            ctx.barrierToHost(cmd);
        });
        (void)oBuf.downloadHost(stepOut.data(), cPx * sizeof(Vec4));

        std::vector<uint8_t> imgCsg(cPx * 3u);
        const Vec3 keyL = cynsdf::normalize({0.55f, 0.72f, 0.42f});
        const Vec3 rimL = cynsdf::normalize({-0.65f, 0.35f, -0.55f});
        for (uint32_t i = 0; i < cPx; ++i) {
            const uint32_t y = i / cW;
            const float bg = static_cast<float>(y) / static_cast<float>(cH);
            if (!rayHit[i]) {
                imgCsg[3u * i + 0u] = toU8(0.09f + 0.05f * (1.0f - bg));
                imgCsg[3u * i + 1u] = toU8(0.11f + 0.08f * (1.0f - bg));
                imgCsg[3u * i + 2u] = toU8(0.18f + 0.14f * (1.0f - bg));
                continue;
            }
            const Vec3 n = cynsdf::normalize({stepOut[i].x, stepOut[i].y, stepOut[i].z});
            const float diff = std::max(cynsdf::dot(n, keyL), 0.0f);
            const float rim = std::max(cynsdf::dot(n, rimL), 0.0f) * 0.35f;
            const Vec3 baseCol{0.78f, 0.56f, 0.40f};
            const Vec3 col = baseCol * (0.16f + 0.84f * diff) + Vec3{0.30f, 0.52f, 0.88f} * rim;
            imgCsg[3u * i + 0u] = toU8(std::pow(std::clamp(col.x, 0.0f, 1.0f), 1.0f / 2.2f));
            imgCsg[3u * i + 1u] = toU8(std::pow(std::clamp(col.y, 0.0f, 1.0f), 1.0f / 2.2f));
            imgCsg[3u * i + 2u] = toU8(std::pow(std::clamp(col.z, 0.0f, 1.0f), 1.0f / 2.2f));
        }
        writePpm(outDir / "sdf_csg_demo.ppm", cW, cH, imgCsg);
    }
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    std::string deviceFilter;
    std::string dumpDir;
    uint32_t bakeSteps = 1800u;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--dump-images" && i + 1 < argc) {
            dumpDir = argv[++i];
        } else if (arg == "--device" && i + 1 < argc) {
            deviceFilter = argv[++i];
        } else if (arg == "--steps" && i + 1 < argc) {
            bakeSteps = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--help" || arg == "-h") {
            std::printf("cynsdf-bench %s\nUsage: cynsdf-bench [--device <sub_str>] [--dump-images <dir>] [--steps <N>]\n",
                        cynsdf::kVersionString);
            return 0;
        }
    }

    cynnl::vk::HeadlessHostOptions hopts{};
    hopts.deviceNameFilter = deviceFilter;
    auto hostRes = cynnl::vk::HeadlessHost::create(hopts);
    if (!hostRes.ok()) {
        std::fprintf(stderr, "Vulkan init failed: %s\n", hostRes.status().message.c_str());
        return 1;
    }
    auto& host = *hostRes.value();
    const auto& ctx = host.ctx();
    const auto& caps = ctx.capabilities();

    auto profRes = cynnl::vk::VkTimestampProfiler::create(ctx, 16u);
    if (!profRes.ok()) {
        std::fprintf(stderr, "Timestamp profiler failed: %s\n", profRes.status().message.c_str());
        return 1;
    }
    auto& prof = profRes.value();

    std::printf("===========================================================================\n");
    std::printf("CyNSDF %s Benchmark | GPU: %s\n", cynsdf::kVersionString, caps.deviceName.c_str());
    std::printf("  FP16=%d | DP4a=%d | CoopMat=%d | CoopVec=%d | BDA=%d | Subgroup=%u\n",
                caps.supportsFp16 ? 1 : 0, caps.supportsDp4a ? 1 : 0,
                caps.supportsCoopMat ? 1 : 0, caps.supportsCoopVec ? 1 : 0,
                caps.supportsBufferDeviceAddress ? 1 : 0, caps.subgroupSize);
    std::printf("===========================================================================\n\n");

    const cynsdf::SdfPreset presets[3] = {
        cynsdf::SdfPreset::Tiny,
        cynsdf::SdfPreset::Balanced,
        cynsdf::SdfPreset::Ultra
    };

    // -----------------------------------------------------------------------
    // 1. Compression & Baking Quality Benchmark (CaveOverhangScene)
    // -----------------------------------------------------------------------
    std::printf("1) Compression & Quality vs Dense FP16 256^3 (32 MiB) / 512^3 (256 MiB)\n");
    std::printf("---------------------------------------------------------------------------\n");
    std::printf("%-10s | %9s | %8s | %8s | %8s | %8s | %9s\n",
                "Preset", "Size KiB", "vs 256^3", "vs 512^3", "Surf MAE", "Eik Err", "Bake ms");
    std::printf("---------------------------------------------------------------------------\n");

    std::vector<cynsdf::SdfAsset> assets;
    std::vector<cynsdf::vk::VkSdfSession> sessions;
    assets.reserve(3);
    sessions.reserve(3);

    for (auto preset : presets) {
        cynsdf::BakeOptions bopts{};
        bopts.preset = preset;
        bopts.totalSteps = bakeSteps;
        bopts.sdfBatchSize = 4096u;
        bopts.eikonalBatchSize = 1024u;
        bopts.samplePoolSize = 393216u;
        bopts.evalSampleCount = 4096u;

        auto aRes = cynsdf::vk::bakeSdfGpu(
            ctx, host.queue(), host.commandPool(),
            [](Vec3 p) { return cynsdf::evalAnalyticSdf(cynsdf::AnalyticSceneType::CaveOverhangScene, p); },
            cynsdf::analyticSceneBounds(cynsdf::AnalyticSceneType::CaveOverhangScene),
            bopts);
        if (!aRes.ok()) {
            std::fprintf(stderr, "Bake failed for %s: %s\n", cynsdf::sdfPresetName(preset), aRes.status().message.c_str());
            return 1;
        }
        const auto& m = aRes.value().metrics;
        std::printf("%-10s | %9.1f | %7.1fx | %7.1fx | %8.5f | %8.4f | %9.1f\n",
                    cynsdf::sdfPresetName(preset),
                    static_cast<double>(m.serializedBytes) / 1024.0,
                    m.compressionVs256Fp16,
                    m.compressionVs512Fp16,
                    m.surfaceMaeNorm,
                    m.eikonalMeanAbsErr,
                    m.bakeTimeMs);

        auto sRes = cynsdf::vk::VkSdfSession::create(ctx, host.queue(), host.commandPool(), aRes.value());
        if (!sRes.ok()) {
            std::fprintf(stderr, "VkSdfSession failed: %s\n", sRes.status().message.c_str());
            return 1;
        }
        assets.push_back(std::move(aRes.value()));
        sessions.push_back(std::move(sRes.value()));
    }
    std::printf("\n");

    // -----------------------------------------------------------------------
    // 2. Massive GPU Particle Collisions (100k & 1M, with & without CoarseGrid3D)
    // -----------------------------------------------------------------------
    std::printf("2) Massive GPU Particle Collisions (with vs without CoarseGrid3D early-out)\n");
    std::printf("---------------------------------------------------------------------------\n");
    std::printf("%-10s | %9s | %12s | %12s | %8s | %10s\n",
                "Preset", "Particles", "NoEarlyOut", "CoarseGrid", "Speedup", "Backend");
    std::printf("---------------------------------------------------------------------------\n");

    constexpr uint32_t kMaxParticles = 1000000u;
    const auto& dom = assets[1].meta.domain;
    const Vec3 center = dom.bounds.center();
    const Vec3 halfExt = dom.bounds.extent() * 1.15f; // realistic game-world particle cloud around asset

    std::vector<cynsdf::vk::GpuParticle> hostParticles(kMaxParticles);
    cynnl::Rng rng(1234567ull);
    for (uint32_t i = 0; i < kMaxParticles; ++i) {
        cynsdf::ParticleState p{};
        p.position = center + Vec3{
            rng.nextUniform(-halfExt.x, halfExt.x),
            rng.nextUniform(-halfExt.y, halfExt.y),
            rng.nextUniform(-halfExt.z, halfExt.z)
        };
        p.radius = 0.025f;
        p.velocity = {0.0f, -1.5f, 0.0f};
        p.restitution = 0.4f;
        p.friction = 0.1f;
        hostParticles[i] = cynsdf::vk::toGpuParticle(p);
    }

    const VkDeviceSize pBytes = static_cast<VkDeviceSize>(kMaxParticles) * sizeof(cynsdf::vk::GpuParticle);
    const VkDeviceSize rBytes = static_cast<VkDeviceSize>(kMaxParticles) * sizeof(cynsdf::vk::GpuCollisionResult);

    auto pDevBuf = cynnl::vk::GpuBuffer::create(
        ctx, pBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();
    auto rDevBuf = cynnl::vk::GpuBuffer::create(
        ctx, rBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();
    {
        auto stg = cynnl::vk::GpuBuffer::create(
            ctx, pBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
        (void)stg.uploadHost(hostParticles.data(), pBytes);
        (void)host.submitAndWait([&](VkCommandBuffer cmd) {
            VkBufferCopy c{0, 0, pBytes};
            ctx.table().vkCmdCopyBuffer(cmd, stg.handle(), pDevBuf.handle(), 1u, &c);
            ctx.barrierTransferToCompute(cmd);
        });
    }

    const uint32_t pCounts[2] = {100000u, 1000000u};
    const bool isIntegrated = (caps.deviceName.find("Radeon(TM) Graphics") != std::string::npos);
    const uint32_t colWarmup = isIntegrated ? 1u : 2u;
    const uint32_t colIters = isIntegrated ? 3u : 6u;
    for (size_t pi = 0; pi < 3; ++pi) {
        for (uint32_t nPart : pCounts) {
            // Read-only resolveElastic=false keeps particle positions identical across timed iterations
            const double msNoCoarse = benchmarkGpuMs(host, prof, colWarmup, colIters, [&](VkCommandBuffer cmd) {
                (void)sessions[pi].recordResolveParticleCollisions(
                    cmd, pDevBuf.slice(), rDevBuf.slice(), nPart, {false, false});
            });
            const double msCoarse = benchmarkGpuMs(host, prof, colWarmup, colIters, [&](VkCommandBuffer cmd) {
                (void)sessions[pi].recordResolveParticleCollisions(
                    cmd, pDevBuf.slice(), rDevBuf.slice(), nPart, {false, true});
            });
            std::printf("%-10s | %9u | %9.2f ms | %9.2f ms | %7.2fx | %-10s\n",
                        cynsdf::sdfPresetName(presets[pi]), nPart, msNoCoarse, msCoarse,
                        msNoCoarse / std::max(msCoarse, 1e-4),
                        sessions[pi].usingCoopVecInline() ? "CoopVec" : "FP16");
        }
    }
    std::printf("\n");

    // -----------------------------------------------------------------------
    // 3. Soft Shadows + SDF AO (1080p full-res & half-res, Raster without RT)
    // -----------------------------------------------------------------------
    std::printf("3) Cone-Traced Soft Shadows (12 steps) + SDF AO (5 steps) - Raster, No RT\n");
    std::printf("---------------------------------------------------------------------------\n");
    std::printf("%-10s | %-18s | %10s | %10s | %10s\n",
                "Preset", "Resolution", "GPU ms", "Mpx/s", "Backend");
    std::printf("---------------------------------------------------------------------------\n");

    struct ResCase { const char* label; uint32_t w; uint32_t h; };
    const ResCase resCases[2] = {
        {"1080p Half (960x540)",  960u,  540u},
        {"1080p Full (1920x1080)", 1920u, 1080u}
    };

    cynsdf::ShadowAoParams sp{};
    sp.lightDir = cynsdf::normalize({0.58f, 0.72f, 0.38f});
    sp.shadowPenumbraK = 10.0f;
    sp.shadowMinT = 0.02f;
    sp.shadowMaxT = 3.5f;
    sp.shadowSteps = 12u;
    sp.aoStepSize = 0.055f;
    sp.aoSteps = 5u;
    sp.aoIntensity = 1.1f;
    sp.normalBias = 0.008f;
    sp.useCoarseEarlyOut = 1u;

    for (const auto& rc : resCases) {
        const uint32_t px = rc.w * rc.h;
        std::vector<Vec4> gPos, gNorm;
        buildGBuffer(cynsdf::AnalyticSceneType::CaveOverhangScene, rc.w, rc.h, gPos, gNorm);

        const VkDeviceSize gbBytes = static_cast<VkDeviceSize>(px) * sizeof(Vec4);
        const VkDeviceSize saBytes = static_cast<VkDeviceSize>(px) * sizeof(float) * 2ull;

        auto posDev = cynnl::vk::GpuBuffer::create(
            ctx, gbBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();
        auto nrmDev = cynnl::vk::GpuBuffer::create(
            ctx, gbBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();
        auto saDev = cynnl::vk::GpuBuffer::create(
            ctx, saBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();
        {
            auto stg = cynnl::vk::GpuBuffer::create(
                ctx, gbBytes * 2ull, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
            (void)stg.uploadHost(gPos.data(), gbBytes, 0);
            (void)stg.uploadHost(gNorm.data(), gbBytes, gbBytes);
            (void)host.submitAndWait([&](VkCommandBuffer cmd) {
                VkBufferCopy c0{0, 0, gbBytes};
                VkBufferCopy c1{gbBytes, 0, gbBytes};
                ctx.table().vkCmdCopyBuffer(cmd, stg.handle(), posDev.handle(), 1u, &c0);
                ctx.table().vkCmdCopyBuffer(cmd, stg.handle(), nrmDev.handle(), 1u, &c1);
                ctx.barrierTransferToCompute(cmd);
            });
        }

        for (size_t pi = 0; pi < 3; ++pi) {
            const uint32_t saWarm = isIntegrated ? 1u : 2u;
            const uint32_t saIter = isIntegrated ? 2u : 5u;
            const double ms = benchmarkGpuMs(host, prof, saWarm, saIter, [&](VkCommandBuffer cmd) {
                (void)sessions[pi].recordSoftShadowAo(cmd, posDev.slice(), nrmDev.slice(), saDev.slice(), px, sp);
            });
            const double mpxPerSec = (static_cast<double>(px) / 1e6) / (ms / 1000.0);
            std::printf("%-10s | %-18s | %7.2f ms | %10.1f | %-10s\n",
                        cynsdf::sdfPresetName(presets[pi]), rc.label, ms, mpxPerSec,
                        sessions[pi].usingCoopVecInline() ? "CoopVec" : "FP16");
        }
    }
    std::printf("\n");

    // -----------------------------------------------------------------------
    // 4. Optional PPM visual dumps
    // -----------------------------------------------------------------------
    if (!dumpDir.empty()) {
        std::printf("4) Dumping PPM visual verification images to %s\n", dumpDir.c_str());
        dumpBenchmarkImages(host, assets[1], sessions[1], dumpDir);
    }

    return 0;
}
