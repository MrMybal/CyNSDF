// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/bake/baker.hpp"
#include "cynsdf/core/cpu_session.hpp"
#include "cynsdf/core/csg.hpp"

#include "../common/baked_sphere.hpp"
#include "../common/csg_scene.hpp"
#include "../common/scaled_scene.hpp"

#include <doctest/doctest.h>

#include <chrono>
#include <cmath>
#include <vector>

TEST_CASE("Smooth CSG operators satisfy mathematical identities") {
    // Hard limits when k == 0
    CHECK(cynsdf::smin(0.2f, 0.5f, 0.0f) == doctest::Approx(0.2f));
    CHECK(cynsdf::smax(0.2f, 0.5f, 0.0f) == doctest::Approx(0.5f));
    CHECK(cynsdf::opSubtract(0.2f, -0.3f, 0.0f) == doctest::Approx(0.3f));
    CHECK(cynsdf::opIntersect(0.2f, 0.5f, 0.0f) == doctest::Approx(0.5f));

    // Smooth blend lowers smin strictly below min(a, b) when |a - b| < k
    const float sm = cynsdf::smin(0.1f, 0.1f, 0.2f);
    CHECK(sm == doctest::Approx(0.1f - 0.2f * 0.25f));
    CHECK(sm < 0.1f);

    // Smooth union is symmetric
    CHECK(cynsdf::smin(0.12f, 0.19f, 0.2f) == doctest::Approx(cynsdf::smin(0.19f, 0.12f, 0.2f)));

    // Smooth subtraction removes B from A
    CHECK(cynsdf::opSubtract(-0.2f, -0.2f, 0.1f) > 0.0f);
}

TEST_CASE("CpuSdfSession collisions, soft shadows, AO, and multi-instance CSG") {
    // Quick CPU bake of an analytic sphere for fast functional session testing
    cynsdf::BakeOptions opts{};
    opts.preset = cynsdf::SdfPreset::Tiny;
    opts.backend = cynsdf::BakeBackend::Cpu;
    opts.totalSteps = 350u;
    opts.sdfBatchSize = 512u;
    opts.eikonalBatchSize = 128u;
    opts.samplePoolSize = 16384u;
    opts.evalSampleCount = 1024u;
    opts.coarseGridResolution = 16u;
    opts.lossParams.huberDelta = 0.05f;

    auto assetRes = cynsdf::bakeAnalyticSdf(cynsdf::AnalyticSceneType::Sphere, opts);
    REQUIRE(assetRes.ok());

    auto sessRes = cynsdf::CpuSdfSession::create(std::move(assetRes.value()));
    REQUIRE(sessRes.ok());
    const auto& sess = sessRes.value();

    // 1. Elastic particle collision resolution: 64 particles penetrating the sphere
    std::vector<cynsdf::ParticleState> particles(64u);
    std::vector<cynsdf::CollisionResult> results(64u);
    cynnl::Rng rng(555ull);
    for (uint32_t i = 0; i < 64u; ++i) {
        cynsdf::Vec3 dir = cynsdf::normalize({rng.nextUniform(-1, 1), rng.nextUniform(-1, 1), rng.nextUniform(-1, 1)});
        // Place half penetrating inside r=0.65, half safely outside at r=1.4
        const float distFromOrigin = (i < 32u) ? 0.58f : 1.40f;
        particles[i].position = dir * distFromOrigin;
        particles[i].radius = 0.05f;
        particles[i].velocity = -dir * 2.0f;
        particles[i].restitution = 0.5f;
        particles[i].friction = 0.1f;
    }

    REQUIRE(sess.resolveParticleCollisions(particles, results, true, true).ok());

    uint32_t penetratedCount = 0u;
    for (uint32_t i = 0; i < 64u; ++i) {
        if (i < 32u) {
            CHECK(results[i].penetrated == 1u);
            penetratedCount += results[i].penetrated;
            // After elastic push-out, particle should have zero residual penetration (within small tolerance)
            const float postDist = sess.evalDistance(particles[i].position, false);
            CHECK(postDist >= particles[i].radius - 0.015f);
            // Velocity should now point outward along normal
            CHECK(cynsdf::dot(particles[i].velocity, results[i].contactNormal) > 0.0f);
        } else {
            CHECK(results[i].penetrated == 0u);
        }
    }
    CHECK(penetratedCount == 32u);

    // 2. Cone soft shadow & SDF AO: point on top (+Y) is lit, point directly beneath sphere (-Y) is shadowed
    cynsdf::ShadowAoParams sp{};
    sp.lightDir = {0.0f, 1.0f, 0.0f};
    sp.shadowSteps = 16u;
    sp.shadowPenumbraK = 10.0f;
    sp.aoSteps = 5u;

    const float litShadow = sess.traceSoftShadow({0.0f, 0.66f, 0.0f}, {0.0f, 1.0f, 0.0f}, sp);
    const float darkShadow = sess.traceSoftShadow({0.0f, -0.85f, 0.0f}, {0.0f, 1.0f, 0.0f}, sp);
    CHECK(litShadow > 0.85f);
    CHECK(darkShadow < 0.25f);

    const float openAo = sess.evalAmbientOcclusion({0.0f, 0.66f, 0.0f}, {0.0f, 1.0f, 0.0f}, sp);
    CHECK(openAo > 0.80f);

    // 3. Multi-instance smooth CSG: two offset spheres unioned & subtracted
    const cynsdf::CpuSdfSession* sessions[1] = {&sess};
    const cynsdf::SdfCsgInstance unionInst[2] = {
        {0u, cynsdf::RigidTransform::fromTranslationRotationScale({-0.5f, 0.0f, 0.0f}, {0, 0, 0}, 1.0f),
         cynsdf::CsgOp::Union, 0.0f},
        {0u, cynsdf::RigidTransform::fromTranslationRotationScale({ 0.5f, 0.0f, 0.0f}, {0, 0, 0}, 1.0f),
         cynsdf::CsgOp::SmoothUnion, 0.15f}
    };
    const float dMid = cynsdf::CpuSdfSession::evalCsgDistance(sessions, unionInst, {0.0f, 0.0f, 0.0f});
    CHECK(dMid < -0.10f); // both spheres overlap at origin (each radius 0.65 at +/-0.5)

    const cynsdf::SdfCsgInstance subInst[2] = {
        {0u, cynsdf::RigidTransform::identity(), cynsdf::CsgOp::Union, 0.0f},
        {0u, cynsdf::RigidTransform::fromTranslationRotationScale({0.0f, 0.0f, 0.0f}, {0, 0, 0}, 0.5f),
         cynsdf::CsgOp::Subtract, 0.0f}
    };
    // Hollow shell: outer sphere (r=0.65) minus inner sphere (r=0.325)
    // - Origin inside carved cavity -> strictly positive (> 0.15)
    // - Shell wall at r=0.50        -> strictly negative (< -0.10)
    // - Exterior at r=1.00          -> strictly positive (> 0.25)
    const float dHollowCenter = cynsdf::CpuSdfSession::evalCsgDistance(sessions, subInst, {0.0f, 0.0f, 0.0f});
    const float dHollowWall   = cynsdf::CpuSdfSession::evalCsgDistance(sessions, subInst, {0.50f, 0.0f, 0.0f});
    const float dHollowOut    = cynsdf::CpuSdfSession::evalCsgDistance(sessions, subInst, {1.00f, 0.0f, 0.0f});
    CHECK(dHollowCenter > 0.15f);
    CHECK(dHollowWall < -0.10f);
    CHECK(dHollowOut > 0.25f);
}

TEST_CASE("B3: the coarse grid does not darken soft shadows") {
    auto assetRes = cynsdf_test::bakeSphere();
    REQUIRE(assetRes.ok());
    auto sessRes = cynsdf::CpuSdfSession::create(std::move(assetRes.value()));
    REQUIRE(sessRes.ok());
    const auto& sess = sessRes.value();

    cynsdf::ShadowAoParams params{};
    params.lightDir = {0.0f, 1.0f, 0.0f};
    params.shadowSteps = 64u;

    // Vertical rays passing beside the sphere, further and further away from it.
    for (int i = 0; i <= 40; ++i) {
        const float x = 0.60f + 0.01f * static_cast<float>(i);
        CAPTURE(x);
        const cynsdf::Vec3 p{x, -1.2f, 0.0f};
        params.useCoarseEarlyOut = 0u;
        const float network = sess.traceSoftShadow(p, {0.0f, 1.0f, 0.0f}, params);
        params.useCoarseEarlyOut = 1u;
        const float withGrid = sess.traceSoftShadow(p, {0.0f, 1.0f, 0.0f}, params);
        CHECK(withGrid == doctest::Approx(network).epsilon(0.05));
        if (x > 0.67f) { // closest point: 12 * (x - 0.5) / 1.2 > 1
            CHECK(withGrid > 0.95f);
        }
    }
}

TEST_CASE("B6: shadows, occlusion and collisions do not depend on the unit of length") {
    auto run = [](float unit) {
        auto assetRes = cynsdf_test::bakeSphere(unit);
        REQUIRE(assetRes.ok());
        auto sessRes = cynsdf::CpuSdfSession::create(std::move(assetRes.value()));
        REQUIRE(sessRes.ok());
        const auto scene = cynsdf_test::makeScaledScene(unit);
        cynsdf_test::ScaledResults out;
        out.shading.resize(scene.positions.size());
        REQUIRE(sessRes.value().evaluateSoftShadowAo(scene.positions, scene.normals, out.shading, scene.shading).ok());
        out.particles = scene.particles;
        std::vector<cynsdf::CollisionResult> contacts(out.particles.size());
        REQUIRE(sessRes.value().resolveParticleCollisions(out.particles, contacts).ok());
        return out;
    };
    const auto reference = run(1.0f);
    for (const float unit : cynsdf_test::kUnits) {
        cynsdf_test::checkSameScene(reference, run(unit), unit);
    }
}

TEST_CASE("O2: instances too far away to matter are skipped without changing the CSG result") {
    auto assetRes = cynsdf_test::bakeSphere();
    REQUIRE(assetRes.ok());
    auto sessRes = cynsdf::CpuSdfSession::create(std::move(assetRes.value()));
    REQUIRE(sessRes.ok());
    const cynsdf::CpuSdfSession* sessions[1] = {&sessRes.value()};

    const auto instances = cynsdf_test::scatteredInstances(64u, 8.0f);
    const auto points = cynsdf_test::scatteredPoints(4000u, 10.0f, instances);

    using Clock = std::chrono::steady_clock;
    std::vector<float> all(points.size()), actual(points.size());
    const auto t0 = Clock::now();
    for (size_t i = 0; i < points.size(); ++i) {
        all[i] = cynsdf_test::csgOfAllInstances(sessRes.value(), instances, points[i]);
    }
    const auto t1 = Clock::now();
    for (size_t i = 0; i < points.size(); ++i) {
        actual[i] = cynsdf::CpuSdfSession::evalCsgDistance(sessions, instances, points[i]);
    }
    const auto t2 = Clock::now();

    uint32_t different = 0u, inside = 0u;
    for (size_t i = 0; i < points.size(); ++i) {
        different += actual[i] != all[i] ? 1u : 0u; // the same bits
        inside += all[i] < 0.0f ? 1u : 0u;
    }
    CHECK(different == 0u);
    CHECK(inside > 100u);
    const double everyInstance = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(points.size());
    const double query = std::chrono::duration<double, std::micro>(t2 - t1).count() / static_cast<double>(points.size());
    MESSAGE("every instance " << everyInstance << " us, evalCsgDistance " << query << " us");
    CHECK(query < 0.5 * everyInstance);
}
