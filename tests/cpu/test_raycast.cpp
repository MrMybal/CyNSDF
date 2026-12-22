// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/core/cpu_session.hpp"

#include "../common/baked_sphere.hpp"
#include "../common/raycast_rays.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {

cynsdf::CpuSdfSession sphereSession() {
    auto asset = cynsdf_test::bakeSphere();
    REQUIRE(asset.ok());
    auto session = cynsdf::CpuSdfSession::create(std::move(asset.value()));
    REQUIRE(session.ok());
    return std::move(session.value());
}

} // namespace

TEST_CASE("A1: raycasts find the point where each ray enters the solid") {
    const auto session = sphereSession();
    const auto rays = cynsdf_test::raysAround({}, cynsdf_test::kSphereRadius, 4000u);

    for (const uint32_t useCoarse : {1u, 0u}) {
        CAPTURE(useCoarse);
        cynsdf::RaycastParams params{};
        params.useCoarseEarlyOut = useCoarse;
        std::vector<cynsdf::SdfRayHit> hits(rays.size());
        REQUIRE(session.raycastBatch(rays, hits, params).ok());

        uint32_t hitCount = 0u, wrongHits = 0u, wrongDistances = 0u, offSurface = 0u, wrongNormals = 0u, tooLate = 0u;
        for (size_t i = 0; i < rays.size(); ++i) {
            const auto& ray = rays[i];
            const auto& hit = hits[i];
            float depth = 0.0f;
            const float expected = cynsdf_test::raySphere(ray, cynsdf_test::kSphereRadius, depth);
            const cynsdf::Vec3 dir = cynsdf::normalize(ray.direction);
            if (std::fabs(depth) > 0.02f && std::fabs(cynsdf::length(ray.origin) - cynsdf_test::kSphereRadius) > 0.02f) {
                wrongHits += (hit.hit != 0u) != (expected >= 0.0f) ? 1u : 0u;
            }
            if (hit.hit == 0u) {
                CHECK(hit.distance == ray.maxDistance);
                continue;
            }
            ++hitCount;
            wrongDistances += (depth > 0.1f && std::fabs(hit.distance - expected) > 0.03f) ? 1u : 0u;
            wrongDistances += cynsdf::length(ray.origin + dir * hit.distance - hit.position) > 1e-4f ? 1u : 0u;
            if (hit.distance > 0.0f) {
                offSurface += std::fabs(session.evalDistance(hit.position)) > 2e-4f ? 1u : 0u;
                // Nothing solid on the way.
                for (float t = 0.004f; t < hit.distance - 0.002f && i % 8u == 0u; t += 0.004f) {
                    tooLate += session.evalDistance(ray.origin + dir * t) < -1e-3f ? 1u : 0u;
                }
            }
            wrongNormals += (cynsdf::length(hit.position) > 0.3f &&
                             cynsdf::dot(hit.normal, cynsdf::normalize(hit.position)) < 0.9f) ? 1u : 0u;
        }
        CHECK(hitCount > 1500u);
        CHECK(hitCount < 3500u);
        CHECK(wrongHits == 0u);
        CHECK(wrongDistances == 0u);
        CHECK(offSurface == 0u);
        CHECK(tooLate == 0u);
        CHECK(wrongNormals == 0u);
    }
}

TEST_CASE("A1: raycast limits: length, origin inside, axis-aligned, far away, unusable rays") {
    const auto session = sphereSession();
    const float r = cynsdf_test::kSphereRadius;

    // Along each axis, from outside the domain
    for (uint32_t axis = 0; axis < 3u; ++axis) {
        for (const float side : {-1.0f, 1.0f}) {
            CAPTURE(axis);
            CAPTURE(side);
            cynsdf::SdfRay ray{};
            ray.origin[axis] = 4.0f * side;
            ray.direction = {};
            ray.direction[axis] = -2.0f * side;
            const auto hit = session.raycast(ray);
            REQUIRE(hit.hit == 1u);
            CHECK(hit.distance == doctest::Approx(4.0f - r).epsilon(0.005));
            CHECK(hit.normal[axis] * side > 0.95f);

            ray.maxDistance = hit.distance + 0.01f;
            CHECK(session.raycast(ray).hit == 1u);
            ray.maxDistance = hit.distance - 0.01f; // stops just before the surface
            CHECK(session.raycast(ray).hit == 0u);
            CHECK(session.raycast(ray).distance == ray.maxDistance);
            ray.maxDistance = 1e6f;
            ray.direction[axis] = 2.0f * side; // away from the sphere
            CHECK(session.raycast(ray).hit == 0u);
        }
    }

    // From inside: hit at once, with the way out as normal
    const auto inside = session.raycast({{0.0f, 0.3f, 0.0f}, {1.0f, 0.0f, 0.0f}});
    CHECK(inside.hit == 1u);
    CHECK(inside.distance == 0.0f);
    CHECK(inside.normal.y > 0.9f);

    // From very far away
    const auto far = session.raycast({{3000.0f, 0.0f, 0.0f}, {-1.0f, 0.0f, 0.0f}, 1e6f});
    CHECK(far.hit == 1u);
    CHECK(far.distance == doctest::Approx(3000.0f - r).epsilon(1e-5));
    CHECK(far.position.x == doctest::Approx(r).epsilon(0.05));

    // Beside the domain, along its faces
    CHECK(session.raycast({{-5.0f, 3.0f, 0.0f}, {1.0f, 0.0f, 0.0f}}).hit == 0u);

    // Unusable rays are misses
    constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
    CHECK(session.raycast({{-5.0f, 0.0f, 0.0f}, {}}).hit == 0u);
    CHECK(session.raycast({{-5.0f, 0.0f, 0.0f}, {kNan, 0.0f, 0.0f}}).hit == 0u);
    CHECK(session.raycast({{kNan, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}}).hit == 0u);
    CHECK(session.raycast({{-5.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, -1.0f}).hit == 0u);

    std::vector<cynsdf::SdfRay> rays(2u);
    std::vector<cynsdf::SdfRayHit> tooFew(1u);
    CHECK_FALSE(session.raycastBatch(rays, tooFew).ok());
}
