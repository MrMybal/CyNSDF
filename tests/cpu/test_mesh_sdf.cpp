// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/core/mesh_sdf.hpp"

#include <doctest/doctest.h>

#include <cmath>

TEST_CASE("OBJ parser loads quad faces, v/vt/vn syntax, and negative indices") {
    constexpr const char* kCubeObj = R"(
# Minimalist unit cube in [-1, 1]^3
v -1 -1 -1
v  1 -1 -1
v  1  1 -1
v -1  1 -1
v -1 -1  1
v  1 -1  1
v  1  1  1
v -1  1  1

vt 0 0
vn 0 0 1

# Mix quad, v/vt/vn, and negative indices (outward CCW)
f 1/1/1 4/1/1 3/1/1 2/1/1
f 5//1 6//1 7//1 8//1
f 1 2 6 5
f 4 8 7 3
f -8 -4 -1 -5
f 2 3 7 6
)";

    auto meshRes = cynsdf::loadObjFromString(kCubeObj);
    REQUIRE(meshRes.ok());
    const auto& mesh = meshRes.value();
    CHECK(mesh.vertices.size() == 8u);
    CHECK(mesh.triangleCount() == 12u);

    auto evalPseudo = cynsdf::MeshSdfEvaluator::create(mesh, cynsdf::MeshSignMode::AngleWeightedPseudo);
    REQUIRE(evalPseudo.ok());
    CHECK(evalPseudo.value().isWatertightManifold());

    auto evalWind = cynsdf::MeshSdfEvaluator::create(mesh, cynsdf::MeshSignMode::WindingNumber);
    REQUIRE(evalWind.ok());

    auto exactBox = [](cynsdf::Vec3 p) {
        const cynsdf::Vec3 q = cynsdf::absVec(p) - cynsdf::Vec3{1.0f};
        return cynsdf::length(cynsdf::maxVec(q, cynsdf::Vec3{0.0f})) +
               std::min(std::max(q.x, std::max(q.y, q.z)), 0.0f);
    };

    // Test interior, face-aligned, edge-aligned, corner-aligned, and exterior points
    const cynsdf::Vec3 testPts[] = {
        { 0.0f,  0.0f,  0.0f}, // deep inside -> -1.0
        { 0.5f,  0.2f, -0.3f}, // inside -> -0.5
        { 0.99f, 0.99f, 0.99f},// inside near corner -> -0.01
        { 1.0f,  0.0f,  0.0f}, // on face -> 0.0
        { 1.5f,  0.0f,  0.0f}, // outside face -> +0.5
        { 2.0f,  2.0f,  0.0f}, // outside edge -> sqrt(2)
        { 2.0f,  2.0f,  2.0f}, // outside corner -> sqrt(3)
        {-1.3f, -1.4f, -1.5f}  // negative octant outside
    };

    for (const auto& p : testPts) {
        const float gt = exactBox(p);
        const float dp = evalPseudo.value().signedDistance(p);
        const float dw = evalWind.value().signedDistance(p);
        CHECK(dp == doctest::Approx(gt).epsilon(1e-4f));
        CHECK(dw == doctest::Approx(gt).epsilon(1e-4f));
    }
}

TEST_CASE("MeshSdfEvaluator exact interior/exterior sign on watertight torus & icosphere") {
    auto torusMesh = cynsdf::makeTorusMesh(0.6f, 0.2f, 40u, 20u);
    auto evalRes = cynsdf::MeshSdfEvaluator::create(std::move(torusMesh), cynsdf::MeshSignMode::Auto);
    REQUIRE(evalRes.ok());
    const auto& eval = evalRes.value();
    CHECK(eval.isWatertightManifold());
    CHECK(eval.activeSignMode() == cynsdf::MeshSignMode::AngleWeightedPseudo);

    // Center of torus hole must be strictly OUTSIDE (+0.4)
    const float dHole = eval.signedDistance({0.0f, 0.0f, 0.0f});
    CHECK(dHole > 0.35f);
    CHECK(eval.windingNumber({0.0f, 0.0f, 0.0f}) < 0.05f);

    // Inside the tube ring must be strictly INSIDE (-0.2)
    const float dTube = eval.signedDistance({0.6f, 0.0f, 0.0f});
    CHECK(dTube < -0.15f);
    CHECK(eval.windingNumber({0.6f, 0.0f, 0.0f}) > 0.95f);

    // Far outside
    CHECK(eval.signedDistance({1.5f, 0.0f, 0.0f}) > 0.65f);
}
