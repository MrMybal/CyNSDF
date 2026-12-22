// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/core/mesh_sdf.hpp"

#include <doctest/doctest.h>

#include <cmath>
#include <functional>
#include <utility>

namespace {

// Appends `src` moved by `offset` to `dst`; `inverted` reverses the winding of every triangle.
void appendMesh(cynsdf::TriangleMesh& dst, const cynsdf::TriangleMesh& src, cynsdf::Vec3 offset, bool inverted) {
    const uint32_t base = static_cast<uint32_t>(dst.vertices.size());
    for (const cynsdf::Vec3& v : src.vertices) {
        dst.vertices.push_back(v + offset);
    }
    for (size_t i = 0; i + 2u < src.indices.size(); i += 3u) {
        dst.indices.push_back(base + src.indices[i]);
        dst.indices.push_back(base + src.indices[i + (inverted ? 2u : 1u)]);
        dst.indices.push_back(base + src.indices[i + (inverted ? 1u : 2u)]);
    }
}

cynsdf::TriangleMesh invertedCopy(const cynsdf::TriangleMesh& src) {
    cynsdf::TriangleMesh m;
    appendMesh(m, src, {}, true);
    return m;
}

bool insideBox(cynsdf::Vec3 p, float h) {
    return std::fabs(p.x) < h && std::fabs(p.y) < h && std::fabs(p.z) < h;
}

// Number of wrong signs over an off-lattice n^3 grid covering [-extent, extent]^3.
uint32_t countWrongSigns(const cynsdf::MeshSdfEvaluator& eval, float extent,
                         const std::function<bool(cynsdf::Vec3)>& inside, uint32_t n = 40u) {
    uint32_t wrong = 0u;
    const float cell = 2.0f * extent / static_cast<float>(n);
    for (uint32_t i = 0; i < n * n * n; ++i) {
        const cynsdf::Vec3 p{-extent + cell * (static_cast<float>(i % n) + 0.37f),
                             -extent + cell * (static_cast<float>((i / n) % n) + 0.41f),
                             -extent + cell * (static_cast<float>(i / (n * n)) + 0.43f)};
        wrong += (eval.signedDistance(p) < 0.0f) != inside(p) ? 1u : 0u;
    }
    return wrong;
}

constexpr cynsdf::MeshSignMode kAllSignModes[] = {
    cynsdf::MeshSignMode::Auto, cynsdf::MeshSignMode::AngleWeightedPseudo, cynsdf::MeshSignMode::WindingNumber};

} // namespace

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

TEST_CASE("B1: a mesh whose triangles face inward gets the same signs as the outward one") {
    const auto inCube = [](cynsdf::Vec3 p) { return insideBox(p, 0.5f); };
    const cynsdf::TriangleMesh cube = cynsdf::makeUnitCubeMesh(0.5f);

    for (const auto mode : kAllSignModes) {
        CAPTURE(static_cast<int>(mode));
        for (const bool inverted : {false, true}) {
            CAPTURE(inverted);
            auto res = cynsdf::MeshSdfEvaluator::create(inverted ? invertedCopy(cube) : cube, mode);
            REQUIRE(res.ok());
            CHECK(res.value().isWatertightManifold());
            CHECK(res.value().reorientedTriangleCount() == (inverted ? 12u : 0u));
            CHECK(res.value().signedDistance({0.0f, 0.0f, 0.0f}) == doctest::Approx(-0.5f));
            CHECK(countWrongSigns(res.value(), 1.0f, inCube) == 0u);
        }
    }

    // One missing triangle: not watertight any more, but still clearly inside out.
    cynsdf::TriangleMesh holed = invertedCopy(cube);
    holed.indices.resize(holed.indices.size() - 3u);
    auto holedRes = cynsdf::MeshSdfEvaluator::create(std::move(holed));
    REQUIRE(holedRes.ok());
    CHECK_FALSE(holedRes.value().isWatertightManifold());
    CHECK(holedRes.value().signedDistance({-0.1f, 0.0f, 0.0f}) == doctest::Approx(-0.4f));

    // An open sheet has no inside: neither side is "inverted", the caller's orientation is kept.
    for (const bool inverted : {false, true}) {
        cynsdf::TriangleMesh sheet;
        sheet.vertices = {{-1, 0.0f, -1}, {1, 0.1f, -1}, {1, 0.0f, 1}, {-1, 0.1f, 1}, {0, 0.3f, 0}};
        sheet.indices = {0, 4, 1, 1, 4, 2, 2, 4, 3, 3, 4, 0};
        auto sheetRes = cynsdf::MeshSdfEvaluator::create(inverted ? invertedCopy(sheet) : sheet,
                                                         cynsdf::MeshSignMode::AngleWeightedPseudo);
        REQUIRE(sheetRes.ok());
        CHECK(sheetRes.value().reorientedTriangleCount() == 0u);
        CHECK((sheetRes.value().signedDistance({0.1f, 0.8f, 0.1f}) > 0.0f) == !inverted);
    }
}

TEST_CASE("B1: only the inverted parts of a multi-part mesh are turned over, cavities stay cavities") {
    const cynsdf::Vec3 left{-0.5f, 0.0f, 0.0f};
    const cynsdf::Vec3 right{0.5f, 0.0f, 0.0f};
    for (const auto mode : kAllSignModes) {
        CAPTURE(static_cast<int>(mode));

        // Two separate cubes, one of them inside out (the larger one, then the smaller one).
        for (const bool invertLarge : {false, true}) {
            CAPTURE(invertLarge);
            cynsdf::TriangleMesh m;
            appendMesh(m, cynsdf::makeUnitCubeMesh(0.35f), left, invertLarge);
            appendMesh(m, cynsdf::makeUnitCubeMesh(0.2f), right, !invertLarge);
            auto res = cynsdf::MeshSdfEvaluator::create(std::move(m), mode);
            REQUIRE(res.ok());
            CHECK(countWrongSigns(res.value(), 1.0f, [&](cynsdf::Vec3 p) {
                return insideBox(p - left, 0.35f) || insideBox(p - right, 0.2f);
            }) == 0u);
        }

        // Hollow cube: the inner shell faces its cavity on purpose. As given, then fully inverted,
        // then fully inverted next to a larger correct cube.
        const auto inShell = [](cynsdf::Vec3 p) { return insideBox(p, 0.3f) && !insideBox(p, 0.15f); };
        for (const bool inverted : {false, true}) {
            CAPTURE(inverted);
            cynsdf::TriangleMesh m;
            appendMesh(m, cynsdf::makeUnitCubeMesh(0.3f), {}, inverted);
            appendMesh(m, cynsdf::makeUnitCubeMesh(0.15f), {}, !inverted);
            auto res = cynsdf::MeshSdfEvaluator::create(m, mode);
            REQUIRE(res.ok());
            CHECK(countWrongSigns(res.value(), 0.6f, inShell) == 0u);

            const cynsdf::Vec3 far{1.0f, 0.0f, 0.0f};
            appendMesh(m, cynsdf::makeUnitCubeMesh(0.5f), far, false);
            auto pairRes = cynsdf::MeshSdfEvaluator::create(std::move(m), mode);
            REQUIRE(pairRes.ok());
            CHECK(countWrongSigns(pairRes.value(), 1.6f, [&](cynsdf::Vec3 p) {
                return inShell(p) || insideBox(p - far, 0.5f);
            }) == 0u);
        }
    }
}
