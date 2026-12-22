// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/core/mesh_sdf.hpp"

#include <doctest/doctest.h>

#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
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

// Same triangles, each one with its own three vertices (STL files, flat-shaded exports).
cynsdf::TriangleMesh unweldedCopy(const cynsdf::TriangleMesh& src) {
    cynsdf::TriangleMesh m;
    for (const uint32_t i : src.indices) {
        m.indices.push_back(static_cast<uint32_t>(m.vertices.size()));
        m.vertices.push_back(src.vertices[i]);
    }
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

TEST_CASE("B2: flat triangles closing T-junctions do not change any sign") {
    // Triangular prism along x with a sharp (30 degree) edge on the x axis. `mid` lies on that edge:
    // the lower face is split there, the upper face is not, and a flat triangle closes the gap.
    const float c30 = std::cos(0.5235988f), s30 = std::sin(0.5235988f);
    const auto makePrism = [&](float midX, cynsdf::Vec3 offset) {
        cynsdf::TriangleMesh m;
        m.vertices = {{-0.5f, 0, 0}, {0.5f, 0, 0}, {-0.5f, 0, 0.8f}, {0.5f, 0, 0.8f},
                      {-0.5f, 0.8f * s30, 0.8f * c30}, {0.5f, 0.8f * s30, 0.8f * c30}, {midX, 0, 0}};
        m.indices = {0, 6, 2, 6, 3, 2, 6, 1, 3,  // bottom (y = 0, facing -y), split at `mid`
                     0, 1, 6,                    // flat triangle
                     0, 4, 5, 0, 5, 1,           // slope
                     2, 3, 5, 2, 5, 4,           // back
                     0, 2, 4, 1, 5, 3};          // caps
        for (cynsdf::Vec3& v : m.vertices) {
            v = v + offset;
        }
        return m;
    };
    const auto inPrism = [&](cynsdf::Vec3 p) {
        // back face: plane through (0, 0, 0.8) and (0, 0.8 s30, 0.8 c30)
        const float backY = 0.8f * (1.0f - c30), backZ = 0.8f * s30;
        return std::fabs(p.x) < 0.5f && p.y > 0.0f && p.y * c30 < p.z * s30 &&
               p.y * backY + (p.z - 0.8f) * backZ < 0.0f;
    };

    for (const auto mode : kAllSignModes) {
        CAPTURE(static_cast<int>(mode));
        // On-lattice middle, then middles / offsets whose rounding leaves a sliver with a random normal
        for (const float midX : {0.0f, 0.1f, -0.3333333f}) {
            CAPTURE(midX);
            for (const cynsdf::Vec3 offset : {cynsdf::Vec3{}, cynsdf::Vec3{0.1f, 0.7f, -0.3f}}) {
                auto res = cynsdf::MeshSdfEvaluator::create(makePrism(midX, offset), mode);
                REQUIRE(res.ok());
                CHECK(res.value().isWatertightManifold());
                CHECK(res.value().flatTriangleCount() == 1u);
                CHECK(countWrongSigns(res.value(), 1.2f,
                                      [&](cynsdf::Vec3 p) { return inPrism(p - offset); }) == 0u);
            }
        }
    }

    // The case of the audit: cube with a flat triangle on the edge between -Y and -Z.
    cynsdf::TriangleMesh cube = cynsdf::makeUnitCubeMesh(0.5f);
    cube.vertices.push_back({0.0f, -0.5f, -0.5f});
    cube.indices[2] = 8u; // (0, 2, 1) -> (0, 2, 8) + (8, 2, 1), closed by the flat (0, 8, 1)
    cube.indices.insert(cube.indices.end(), {8, 2, 1, 0, 8, 1});
    for (const auto mode : kAllSignModes) {
        CAPTURE(static_cast<int>(mode));
        auto res = cynsdf::MeshSdfEvaluator::create(cube, mode);
        REQUIRE(res.ok());
        CHECK(countWrongSigns(res.value(), 1.0f, [](cynsdf::Vec3 p) { return insideBox(p, 0.5f); }) == 0u);
        // The flat triangle is never the reported one: its neighbours cover it.
        uint32_t tri = 0u;
        CHECK(res.value().unsignedDistance({0.1f, -0.7f, -0.7f}, nullptr, &tri) ==
              doctest::Approx(0.2f * std::sqrt(2.0f)));
        CHECK(tri != 13u);
    }
}

TEST_CASE("B2: a zero-thickness plate has no inside, a stray flat triangle still counts as geometry") {
    // Plate: the same square seen from both sides (closed, zero volume). Edge normals cancel out.
    cynsdf::TriangleMesh m = cynsdf::makeUnitCubeMesh(0.25f);
    const uint32_t base = static_cast<uint32_t>(m.vertices.size());
    m.vertices.insert(m.vertices.end(), {{0.5f, -0.2f, -0.2f}, {0.5f, 0.2f, -0.2f}, {0.5f, 0.2f, 0.2f}, {0.5f, -0.2f, 0.2f}});
    for (const uint32_t i : {0u, 1u, 2u, 0u, 2u, 3u, 0u, 3u, 1u, 1u, 3u, 2u}) { // two different diagonals
        m.indices.push_back(base + i);
    }
    CHECK(cynsdf::MeshSdfEvaluator::create(m).value().isWatertightManifold());
    // Stray wire: one flat triangle connected to nothing.
    m.vertices.insert(m.vertices.end(), {{-0.6f, 0, 0}, {-0.6f, 0.2f, 0}, {-0.6f, 0.4f, 0}});
    m.indices.insert(m.indices.end(), {base + 4u, base + 5u, base + 6u});

    for (const auto mode : kAllSignModes) {
        CAPTURE(static_cast<int>(mode));
        auto res = cynsdf::MeshSdfEvaluator::create(m, mode);
        REQUIRE(res.ok());
        const auto& eval = res.value();
        CHECK(countWrongSigns(eval, 0.8f, [](cynsdf::Vec3 p) { return insideBox(p, 0.25f); }) == 0u);
        CHECK(eval.signedDistance({0.5f, -0.4f, 0.1f}) == doctest::Approx(0.2f));  // below the plate's rim
        CHECK(eval.signedDistance({0.5f, 0.4f, 0.1f}) == doctest::Approx(0.2f));   // above it
        CHECK(eval.signedDistance({-0.7f, 0.2f, 0.0f}) == doctest::Approx(0.1f));  // next to the wire
    }

    // Surface samples never come from a flat triangle.
    cynsdf::TriangleMesh flatFirst = cynsdf::makeUnitCubeMesh(0.5f);
    flatFirst.vertices.push_back({0.0f, -0.5f, -0.5f});
    flatFirst.indices.insert(flatFirst.indices.begin(), {0, 8, 1});
    flatFirst.indices.insert(flatFirst.indices.end(), {0, 1, 8});
    auto res = cynsdf::MeshSdfEvaluator::create(std::move(flatFirst));
    REQUIRE(res.ok());
    cynnl::Rng rng(7ull);
    float shortest = 1.0f;
    for (uint32_t i = 0; i < 20000u; ++i) {
        cynsdf::Vec3 n{};
        (void)res.value().sampleSurfacePoint(rng, &n);
        shortest = std::min(shortest, cynsdf::length(n));
    }
    CHECK(shortest == doctest::Approx(1.0f));
}

TEST_CASE("O1: a mesh with unshared vertices is recognised as closed and gives the same field") {
    for (const auto& shared : {cynsdf::makeIcosphereMesh(0.5f, 3u), cynsdf::makeTorusMesh(), cynsdf::makeUnitCubeMesh()}) {
        const auto reference = cynsdf::MeshSdfEvaluator::create(shared).value();
        for (const bool inverted : {false, true}) {
            CAPTURE(inverted);
            const auto split = unweldedCopy(inverted ? invertedCopy(shared) : shared);
            const auto eval = cynsdf::MeshSdfEvaluator::create(split).value();
            CHECK(eval.isWatertightManifold());
            CHECK(eval.activeSignMode() == cynsdf::MeshSignMode::AngleWeightedPseudo);
            CHECK(eval.reorientedTriangleCount() == (inverted ? shared.triangleCount() : 0u));
            CHECK(eval.mesh().vertices.size() == split.vertices.size()); // the caller's mesh is kept as it is

            cynnl::Rng rng(97ull);
            uint32_t different = 0u;
            for (int i = 0; i < 20000; ++i) {
                const cynsdf::Vec3 p{rng.nextUniform(-1.0f, 1.0f), rng.nextUniform(-1.0f, 1.0f), rng.nextUniform(-1.0f, 1.0f)};
                different += std::fabs(eval.signedDistance(p) - reference.signedDistance(p)) > 1e-6f ? 1u : 0u;
            }
            CHECK(different == 0u);
        }
    }

    // 0 and -0 are the same position.
    auto cube = unweldedCopy(cynsdf::makeUnitCubeMesh(0.5f));
    for (size_t i = 0; i < cube.vertices.size(); ++i) {
        cube.vertices[i] = cube.vertices[i] + cynsdf::Vec3{0.5f};
        if (i % 2u == 0u && cube.vertices[i].x == 0.0f) cube.vertices[i].x = -0.0f;
    }
    CHECK(cynsdf::MeshSdfEvaluator::create(cube).value().isWatertightManifold());

    // Two cubes touching along an edge or a face stay two parts: only the inverted one is turned over.
    // (Unshared vertices and a common face: nothing tells which cube owns each of the two copies of
    // that face, so an inverted cube cannot be recognised there.)
    for (const float shift : {0.25f, 0.0f}) {
        for (const bool inverted : {false, true}) {
            CAPTURE(shift);
            CAPTURE(inverted);
            cynsdf::TriangleMesh cubes;
            appendMesh(cubes, cynsdf::makeUnitCubeMesh(0.25f), {-0.25f, -shift, 0.0f}, false);
            appendMesh(cubes, cynsdf::makeUnitCubeMesh(0.25f), {0.25f, shift, 0.0f}, inverted);
            auto inCubes = [shift](cynsdf::Vec3 p) {
                return insideBox(p + cynsdf::Vec3{0.25f, shift, 0.0f}, 0.25f) ||
                       insideBox(p - cynsdf::Vec3{0.25f, shift, 0.0f}, 0.25f);
            };
            const auto indexed = cynsdf::MeshSdfEvaluator::create(cubes).value();
            CHECK(indexed.reorientedTriangleCount() == (inverted ? 12u : 0u));
            CHECK(countWrongSigns(indexed, 0.8f, inCubes) == 0u);
            if (!inverted || shift > 0.0f) {
                const auto split = cynsdf::MeshSdfEvaluator::create(unweldedCopy(cubes)).value();
                CHECK(split.reorientedTriangleCount() == (inverted ? 12u : 0u));
                CHECK(countWrongSigns(split, 0.8f, inCubes) == 0u);
            }
        }
    }
}

TEST_CASE("O1: the sign by winding number is the one of the full sum, much faster") {
    // A sphere with a hole, plus an open sheet crossing it: every winding number between 0 and 2 occurs.
    auto mesh = cynsdf::makeIcosphereMesh(0.5f, 4u);
    std::vector<uint32_t> kept;
    for (size_t i = 0; i < mesh.indices.size(); i += 3u) {
        if (mesh.vertices[mesh.indices[i]].y < 0.3f) {
            kept.insert(kept.end(), mesh.indices.begin() + static_cast<std::ptrdiff_t>(i),
                        mesh.indices.begin() + static_cast<std::ptrdiff_t>(i + 3u));
        }
    }
    mesh.indices = kept;
    const uint32_t base = static_cast<uint32_t>(mesh.vertices.size());
    for (const cynsdf::Vec3 v : {cynsdf::Vec3{-0.7f, -0.7f, 0.1f}, cynsdf::Vec3{0.7f, -0.7f, 0.1f},
                                 cynsdf::Vec3{0.7f, 0.7f, 0.1f}, cynsdf::Vec3{-0.7f, 0.7f, 0.1f}}) {
        mesh.vertices.push_back(v);
    }
    for (const uint32_t i : {0u, 1u, 2u, 0u, 2u, 3u}) {
        mesh.indices.push_back(base + i);
    }
    const auto eval = cynsdf::MeshSdfEvaluator::create(mesh).value();
    REQUIRE(eval.activeSignMode() == cynsdf::MeshSignMode::WindingNumber);

    cynnl::Rng rng(11ull);
    std::vector<cynsdf::Vec3> points(20000u);
    for (auto& p : points) {
        p = {rng.nextUniform(-0.8f, 0.8f), rng.nextUniform(-0.8f, 0.8f), rng.nextUniform(-0.8f, 0.8f)};
    }
    using Clock = std::chrono::steady_clock;
    std::vector<uint8_t> inside(points.size()), exact(points.size());
    const auto t0 = Clock::now();
    for (size_t i = 0; i < points.size(); ++i) exact[i] = eval.windingNumber(points[i]) > 0.5f ? 1u : 0u;
    const auto t1 = Clock::now();
    for (size_t i = 0; i < points.size(); ++i) inside[i] = eval.signedDistance(points[i]) < 0.0f ? 1u : 0u;
    const auto t2 = Clock::now();

    uint32_t different = 0u;
    for (size_t i = 0; i < points.size(); ++i) different += inside[i] != exact[i] ? 1u : 0u;
    CHECK(different == 0u);
    const double fullSum = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(points.size());
    const double query = std::chrono::duration<double, std::micro>(t2 - t1).count() / static_cast<double>(points.size());
    MESSAGE("full winding sum " << fullSum << " us, signed distance " << query << " us");
    CHECK(query < 0.5 * fullSum); // about 10 times less in practice
}

TEST_CASE("B4: a mesh with wrong indices or vertices is refused") {
    const auto cube = cynsdf::makeUnitCubeMesh();
    REQUIRE(cynsdf::MeshSdfEvaluator::create(cube).ok());

    for (const uint32_t bad : {static_cast<uint32_t>(cube.vertices.size()), 1000000u, ~0u}) {
        CAPTURE(bad);
        auto mesh = cube;
        mesh.indices[17] = bad;
        const auto res = cynsdf::MeshSdfEvaluator::create(mesh);
        REQUIRE_FALSE(res.ok());
        CHECK(res.status().code == cynsdf::StatusCode::OutOfRange); // as in the .obj loader
    }
    for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        auto mesh = cube;
        mesh.vertices[3].y = bad;
        const auto res = cynsdf::MeshSdfEvaluator::create(mesh);
        REQUIRE_FALSE(res.ok());
        CHECK(res.status().code == cynsdf::StatusCode::InvalidArgument);
    }
    auto cut = cube;
    cut.indices.pop_back(); // last triangle incomplete
    REQUIRE_FALSE(cynsdf::MeshSdfEvaluator::create(cut).ok());
}
