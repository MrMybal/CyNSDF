// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsdf/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <string_view>
#include <vector>

namespace cynsdf {

// ---------------------------------------------------------------------------
// Minimalist Clean-Room MIT Wavefront .OBJ Triangle Mesh + Exact CPU BVH SDF
//
// Computes exact unsigned distance via a bounding-volume hierarchy over triangles,
// and exact interior/exterior sign via:
//   - Angle-weighted pseudonormals (Baerentzen & Aanaes 2005) on closed manifold
//     meshes in O(log T), OR
//   - Generalized solid-angle winding number (Van Oosterom & Strackee / Jacobson
//     et al.) as an exact robust method (also handles imperfect / non-manifold meshes).
//     Far triangles are grouped along the hierarchy, with an error bound: the sign is the one of
//     the full sum.
//
// Vertices at exactly the same position count as one, whatever their indices.
//
// Flat triangles (zero area up to rounding, e.g. closing a T-junction) have no normal: their
// neighbours cover them, and the features they touch take their sign from the winding number.
// ---------------------------------------------------------------------------
struct TriangleMesh {
    std::vector<Vec3> vertices;
    std::vector<uint32_t> indices; // 3 * triangleCount

    [[nodiscard]] uint32_t triangleCount() const noexcept {
        return static_cast<uint32_t>(indices.size() / 3u);
    }
    [[nodiscard]] bool empty() const noexcept { return vertices.empty() || indices.size() < 3u; }
    [[nodiscard]] Aabb computeBounds() const noexcept;
};

// Loads a Wavefront .obj mesh (supports v, f with v / v/vt / v//vn / v/vt/vn, negative indices, n-gon fan).
[[nodiscard]] Result<TriangleMesh> loadObjFromString(std::string_view objText);
[[nodiscard]] Result<TriangleMesh> loadObjFromFile(const std::filesystem::path& path);

// Built-in procedural test meshes (closed, watertight, outward-facing CCW triangles).
[[nodiscard]] TriangleMesh makeUnitCubeMesh(float halfExtent = 0.5f);
[[nodiscard]] TriangleMesh makeIcosphereMesh(float radius = 0.5f, uint32_t subdivisions = 2u);
[[nodiscard]] TriangleMesh makeTorusMesh(float majorRadius = 0.55f, float minorRadius = 0.2f,
                                         uint32_t majorSegs = 32u, uint32_t minorSegs = 16u);

enum class MeshSignMode : uint8_t {
    Auto = 0,               // Angle-weighted pseudonormal when watertight manifold, else WindingNumber
    AngleWeightedPseudo = 1,// O(log T) exact for watertight outward-oriented manifold meshes
    WindingNumber = 2       // Exact solid-angle winding number (> 0.5 inside, <= 0.5 outside)
};

class MeshSdfEvaluator {
public:
    MeshSdfEvaluator() = default;

    // Parts of the mesh that enclose a negative volume (all triangles facing inward, e.g. after a
    // left-handed conversion) are turned over first, whatever the sign mode: see
    // reorientedTriangleCount(). A shell nested in solid material faces inward on purpose (cavity)
    // and is kept. Open sheets enclose no volume and are never turned over.
    static Result<MeshSdfEvaluator> create(TriangleMesh mesh, MeshSignMode signMode = MeshSignMode::Auto);

    [[nodiscard]] bool valid() const noexcept { return !nodes_.empty(); }
    [[nodiscard]] bool isWatertightManifold() const noexcept { return watertightManifold_; }
    [[nodiscard]] MeshSignMode activeSignMode() const noexcept { return activeSignMode_; }
    [[nodiscard]] const Aabb& bounds() const noexcept { return bounds_; }
    // The input mesh: same vertices and triangle order, with the reoriented triangles turned over.
    [[nodiscard]] const TriangleMesh& mesh() const noexcept { return mesh_; }
    // Triangles turned over by create() because they faced inward (0 = the mesh was fine).
    [[nodiscard]] uint32_t reorientedTriangleCount() const noexcept { return reorientedTriangles_; }
    // Triangles without area, ignored for signs, normals and surface samples.
    [[nodiscard]] uint32_t flatTriangleCount() const noexcept { return flatTriangles_; }

    // Exact signed distance at world position p (negative inside, positive outside).
    [[nodiscard]] float signedDistance(Vec3 p) const noexcept;

    // Unsigned distance and closest point on mesh surface.
    [[nodiscard]] float unsignedDistance(Vec3 p, Vec3* outClosestPoint = nullptr,
                                         uint32_t* outTriIndex = nullptr) const noexcept;

    // Generalized solid-angle winding number (1.0 inside, 0.0 outside for watertight meshes).
    // Full sum over the triangles, O(T): signedDistance() only needs its sign and is much faster.
    [[nodiscard]] float windingNumber(Vec3 p) const noexcept;

    // Sample uniform random points directly on the mesh surface (weighted by triangle area).
    [[nodiscard]] Vec3 sampleSurfacePoint(cynnl::Rng& rng, Vec3* outNormal = nullptr) const noexcept;

private:
    struct BvhNode {
        Aabb bounds{};
        uint32_t leftOrFirst = 0; // left child index if count == 0, else first tri in triOrder_
        uint32_t rightChild = 0;  // right child index if count == 0
        uint32_t count = 0;       // 0 = internal node, >0 = leaf triangle count
    };

    // The triangles of a BVH node, seen from far away: what they add to a winding number.
    struct FarField {
        Vec3 centroid{};   // area-weighted
        Vec3 areaVector{}; // sum of area * normal
        float radius = 0.0f; // of the triangles around the centroid
        float moment = 0.0f; // bound of the integral of the distance to the centroid over the area
    };
    struct AreaMoments;

    struct TriData {
        Vec3 a, b, c;
        Vec3 faceNormal; // zero for a flat triangle; a zero edge / vertex normal = undefined
        Vec3 edgeNormalAB;
        Vec3 edgeNormalBC;
        Vec3 edgeNormalCA;
        uint32_t i0 = 0, i1 = 0, i2 = 0; // welded vertices
        bool zeroThickness = false; // belongs to a closed part without volume (two faces back to back)
    };

    // Connected parts of the mesh: triangles sharing vertices, or a border between them alone.
    struct MeshParts {
        std::vector<uint32_t> ofTriangle;
        std::vector<uint8_t> zeroThickness; // per part
    };

    MeshParts orientOutward(const std::vector<uint32_t>& welded);
    void buildBvh(const MeshParts& parts);
    uint32_t buildNode(uint32_t start, uint32_t count, AreaMoments& outMoments);
    void computePseudoNormals();
    [[nodiscard]] bool insideByWinding(Vec3 p) const noexcept; // windingNumber(p) > 0.5

    TriangleMesh mesh_;
    Aabb bounds_{};
    std::vector<TriData> tris_;
    std::vector<Vec3> vertexPseudoNormals_;
    std::vector<uint32_t> triOrder_; // triangles of the BVH (without the flat ones their part covers)
    std::vector<BvhNode> nodes_;
    std::vector<FarField> farFields_; // one per node
    std::vector<float> triAreaCdf_;
    uint32_t reorientedTriangles_ = 0;
    uint32_t flatTriangles_ = 0;
    bool watertightManifold_ = false;
    MeshSignMode activeSignMode_ = MeshSignMode::WindingNumber;
};

} // namespace cynsdf
