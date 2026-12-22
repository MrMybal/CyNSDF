// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/core/mesh_sdf.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <utility>

namespace cynsdf {

namespace {

constexpr float kPi = 3.14159265358979323846f;

enum class TriFeature : uint8_t {
    VertexA = 0,
    VertexB = 1,
    VertexC = 2,
    EdgeAB  = 3,
    EdgeBC  = 4,
    EdgeCA  = 5,
    Face    = 6
};

// Exact closest point on triangle (a, b, c) (Christer Ericson, Real-Time Collision Detection).
// Also returns the exact Voronoi feature for angle-weighted pseudonormal sign classification.
Vec3 closestPointOnTriangle(Vec3 p, Vec3 a, Vec3 b, Vec3 c, TriFeature& outFeature) noexcept {
    const Vec3 ab = b - a;
    const Vec3 ac = c - a;
    const Vec3 ap = p - a;
    const float d1 = dot(ab, ap);
    const float d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) {
        outFeature = TriFeature::VertexA;
        return a;
    }

    const Vec3 bp = p - b;
    const float d3 = dot(ab, bp);
    const float d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) {
        outFeature = TriFeature::VertexB;
        return b;
    }

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float v = d1 / (d1 - d3);
        outFeature = TriFeature::EdgeAB;
        return a + ab * v;
    }

    const Vec3 cp = p - c;
    const float d5 = dot(ab, cp);
    const float d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) {
        outFeature = TriFeature::VertexC;
        return c;
    }

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float w = d2 / (d2 - d6);
        outFeature = TriFeature::EdgeCA;
        return a + ac * w;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        outFeature = TriFeature::EdgeBC;
        return b + (c - b) * w;
    }

    const float denom = 1.0f / (va + vb + vc);
    const float v = vb * denom;
    const float w = vc * denom;
    outFeature = TriFeature::Face;
    return a + ab * v + ac * w;
}

float pointToAabbDistSq(Vec3 p, const Aabb& box) noexcept {
    const Vec3 q = maxVec(box.min - p, maxVec(p - box.max, Vec3{0.0f}));
    return dot(q, q);
}

// Solid angle of oriented triangle (a, b, c) seen from p (Van Oosterom & Strackee 1983).
double triangleSolidAngle(Vec3 p, Vec3 a, Vec3 b, Vec3 c) noexcept {
    const double ax = static_cast<double>(a.x) - p.x;
    const double ay = static_cast<double>(a.y) - p.y;
    const double az = static_cast<double>(a.z) - p.z;
    const double bx = static_cast<double>(b.x) - p.x;
    const double by = static_cast<double>(b.y) - p.y;
    const double bz = static_cast<double>(b.z) - p.z;
    const double cx = static_cast<double>(c.x) - p.x;
    const double cy = static_cast<double>(c.y) - p.y;
    const double cz = static_cast<double>(c.z) - p.z;

    const double la = std::sqrt(ax * ax + ay * ay + az * az);
    const double lb = std::sqrt(bx * bx + by * by + bz * bz);
    const double lc = std::sqrt(cx * cx + cy * cy + cz * cz);
    if (la < 1e-12 || lb < 1e-12 || lc < 1e-12) {
        return 0.0;
    }

    // det([a, b, c]) = a . (b x c)
    const double num = ax * (by * cz - bz * cy) +
                       ay * (bz * cx - bx * cz) +
                       az * (bx * cy - by * cx);
    const double ab = ax * bx + ay * by + az * bz;
    const double bc = bx * cx + by * cy + bz * cz;
    const double ca = cx * ax + cy * ay + cz * az;
    const double den = la * lb * lc + ab * lc + bc * la + ca * lb;
    return 2.0 * std::atan2(num, den);
}

uint64_t undirectedEdgeKey(uint32_t u, uint32_t v) noexcept {
    const uint32_t lo = std::min(u, v);
    const uint32_t hi = std::max(u, v);
    return (static_cast<uint64_t>(lo) << 32u) | static_cast<uint64_t>(hi);
}

struct Vec3d {
    double x = 0.0, y = 0.0, z = 0.0;
};
Vec3d operator-(Vec3d a, Vec3d b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3d toDouble(Vec3 v) noexcept { return {v.x, v.y, v.z}; }
double dot(Vec3d a, Vec3d b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3d cross(Vec3d a, Vec3d b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

// Volume enclosed by a set of oriented triangles, measured from `origin`: positive when they face
// outward. Without a closed surface it depends on the point it is measured from, by
// -dot(point - origin, areaVector) / 3.
struct SignedVolume {
    double volume = 0.0;
    Vec3d areaVector{};
    double area = 0.0;

    void add(Vec3d a, Vec3d b, Vec3d c) noexcept { // relative to origin
        const Vec3d n = cross(b - a, c - a);
        volume += dot(a, n) / 6.0;
        areaVector = {areaVector.x + 0.5 * n.x, areaVector.y + 0.5 * n.y, areaVector.z + 0.5 * n.z};
        area += 0.5 * std::sqrt(dot(n, n));
    }
    void add(const SignedVolume& o) noexcept {
        volume += o.volume;
        areaVector = {areaVector.x + o.areaVector.x, areaVector.y + o.areaVector.y, areaVector.z + o.areaVector.z};
        area += o.area;
    }

    // True when the volume is negative from every point of `box`: certainly inside out, even with
    // holes. An open sheet has both signs in its own box, so it never qualifies.
    [[nodiscard]] bool insideOut(const Aabb& box, Vec3d origin) const noexcept {
        const Vec3d c = toDouble(box.center()) - origin;
        const Vec3d h = toDouble(box.extent() * 0.5f);
        const double largest = volume - dot(c, areaVector) / 3.0 +
                               (h.x * std::fabs(areaVector.x) + h.y * std::fabs(areaVector.y) +
                                h.z * std::fabs(areaVector.z)) / 3.0;
        return largest < -1e-6 * area * std::sqrt(dot(h, h));
    }

    // Closed surface around nothing: two faces back to back.
    [[nodiscard]] bool zeroThickness(const Aabb& box) const noexcept {
        const double diagonal = static_cast<double>(length(box.extent()));
        return std::sqrt(dot(areaVector, areaVector)) <= 1e-6 * area && std::fabs(volume) <= 1e-6 * area * diagonal;
    }
};

// Unit normal, or zero for a flat triangle: one whose height is within the rounding error of its
// own coordinates, so that its direction would be noise.
Vec3 faceNormalOrZero(Vec3 a, Vec3 b, Vec3 c, double& outDoubleArea) noexcept {
    const Vec3d da = toDouble(a), db = toDouble(b), dc = toDouble(c);
    const Vec3d n = cross(db - da, dc - da);
    const double len = std::sqrt(dot(n, n));
    const double longestEdge = std::sqrt(std::max({dot(db - da, db - da), dot(dc - db, dc - db), dot(da - dc, da - dc)}));
    const Vec3 m = maxVec(absVec(a), maxVec(absVec(b), absVec(c)));
    const double rounding = 8.0 * static_cast<double>(std::numeric_limits<float>::epsilon()) *
                            static_cast<double>(std::max(m.x, std::max(m.y, m.z)));
    if (len <= longestEdge * rounding) {
        outDoubleArea = 0.0;
        return Vec3{0.0f};
    }
    outDoubleArea = len;
    return {static_cast<float>(n.x / len), static_cast<float>(n.y / len), static_cast<float>(n.z / len)};
}

// Unit direction of a sum of unit normals of total weight `weight`, or zero when they cancel out.
Vec3 directionOrZero(Vec3 sum, float weight) noexcept {
    const float len = length(sum);
    return (len > 1e-4f * weight) ? sum * (1.0f / len) : Vec3{0.0f};
}

uint32_t findRoot(std::vector<uint32_t>& parent, uint32_t v) noexcept {
    while (parent[v] != v) {
        parent[v] = parent[parent[v]];
        v = parent[v];
    }
    return v;
}

// For every vertex, the first one at the same position (0 and -0 are the same).
std::vector<uint32_t> weldVertices(const std::vector<Vec3>& vertices) {
    std::vector<uint32_t> order(vertices.size());
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t l, uint32_t r) {
        const Vec3 a = vertices[l], b = vertices[r];
        if (a.x != b.x) return a.x < b.x;
        if (a.y != b.y) return a.y < b.y;
        if (a.z != b.z) return a.z < b.z;
        return l < r;
    });
    std::vector<uint32_t> welded(vertices.size());
    for (size_t i = 0; i < order.size(); ++i) {
        const Vec3 v = vertices[order[i]];
        const uint32_t previous = (i > 0u) ? welded[order[i - 1u]] : order[i];
        const Vec3 u = vertices[previous];
        welded[order[i]] = (u.x == v.x && u.y == v.y && u.z == v.z) ? previous : order[i];
    }
    return welded;
}

} // namespace

Aabb TriangleMesh::computeBounds() const noexcept {
    if (vertices.empty()) {
        return {};
    }
    Aabb b{vertices[0], vertices[0]};
    for (const Vec3& v : vertices) {
        b.min = minVec(b.min, v);
        b.max = maxVec(b.max, v);
    }
    return b;
}

Result<TriangleMesh> loadObjFromString(std::string_view objText) {
    TriangleMesh mesh;
    size_t pos = 0;
    const size_t len = objText.size();

    while (pos < len) {
        size_t lineEnd = objText.find('\n', pos);
        if (lineEnd == std::string_view::npos) {
            lineEnd = len;
        }
        std::string_view line = objText.substr(pos, lineEnd - pos);
        pos = lineEnd + 1;

        // Trim leading whitespace and trailing \r
        while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) {
            line.remove_prefix(1);
        }
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
            line.remove_suffix(1);
        }
        if (line.empty() || line.front() == '#') {
            continue;
        }

        if (line.size() >= 2 && line[0] == 'v' && (line[1] == ' ' || line[1] == '\t')) {
            std::istringstream iss(std::string(line.substr(2)));
            Vec3 v{};
            if (!(iss >> v.x >> v.y >> v.z)) {
                return Status::error(StatusCode::InvalidFormat, "Malformed vertex line in .obj");
            }
            if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
                return Status::error(StatusCode::InvalidFormat, "Non-finite vertex in .obj");
            }
            mesh.vertices.push_back(v);
        } else if (line.size() >= 2 && line[0] == 'f' && (line[1] == ' ' || line[1] == '\t')) {
            std::istringstream iss(std::string(line.substr(2)));
            std::vector<uint32_t> faceVerts;
            std::string tok;
            while (iss >> tok) {
                const size_t slash = tok.find('/');
                const std::string idxStr = (slash == std::string::npos) ? tok : tok.substr(0, slash);
                if (idxStr.empty()) {
                    return Status::error(StatusCode::InvalidFormat, "Empty face vertex index in .obj");
                }
                char* endPtr = nullptr;
                const long rawIdx = std::strtol(idxStr.c_str(), &endPtr, 10);
                if (endPtr == idxStr.c_str() || *endPtr != '\0' || rawIdx == 0) {
                    return Status::error(StatusCode::InvalidFormat, "Invalid face index in .obj: " + tok);
                }
                int64_t resolved = (rawIdx > 0) ? (rawIdx - 1)
                                                : (static_cast<int64_t>(mesh.vertices.size()) + rawIdx);
                if (resolved < 0 || static_cast<size_t>(resolved) >= mesh.vertices.size()) {
                    return Status::error(StatusCode::OutOfRange, "Face vertex index out of range in .obj");
                }
                faceVerts.push_back(static_cast<uint32_t>(resolved));
            }
            if (faceVerts.size() < 3u) {
                return Status::error(StatusCode::InvalidFormat, "Face with fewer than 3 vertices in .obj");
            }
            // Fan triangulation for convex/general polygons
            for (size_t i = 1; i + 1 < faceVerts.size(); ++i) {
                mesh.indices.push_back(faceVerts[0]);
                mesh.indices.push_back(faceVerts[i]);
                mesh.indices.push_back(faceVerts[i + 1]);
            }
        }
    }

    if (mesh.empty()) {
        return Status::error(StatusCode::InvalidFormat, ".obj contains no triangles");
    }
    return mesh;
}

Result<TriangleMesh> loadObjFromFile(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::error(StatusCode::IoError, "Cannot open .obj file: " + path.string());
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return loadObjFromString(oss.str());
}

TriangleMesh makeUnitCubeMesh(float h) {
    TriangleMesh m;
    m.vertices = {
        {-h, -h, -h}, { h, -h, -h}, { h,  h, -h}, {-h,  h, -h},
        {-h, -h,  h}, { h, -h,  h}, { h,  h,  h}, {-h,  h,  h}
    };
    // Outward-facing CCW triangles
    m.indices = {
        // -Z
        0, 2, 1, 0, 3, 2,
        // +Z
        4, 5, 6, 4, 6, 7,
        // -Y
        0, 1, 5, 0, 5, 4,
        // +Y
        3, 7, 6, 3, 6, 2,
        // -X
        0, 4, 7, 0, 7, 3,
        // +X
        1, 2, 6, 1, 6, 5
    };
    return m;
}

TriangleMesh makeIcosphereMesh(float radius, uint32_t subdivisions) {
    const float t = (1.0f + std::sqrt(5.0f)) * 0.5f;
    TriangleMesh m;
    auto addNormVert = [&](Vec3 v) { m.vertices.push_back(normalize(v) * radius); };

    addNormVert({-1,  t, 0}); addNormVert({ 1,  t, 0}); addNormVert({-1, -t, 0}); addNormVert({ 1, -t, 0});
    addNormVert({ 0, -1, t}); addNormVert({ 0,  1, t}); addNormVert({ 0, -1,-t}); addNormVert({ 0,  1,-t});
    addNormVert({ t,  0,-1}); addNormVert({ t,  0, 1}); addNormVert({-t,  0,-1}); addNormVert({-t,  0, 1});

    m.indices = {
        0, 11, 5,  0, 5, 1,   0, 1, 7,   0, 7, 10,  0, 10, 11,
        1, 5, 9,   5, 11, 4,  11, 10, 2, 10, 7, 6,  7, 1, 8,
        3, 9, 4,   3, 4, 2,   3, 2, 6,   3, 6, 8,   3, 8, 9,
        4, 9, 5,   2, 4, 11,  6, 2, 10,  8, 6, 7,   9, 8, 1
    };

    for (uint32_t s = 0; s < subdivisions; ++s) {
        std::map<uint64_t, uint32_t> midpointCache;
        auto midpoint = [&](uint32_t a, uint32_t b) -> uint32_t {
            const uint64_t key = undirectedEdgeKey(a, b);
            auto it = midpointCache.find(key);
            if (it != midpointCache.end()) {
                return it->second;
            }
            const uint32_t idx = static_cast<uint32_t>(m.vertices.size());
            m.vertices.push_back(normalize((m.vertices[a] + m.vertices[b]) * 0.5f) * radius);
            midpointCache.emplace(key, idx);
            return idx;
        };

        std::vector<uint32_t> next;
        next.reserve(m.indices.size() * 4u);
        for (size_t i = 0; i < m.indices.size(); i += 3u) {
            const uint32_t a = m.indices[i];
            const uint32_t b = m.indices[i + 1];
            const uint32_t c = m.indices[i + 2];
            const uint32_t ab = midpoint(a, b);
            const uint32_t bc = midpoint(b, c);
            const uint32_t ca = midpoint(c, a);
            next.insert(next.end(), {a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca});
        }
        m.indices = std::move(next);
    }
    return m;
}

TriangleMesh makeTorusMesh(float majorRadius, float minorRadius, uint32_t majorSegs, uint32_t minorSegs) {
    TriangleMesh m;
    majorSegs = std::max(majorSegs, 8u);
    minorSegs = std::max(minorSegs, 6u);

    m.vertices.reserve(static_cast<size_t>(majorSegs) * minorSegs);
    for (uint32_t i = 0; i < majorSegs; ++i) {
        const float u = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(majorSegs);
        const float cu = std::cos(u), su = std::sin(u);
        for (uint32_t j = 0; j < minorSegs; ++j) {
            const float v = 2.0f * kPi * static_cast<float>(j) / static_cast<float>(minorSegs);
            const float cv = std::cos(v), sv = std::sin(v);
            const float r = majorRadius + minorRadius * cv;
            m.vertices.push_back({r * cu, minorRadius * sv, r * su});
        }
    }

    m.indices.reserve(static_cast<size_t>(majorSegs) * minorSegs * 6u);
    for (uint32_t i = 0; i < majorSegs; ++i) {
        const uint32_t iNext = (i + 1u) % majorSegs;
        for (uint32_t j = 0; j < minorSegs; ++j) {
            const uint32_t jNext = (j + 1u) % minorSegs;
            const uint32_t a = i * minorSegs + j;
            const uint32_t b = iNext * minorSegs + j;
            const uint32_t c = iNext * minorSegs + jNext;
            const uint32_t d = i * minorSegs + jNext;
            // Outward CCW (note u goes around +Y from +X to +Z, so (dP/dv x dP/du) points outward)
            m.indices.insert(m.indices.end(), {a, d, c, a, c, b});
        }
    }
    return m;
}

Result<MeshSdfEvaluator> MeshSdfEvaluator::create(TriangleMesh mesh, MeshSignMode signMode) {
    if (mesh.empty()) {
        return Status::error(StatusCode::InvalidArgument, "MeshSdfEvaluator: empty mesh");
    }
    if (mesh.indices.size() % 3u != 0u) {
        return Status::error(StatusCode::InvalidArgument, "MeshSdfEvaluator: index count is not a multiple of 3");
    }
    for (const uint32_t i : mesh.indices) {
        if (i >= mesh.vertices.size()) {
            return Status::error(StatusCode::OutOfRange, "MeshSdfEvaluator: vertex index out of range");
        }
    }
    for (const Vec3& v : mesh.vertices) {
        if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
            return Status::error(StatusCode::InvalidArgument, "MeshSdfEvaluator: non-finite vertex");
        }
    }

    MeshSdfEvaluator eval;
    eval.mesh_ = std::move(mesh);
    eval.bounds_ = eval.mesh_.computeBounds();
    if (!eval.bounds_.valid()) {
        return Status::error(StatusCode::InvalidArgument, "MeshSdfEvaluator: degenerate mesh bounds");
    }

    const std::vector<uint32_t> welded = weldVertices(eval.mesh_.vertices);
    const MeshParts parts = eval.orientOutward(welded);

    const uint32_t triCount = eval.mesh_.triangleCount();
    eval.tris_.resize(triCount);
    eval.triAreaCdf_.resize(triCount);
    double totalArea = 0.0;

    for (uint32_t t = 0; t < triCount; ++t) {
        const uint32_t i0 = eval.mesh_.indices[3u * t + 0u];
        const uint32_t i1 = eval.mesh_.indices[3u * t + 1u];
        const uint32_t i2 = eval.mesh_.indices[3u * t + 2u];
        const Vec3 a = eval.mesh_.vertices[i0];
        const Vec3 b = eval.mesh_.vertices[i1];
        const Vec3 c = eval.mesh_.vertices[i2];
        double doubleArea = 0.0;
        const Vec3 fn = faceNormalOrZero(a, b, c, doubleArea);
        eval.tris_[t] = {a, b, c, fn, fn, fn, fn, welded[i0], welded[i1], welded[i2],
                         parts.zeroThickness[parts.ofTriangle[t]] != 0u};
        eval.flatTriangles_ += (doubleArea == 0.0) ? 1u : 0u;
        totalArea += 0.5 * doubleArea;
        eval.triAreaCdf_[t] = static_cast<float>(totalArea);
    }
    if (totalArea > 0.0) {
        const float invTotal = static_cast<float>(1.0 / totalArea);
        const float last = eval.triAreaCdf_.back();
        for (float& v : eval.triAreaCdf_) {
            v = (v == last) ? 1.0f : v * invTotal; // flat triangles at the end keep an empty range
        }
    }

    eval.computePseudoNormals();
    eval.buildBvh(parts);

    if (signMode == MeshSignMode::Auto) {
        eval.activeSignMode_ = eval.watertightManifold_ ? MeshSignMode::AngleWeightedPseudo
                                                        : MeshSignMode::WindingNumber;
    } else {
        eval.activeSignMode_ = signMode;
    }
    return eval;
}

MeshSdfEvaluator::MeshParts MeshSdfEvaluator::orientOutward(const std::vector<uint32_t>& welded) {
    const uint32_t triCount = mesh_.triangleCount();
    const Vec3d origin = toDouble(bounds_.center());

    // 1. Connected parts of the mesh. Triangles with separate copies of their vertices are connected
    //    through the edges only two of them use: objects that merely touch each other stay apart.
    std::vector<uint32_t> parent(mesh_.vertices.size());
    std::iota(parent.begin(), parent.end(), 0u);
    auto connect = [&](uint32_t u, uint32_t v) { parent[findRoot(parent, v)] = findRoot(parent, u); };
    struct EdgeUse {
        uint64_t key;
        uint32_t vertex; // start of the edge in the triangle
        bool forward;    // from the lower to the higher welded vertex
    };
    std::vector<EdgeUse> edges;
    edges.reserve(mesh_.indices.size());
    for (uint32_t t = 0; t < triCount; ++t) {
        for (uint32_t k = 0; k < 3u; ++k) {
            const uint32_t i = mesh_.indices[3u * t + k];
            const uint32_t next = mesh_.indices[3u * t + (k + 1u) % 3u];
            connect(i, next);
            if (welded[i] != welded[next]) {
                edges.push_back({undirectedEdgeKey(welded[i], welded[next]), i, welded[i] < welded[next]});
            }
        }
    }
    std::sort(edges.begin(), edges.end(), [](const EdgeUse& l, const EdgeUse& r) {
        return (l.key != r.key) ? l.key < r.key : l.vertex < r.vertex;
    });
    std::vector<uint32_t> openVertices; // on an edge that does not join two triangles facing the same way
    for (size_t first = 0, last = 0; first < edges.size(); first = last) {
        while (last < edges.size() && edges[last].key == edges[first].key) ++last;
        if (last - first == 2u) {
            connect(edges[first].vertex, edges[first + 1u].vertex);
        }
        if (last - first != 2u || edges[first].forward == edges[first + 1u].forward) {
            for (size_t e = first; e < last; ++e) openVertices.push_back(edges[e].vertex);
        }
    }

    struct Part {
        SignedVolume volume;
        Aabb bounds{};
        Vec3 extremeVertex{}; // largest x
        bool closed = true;   // adds nothing to the winding number outside its bounds
        bool turned = false;
    };
    std::vector<Part> parts;
    std::vector<uint32_t> partOfRoot(parent.size(), ~0u);
    std::vector<uint32_t> triPart(triCount);
    SignedVolume total;
    for (uint32_t t = 0; t < triCount; ++t) {
        uint32_t& part = partOfRoot[findRoot(parent, mesh_.indices[3u * t])];
        const Vec3 first = mesh_.vertices[mesh_.indices[3u * t]];
        if (part == ~0u) {
            part = static_cast<uint32_t>(parts.size());
            parts.push_back({{}, {first, first}, first});
        }
        triPart[t] = part;
        Part& p = parts[part];
        Vec3d corner[3];
        for (uint32_t k = 0; k < 3u; ++k) {
            const Vec3 v = mesh_.vertices[mesh_.indices[3u * t + k]];
            corner[k] = toDouble(v) - origin;
            p.bounds.min = minVec(p.bounds.min, v);
            p.bounds.max = maxVec(p.bounds.max, v);
            if (v.x > p.extremeVertex.x) p.extremeVertex = v;
        }
        p.volume.add(corner[0], corner[1], corner[2]);
    }
    for (const Part& p : parts) {
        total.add(p.volume);
    }
    for (const uint32_t v : openVertices) {
        parts[partOfRoot[findRoot(parent, v)]].closed = false;
    }

    auto turnOver = [&](auto&& isTurned) {
        for (uint32_t t = 0; t < triCount; ++t) {
            if (isTurned(triPart[t])) {
                std::swap(mesh_.indices[3u * t + 1u], mesh_.indices[3u * t + 2u]);
            }
        }
        for (uint32_t i = 0; i < parts.size(); ++i) {
            if (isTurned(i)) {
                SignedVolume& v = parts[i].volume;
                v.volume = -v.volume;
                v.areaVector = Vec3d{} - v.areaVector;
                parts[i].turned = !parts[i].turned;
            }
        }
    };
    std::vector<uint8_t> counts(parts.size());
    auto winding = [&](Vec3 p, uint32_t onlyPart) {
        for (uint32_t i = 0; i < parts.size(); ++i) {
            counts[i] = (onlyPart == ~0u || onlyPart == i) &&
                        !(parts[i].closed && parts[i].bounds.distanceOutside(p) > 0.0f) ? 1u : 0u;
        }
        double omega = 0.0;
        for (uint32_t t = 0; t < triCount; ++t) {
            if (counts[triPart[t]] != 0u) {
                omega += triangleSolidAngle(p, mesh_.vertices[mesh_.indices[3u * t]],
                                            mesh_.vertices[mesh_.indices[3u * t + 1u]],
                                            mesh_.vertices[mesh_.indices[3u * t + 2u]]);
            }
        }
        return omega / (4.0 * static_cast<double>(kPi));
    };

    // 2. The whole mesh is inside out
    if (total.insideOut(bounds_, origin)) {
        turnOver([](uint32_t) { return true; });
    }

    // 3. Some parts still are. Just outside such a part, the winding number tells what surrounds
    //    it: solid material (1, a cavity: right as it is), nothing (0: turn it over, with the parts
    //    it contains), or another inverted part (-1: turned over along with that one).
    for (uint32_t i = 0; parts.size() > 1u && i < parts.size(); ++i) {
        const Part& part = parts[i];
        if (!part.volume.insideOut(part.bounds, origin)) {
            continue;
        }
        Vec3 outside = part.extremeVertex;
        outside.x += 1e-5f * length(part.bounds.extent()) + 5e-7f * std::fabs(outside.x);
        if (std::fabs(winding(outside, ~0u)) > 0.5) {
            continue;
        }
        std::vector<uint8_t> turned(parts.size(), 0u);
        for (uint32_t j = 0; j < parts.size(); ++j) {
            turned[j] = (j == i || (part.bounds.distanceOutside(parts[j].bounds.min) == 0.0f &&
                                    part.bounds.distanceOutside(parts[j].bounds.max) == 0.0f &&
                                    std::fabs(winding(parts[j].extremeVertex, i)) > 0.5)) ? 1u : 0u;
        }
        turnOver([&](uint32_t j) { return turned[j] != 0u; });
    }

    for (uint32_t t = 0; t < triCount; ++t) {
        reorientedTriangles_ += parts[triPart[t]].turned ? 1u : 0u;
    }
    MeshParts out{std::move(triPart), std::vector<uint8_t>(parts.size())};
    for (size_t i = 0; i < parts.size(); ++i) {
        out.zeroThickness[i] = parts[i].volume.zeroThickness(parts[i].bounds) ? 1u : 0u;
    }
    return out;
}

void MeshSdfEvaluator::computePseudoNormals() {
    const size_t vertCount = mesh_.vertices.size();
    vertexPseudoNormals_.assign(vertCount, Vec3{0.0f});
    std::vector<float> vertexAngle(vertCount, 0.0f);

    struct EdgeAcc {
        Vec3 normalSum{0.0f};
        uint32_t count = 0;
        bool touchesFlat = false;
        int32_t orientationBalance = 0; // +1 for (u<v), -1 for (u>v); 0 for consistent manifold pair
    };
    std::map<uint64_t, EdgeAcc> edgeMap;

    auto addEdge = [&](uint32_t u, uint32_t v, Vec3 faceN) {
        auto& acc = edgeMap[undirectedEdgeKey(u, v)];
        acc.normalSum = acc.normalSum + faceN;
        acc.count += 1u;
        acc.touchesFlat = acc.touchesFlat || lengthSq(faceN) == 0.0f;
        acc.orientationBalance += (u < v) ? 1 : -1;
    };

    // Two corners at the same place: only a segment, which leaves its neighbours joined as they are.
    auto collapsed = [](const TriData& t) { return t.i0 == t.i1 || t.i1 == t.i2 || t.i2 == t.i0; };

    for (const auto& t : tris_) {
        if (collapsed(t)) {
            continue;
        }
        const Vec3 ab = normalize(t.b - t.a);
        const Vec3 ac = normalize(t.c - t.a);
        const Vec3 ba = -ab;
        const Vec3 bc = normalize(t.c - t.b);
        const Vec3 ca = -ac;
        const Vec3 cb = -bc;

        const float angA = std::acos(std::clamp(dot(ab, ac), -1.0f, 1.0f));
        const float angB = std::acos(std::clamp(dot(ba, bc), -1.0f, 1.0f));
        const float angC = std::acos(std::clamp(dot(ca, cb), -1.0f, 1.0f));

        vertexPseudoNormals_[t.i0] = vertexPseudoNormals_[t.i0] + t.faceNormal * angA;
        vertexPseudoNormals_[t.i1] = vertexPseudoNormals_[t.i1] + t.faceNormal * angB;
        vertexPseudoNormals_[t.i2] = vertexPseudoNormals_[t.i2] + t.faceNormal * angC;

        vertexAngle[t.i0] += angA;
        vertexAngle[t.i1] += angB;
        vertexAngle[t.i2] += angC;

        addEdge(t.i0, t.i1, t.faceNormal);
        addEdge(t.i1, t.i2, t.faceNormal);
        addEdge(t.i2, t.i0, t.faceNormal);
    }

    for (size_t i = 0; i < vertCount; ++i) {
        vertexPseudoNormals_[i] = directionOrZero(vertexPseudoNormals_[i], vertexAngle[i]);
    }
    // A flat triangle hides the normal of the surface on its other side: the sums are incomplete.
    for (const auto& t : tris_) {
        if (lengthSq(t.faceNormal) == 0.0f && !collapsed(t)) {
            vertexPseudoNormals_[t.i0] = vertexPseudoNormals_[t.i1] = vertexPseudoNormals_[t.i2] = Vec3{0.0f};
        }
    }

    watertightManifold_ = !edgeMap.empty();
    for (const auto& [k, acc] : edgeMap) {
        if (acc.count != 2u || acc.orientationBalance != 0) {
            watertightManifold_ = false;
            break;
        }
    }

    auto edgeNormal = [&](uint32_t u, uint32_t v) {
        const auto it = edgeMap.find(undirectedEdgeKey(u, v));
        if (it == edgeMap.end()) return Vec3{0.0f};
        const EdgeAcc& acc = it->second;
        return acc.touchesFlat ? Vec3{0.0f} : directionOrZero(acc.normalSum, static_cast<float>(acc.count));
    };
    for (auto& t : tris_) {
        t.edgeNormalAB = edgeNormal(t.i0, t.i1);
        t.edgeNormalBC = edgeNormal(t.i1, t.i2);
        t.edgeNormalCA = edgeNormal(t.i2, t.i0);
    }
}

struct MeshSdfEvaluator::AreaMoments {
    double area = 0.0;
    Vec3d centroid{};
    Vec3d areaVector{};
    double second = 0.0; // integral of the squared distance to the centroid

    void add(const AreaMoments& o) noexcept {
        const double sum = area + o.area;
        if (sum <= 0.0) {
            centroid = o.centroid;
            return;
        }
        const Vec3d apart = o.centroid - centroid;
        const double w = o.area / sum;
        second += o.second + area * w * dot(apart, apart);
        centroid = {centroid.x + w * apart.x, centroid.y + w * apart.y, centroid.z + w * apart.z};
        areaVector = {areaVector.x + o.areaVector.x, areaVector.y + o.areaVector.y, areaVector.z + o.areaVector.z};
        area = sum;
    }
};

void MeshSdfEvaluator::buildBvh(const MeshParts& parts) {
    // A flat triangle lies on the edges of the part it belongs to: leave it out, unless the part
    // has nothing else (a stray wire).
    std::vector<uint8_t> partHasArea(parts.zeroThickness.size(), 0u);
    for (size_t t = 0; t < tris_.size(); ++t) {
        partHasArea[parts.ofTriangle[t]] |= (lengthSq(tris_[t].faceNormal) > 0.0f) ? 1u : 0u;
    }
    triOrder_.clear();
    triOrder_.reserve(tris_.size());
    for (uint32_t t = 0; t < tris_.size(); ++t) {
        if (lengthSq(tris_[t].faceNormal) > 0.0f || partHasArea[parts.ofTriangle[t]] == 0u) {
            triOrder_.push_back(t);
        }
    }
    const uint32_t triCount = static_cast<uint32_t>(triOrder_.size());
    nodes_.clear();
    nodes_.reserve(triCount * 2u);
    farFields_.clear();
    farFields_.reserve(triCount * 2u);
    AreaMoments moments;
    buildNode(0u, triCount, moments);
}

uint32_t MeshSdfEvaluator::buildNode(uint32_t start, uint32_t count, AreaMoments& outMoments) {
    const uint32_t nodeIdx = static_cast<uint32_t>(nodes_.size());
    nodes_.push_back({});
    farFields_.push_back({});
    outMoments = {};
    auto storeFarField = [&]() {
        FarField& far = farFields_[nodeIdx];
        far.centroid = {static_cast<float>(outMoments.centroid.x), static_cast<float>(outMoments.centroid.y),
                        static_cast<float>(outMoments.centroid.z)};
        far.areaVector = {static_cast<float>(outMoments.areaVector.x), static_cast<float>(outMoments.areaVector.y),
                          static_cast<float>(outMoments.areaVector.z)};
        for (uint32_t i = 0; i < count; ++i) {
            const auto& t = tris_[triOrder_[start + i]];
            far.radius = std::max(far.radius, std::max(length(t.a - far.centroid),
                                                       std::max(length(t.b - far.centroid), length(t.c - far.centroid))));
        }
        far.moment = static_cast<float>(std::sqrt(outMoments.area * outMoments.second)); // Cauchy-Schwarz
    };

    Aabb box{tris_[triOrder_[start]].a, tris_[triOrder_[start]].a};
    Aabb centroidBox{
        (tris_[triOrder_[start]].a + tris_[triOrder_[start]].b + tris_[triOrder_[start]].c) * (1.0f / 3.0f),
        (tris_[triOrder_[start]].a + tris_[triOrder_[start]].b + tris_[triOrder_[start]].c) * (1.0f / 3.0f)
    };
    for (uint32_t i = 0; i < count; ++i) {
        const auto& t = tris_[triOrder_[start + i]];
        box.min = minVec(box.min, minVec(t.a, minVec(t.b, t.c)));
        box.max = maxVec(box.max, maxVec(t.a, maxVec(t.b, t.c)));
        const Vec3 cen = (t.a + t.b + t.c) * (1.0f / 3.0f);
        centroidBox.min = minVec(centroidBox.min, cen);
        centroidBox.max = maxVec(centroidBox.max, cen);
    }

    nodes_[nodeIdx].bounds = box;
    constexpr uint32_t kLeafSize = 4u;
    if (count <= kLeafSize) {
        nodes_[nodeIdx].leftOrFirst = start;
        nodes_[nodeIdx].count = count;
        for (uint32_t i = 0; i < count; ++i) {
            const auto& t = tris_[triOrder_[start + i]];
            const Vec3d a = toDouble(t.a), b = toDouble(t.b), c = toDouble(t.c);
            const Vec3d n = cross(b - a, c - a);
            AreaMoments m;
            m.area = 0.5 * std::sqrt(dot(n, n));
            m.areaVector = {0.5 * n.x, 0.5 * n.y, 0.5 * n.z};
            m.centroid = {(a.x + b.x + c.x) / 3.0, (a.y + b.y + c.y) / 3.0, (a.z + b.z + c.z) / 3.0};
            m.second = m.area / 12.0 * (dot(a - m.centroid, a - m.centroid) + dot(b - m.centroid, b - m.centroid) +
                                        dot(c - m.centroid, c - m.centroid));
            outMoments.add(m);
        }
        storeFarField();
        return nodeIdx;
    }

    const Vec3 ext = centroidBox.extent();
    uint32_t axis = 0u;
    if (ext.y > ext.x && ext.y >= ext.z) axis = 1u;
    else if (ext.z > ext.x && ext.z > ext.y) axis = 2u;

    const uint32_t mid = start + count / 2u;
    std::nth_element(triOrder_.begin() + start, triOrder_.begin() + mid, triOrder_.begin() + start + count,
                     [&](uint32_t lhs, uint32_t rhs) {
                         const auto& tl = tris_[lhs];
                         const auto& tr = tris_[rhs];
                         const float cl = (tl.a[axis] + tl.b[axis] + tl.c[axis]);
                         const float cr = (tr.a[axis] + tr.b[axis] + tr.c[axis]);
                         return cl < cr;
                     });

    AreaMoments right;
    const uint32_t leftIdx = buildNode(start, mid - start, outMoments);
    const uint32_t rightIdx = buildNode(mid, start + count - mid, right);
    outMoments.add(right);
    storeFarField();
    nodes_[nodeIdx].leftOrFirst = leftIdx;
    nodes_[nodeIdx].rightChild = rightIdx;
    nodes_[nodeIdx].count = 0u;
    return nodeIdx;
}

float MeshSdfEvaluator::unsignedDistance(Vec3 p, Vec3* outClosestPoint, uint32_t* outTriIndex) const noexcept {
    if (nodes_.empty()) {
        return 0.0f;
    }
    float bestDistSq = std::numeric_limits<float>::max();
    Vec3 bestClosest{};
    uint32_t bestTri = 0u;

    uint32_t stack[64];
    uint32_t sp = 0u;
    stack[sp++] = 0u;

    while (sp > 0u) {
        const BvhNode& node = nodes_[stack[--sp]];
        if (pointToAabbDistSq(p, node.bounds) > bestDistSq) {
            continue;
        }
        if (node.count > 0u) {
            for (uint32_t i = 0; i < node.count; ++i) {
                const uint32_t triIdx = triOrder_[node.leftOrFirst + i];
                const TriData& t = tris_[triIdx];
                TriFeature feat{};
                const Vec3 cp = closestPointOnTriangle(p, t.a, t.b, t.c, feat);
                const float d2 = lengthSq(p - cp);
                if (d2 < bestDistSq) {
                    bestDistSq = d2;
                    bestClosest = cp;
                    bestTri = triIdx;
                }
            }
        } else {
            const uint32_t left = node.leftOrFirst;
            const uint32_t right = node.rightChild;
            const float dl = pointToAabbDistSq(p, nodes_[left].bounds);
            const float dr = pointToAabbDistSq(p, nodes_[right].bounds);
            // Push farther child first so nearer child is popped first
            if (dl < dr) {
                if (dr < bestDistSq) stack[sp++] = right;
                if (dl < bestDistSq) stack[sp++] = left;
            } else {
                if (dl < bestDistSq) stack[sp++] = left;
                if (dr < bestDistSq) stack[sp++] = right;
            }
        }
    }

    if (outClosestPoint) *outClosestPoint = bestClosest;
    if (outTriIndex) *outTriIndex = bestTri;
    return std::sqrt(bestDistSq);
}

float MeshSdfEvaluator::windingNumber(Vec3 p) const noexcept {
    double sumOmega = 0.0;
    for (const auto& t : tris_) {
        sumOmega += triangleSolidAngle(p, t.a, t.b, t.c);
    }
    return static_cast<float>(sumOmega / (4.0 * static_cast<double>(kPi)));
}

bool MeshSdfEvaluator::insideByWinding(Vec3 p) const noexcept {
    // A group of triangles at distance D adds dot(areaVector, centroid - p) / D^3. Over the group,
    // the exact integrand moves away from it by at most 2 * |x - centroid| / nearest^3, which bounds
    // the error of every group. When the sum of the bounds leaves a doubt: finer groups, then all
    // the triangles.
    constexpr double kFourPi = 4.0 * static_cast<double>(kPi);
    for (const double tolerance : {8e-3, 8e-4}) {
        double sum = 0.0;
        double error = 1e-4; // rounding
        uint32_t stack[64];
        uint32_t sp = 0u;
        stack[sp++] = 0u;
        while (sp > 0u) {
            const uint32_t nodeIdx = stack[--sp];
            const BvhNode& node = nodes_[nodeIdx];
            const FarField& far = farFields_[nodeIdx];
            const Vec3 toCentroid = far.centroid - p;
            const double distSq = static_cast<double>(lengthSq(toCentroid));
            const double dist = std::sqrt(distSq);
            const double nearest = std::max(dist - static_cast<double>(far.radius),
                                            std::sqrt(static_cast<double>(pointToAabbDistSq(p, node.bounds))));
            const double bound = 2.0 * static_cast<double>(far.moment);
            const double scale = kFourPi * nearest * nearest * nearest;
            if (nearest > 0.0 && bound <= tolerance * scale) {
                sum += static_cast<double>(dot(far.areaVector, toCentroid)) / (kFourPi * distSq * dist);
                error += bound / scale;
            } else if (node.count > 0u) {
                for (uint32_t i = 0; i < node.count; ++i) {
                    const TriData& t = tris_[triOrder_[node.leftOrFirst + i]];
                    sum += triangleSolidAngle(p, t.a, t.b, t.c) / kFourPi;
                }
            } else {
                stack[sp++] = node.leftOrFirst;
                stack[sp++] = node.rightChild;
            }
        }
        if (std::fabs(sum - 0.5) > error) {
            return sum > 0.5;
        }
    }
    return windingNumber(p) > 0.5f;
}

float MeshSdfEvaluator::signedDistance(Vec3 p) const noexcept {
    if (nodes_.empty()) {
        return 0.0f;
    }

    float bestDistSq = std::numeric_limits<float>::max();
    Vec3 bestClosest{};
    uint32_t bestTri = 0u;
    TriFeature bestFeature = TriFeature::Face;

    uint32_t stack[64];
    uint32_t sp = 0u;
    stack[sp++] = 0u;

    while (sp > 0u) {
        const BvhNode& node = nodes_[stack[--sp]];
        if (pointToAabbDistSq(p, node.bounds) > bestDistSq) {
            continue;
        }
        if (node.count > 0u) {
            for (uint32_t i = 0; i < node.count; ++i) {
                const uint32_t triIdx = triOrder_[node.leftOrFirst + i];
                const TriData& t = tris_[triIdx];
                TriFeature feat{};
                const Vec3 cp = closestPointOnTriangle(p, t.a, t.b, t.c, feat);
                const float d2 = lengthSq(p - cp);
                if (d2 < bestDistSq) {
                    bestDistSq = d2;
                    bestClosest = cp;
                    bestTri = triIdx;
                    bestFeature = feat;
                }
            }
        } else {
            const uint32_t left = node.leftOrFirst;
            const uint32_t right = node.rightChild;
            const float dl = pointToAabbDistSq(p, nodes_[left].bounds);
            const float dr = pointToAabbDistSq(p, nodes_[right].bounds);
            if (dl < dr) {
                if (dr < bestDistSq) stack[sp++] = right;
                if (dl < bestDistSq) stack[sp++] = left;
            } else {
                if (dl < bestDistSq) stack[sp++] = left;
                if (dr < bestDistSq) stack[sp++] = right;
            }
        }
    }

    const float dist = std::sqrt(bestDistSq);
    if (activeSignMode_ == MeshSignMode::WindingNumber) {
        return insideByWinding(p) ? -dist : dist;
    }

    const TriData& t = tris_[bestTri];
    Vec3 pseudoN = t.faceNormal;
    switch (bestFeature) {
    case TriFeature::VertexA: pseudoN = vertexPseudoNormals_[t.i0]; break;
    case TriFeature::VertexB: pseudoN = vertexPseudoNormals_[t.i1]; break;
    case TriFeature::VertexC: pseudoN = vertexPseudoNormals_[t.i2]; break;
    case TriFeature::EdgeAB:  pseudoN = t.edgeNormalAB; break;
    case TriFeature::EdgeBC:  pseudoN = t.edgeNormalBC; break;
    case TriFeature::EdgeCA:  pseudoN = t.edgeNormalCA; break;
    case TriFeature::Face:    pseudoN = t.faceNormal; break;
    }
    if (t.zeroThickness || lengthSq(pseudoN) == 0.0f) { // undefined there (see MeshSdfEvaluator)
        return insideByWinding(p) ? -dist : dist;
    }
    const float side = dot(p - bestClosest, pseudoN);
    return (side < 0.0f) ? -dist : dist;
}

Vec3 MeshSdfEvaluator::sampleSurfacePoint(cynnl::Rng& rng, Vec3* outNormal) const noexcept {
    if (tris_.empty()) {
        if (outNormal) *outNormal = {0.0f, 1.0f, 0.0f};
        return {};
    }
    const float u = rng.nextUniform01();
    auto it = std::upper_bound(triAreaCdf_.begin(), triAreaCdf_.end(), u); // skips empty ranges
    const size_t idx = (it == triAreaCdf_.end()) ? (tris_.size() - 1u)
                                                : static_cast<size_t>(it - triAreaCdf_.begin());
    const TriData& t = tris_[idx];
    const float r1 = std::sqrt(rng.nextUniform01());
    const float r2 = rng.nextUniform01();
    const float wa = 1.0f - r1;
    const float wb = r1 * (1.0f - r2);
    const float wc = r1 * r2;
    if (outNormal) {
        *outNormal = t.faceNormal;
    }
    return t.a * wa + t.b * wb + t.c * wc;
}

} // namespace cynsdf
