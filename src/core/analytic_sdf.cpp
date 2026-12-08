// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/core/analytic_sdf.hpp"
#include "cynsdf/core/csg.hpp"

#include <algorithm>
#include <cmath>

namespace cynsdf {

namespace {

inline float sdSphere(Vec3 p, float r) noexcept {
    return length(p) - r;
}

inline float sdBox(Vec3 p, Vec3 halfExt) noexcept {
    const Vec3 q = absVec(p) - halfExt;
    return length(maxVec(q, Vec3{0.0f})) + std::min(std::max(q.x, std::max(q.y, q.z)), 0.0f);
}

inline float sdRoundBox(Vec3 p, Vec3 halfExt, float r) noexcept {
    return sdBox(p, halfExt - Vec3{r}) - r;
}

inline float sdTorus(Vec3 p, float majorR, float minorR) noexcept {
    const float qx = std::sqrt(p.x * p.x + p.z * p.z) - majorR;
    const float qy = p.y;
    return std::sqrt(qx * qx + qy * qy) - minorR;
}

inline float sdCylinderZ(Vec3 p, float r, float halfLen) noexcept {
    const float dx = std::sqrt(p.x * p.x + p.y * p.y) - r;
    const float dy = std::fabs(p.z) - halfLen;
    return std::min(std::max(dx, dy), 0.0f) + std::sqrt(std::max(dx, 0.0f) * std::max(dx, 0.0f) +
                                                        std::max(dy, 0.0f) * std::max(dy, 0.0f));
}

inline float sdCylinderX(Vec3 p, float r, float halfLen) noexcept {
    return sdCylinderZ({p.y, p.z, p.x}, r, halfLen);
}

// Pierced stone arch: rounded box with a tall arched doorway through Z and circular side windows through X.
inline float evalPiercedArch(Vec3 p) noexcept {
    const float outer = sdRoundBox(p, {0.68f, 0.62f, 0.42f}, 0.06f);
    // Arch doorway along Z: cylinder top + lower rectangular passage
    const float archTop = sdCylinderZ(p - Vec3{0.0f, 0.08f, 0.0f}, 0.32f, 0.70f);
    const float archLeg = sdBox(p - Vec3{0.0f, -0.28f, 0.0f}, {0.32f, 0.38f, 0.70f});
    const float doorway = std::min(archTop, archLeg);
    // Side circular window along X
    const float sideHole = sdCylinderX(p - Vec3{0.0f, 0.05f, 0.0f}, 0.16f, 0.90f);
    const float carved = opSubtract(outer, doorway, 0.03f);
    return opSubtract(carved, sideHole, 0.025f);
}

// Bounded organic gyroid sculpture: smooth sphere carved with a 3D triply-periodic gyroid surface.
// Uses analytical ||grad g|| normalization near the surface so ||grad sdf|| ~= 1 (valid Eikonal SDF).
inline float evalOrganicGyroid(Vec3 p) noexcept {
    const float sphere = sdSphere(p, 0.78f);
    const float freq = 5.2f;
    const Vec3 q = p * freq;
    const float sx = std::sin(q.x), cx = std::cos(q.x);
    const float sy = std::sin(q.y), cy = std::cos(q.y);
    const float sz = std::sin(q.z), cz = std::cos(q.z);
    const float g = sx * cy + sy * cz + sz * cx;
    const Vec3 gradG{cx * cy - sz * sx, cy * cz - sx * sy, cz * cx - sy * sz};
    const float gradNorm = std::max(length(gradG), 0.65f);
    const float gyroidShell = (std::fabs(g) - 0.42f) / (freq * gradNorm);
    const float carved = opIntersect(sphere, -gyroidShell, 0.03f);
    const float core = sdSphere(p, 0.24f);
    return smin(carved, core, 0.05f);
}

// Rich multi-object scene: floor + pierced arch + tilted torus + organic cave overhang.
inline float evalCaveOverhangScene(Vec3 p) noexcept {
    // 1. Thick ground pedestal
    const float floorSlab = sdRoundBox(p - Vec3{0.0f, -0.78f, 0.0f}, {0.92f, 0.10f, 0.92f}, 0.03f);
    // 2. Pierced arch standing on the left/back
    const float arch = evalPiercedArch((p - Vec3{-0.18f, -0.06f, -0.18f}) * 1.25f) / 1.25f;
    // 3. Hovering tilted torus on the right/front
    const Vec3 tp = p - Vec3{0.34f, 0.05f, 0.30f};
    const float c = 0.809017f, s = 0.587785f; // ~36 deg tilt
    const Vec3 tpRot{tp.x, c * tp.y - s * tp.z, s * tp.y + c * tp.z};
    const float torus = sdTorus(tpRot, 0.27f, 0.09f);
    // 4. Organic cave overhang rock on the upper right-back with carved gyroid cavities
    const Vec3 op = p - Vec3{0.42f, 0.32f, -0.32f};
    const float overhangOuter = sdSphere(op * Vec3{1.0f, 1.35f, 1.0f}, 0.44f) / 1.35f;
    const float cavity = sdSphere(p - Vec3{0.26f, 0.08f, -0.18f}, 0.30f);
    const float overhang = opSubtract(overhangOuter, cavity, 0.06f);
    // 5. Small pillar connecting overhang to ground
    const float pillar = sdRoundBox(p - Vec3{0.58f, -0.32f, -0.42f}, {0.14f, 0.42f, 0.14f}, 0.04f);

    float d = smin(floorSlab, arch, 0.04f);
    d = smin(d, pillar, 0.05f);
    d = smin(d, overhang, 0.06f);
    d = std::min(d, torus);
    return d;
}

} // namespace

Result<AnalyticSceneType> parseAnalyticSceneName(std::string_view name) {
    if (name == "sphere") return AnalyticSceneType::Sphere;
    if (name == "torus") return AnalyticSceneType::Torus;
    if (name == "arch" || name == "pierced_arch") return AnalyticSceneType::PiercedBoxArch;
    if (name == "gyroid" || name == "organic_gyroid") return AnalyticSceneType::OrganicGyroid;
    if (name == "cave_scene" || name == "cave" || name == "scene") return AnalyticSceneType::CaveOverhangScene;
    return Status::error(StatusCode::InvalidArgument, "Unknown analytic scene: " + std::string(name));
}

float evalAnalyticSdf(AnalyticSceneType type, Vec3 p) noexcept {
    switch (type) {
    case AnalyticSceneType::Sphere:            return sdSphere(p, 0.65f);
    case AnalyticSceneType::Torus:             return sdTorus(p, 0.52f, 0.20f);
    case AnalyticSceneType::PiercedBoxArch:    return evalPiercedArch(p);
    case AnalyticSceneType::OrganicGyroid:     return evalOrganicGyroid(p);
    case AnalyticSceneType::CaveOverhangScene: return evalCaveOverhangScene(p);
    }
    return sdSphere(p, 0.5f);
}

Vec3 evalAnalyticNormal(AnalyticSceneType type, Vec3 p, float eps) noexcept {
    const Vec3 k0{ 1.0f, -1.0f, -1.0f};
    const Vec3 k1{-1.0f, -1.0f,  1.0f};
    const Vec3 k2{-1.0f,  1.0f, -1.0f};
    const Vec3 k3{ 1.0f,  1.0f,  1.0f};
    const Vec3 g = k0 * evalAnalyticSdf(type, p + k0 * eps) +
                   k1 * evalAnalyticSdf(type, p + k1 * eps) +
                   k2 * evalAnalyticSdf(type, p + k2 * eps) +
                   k3 * evalAnalyticSdf(type, p + k3 * eps);
    return normalize(g);
}

Aabb analyticSceneBounds(AnalyticSceneType type) noexcept {
    switch (type) {
    case AnalyticSceneType::Sphere:            return {{-0.75f, -0.75f, -0.75f}, {0.75f, 0.75f, 0.75f}};
    case AnalyticSceneType::Torus:             return {{-0.80f, -0.35f, -0.80f}, {0.80f, 0.35f, 0.80f}};
    case AnalyticSceneType::PiercedBoxArch:    return {{-0.75f, -0.70f, -0.50f}, {0.75f, 0.70f, 0.50f}};
    case AnalyticSceneType::OrganicGyroid:     return {{-0.85f, -0.85f, -0.85f}, {0.85f, 0.85f, 0.85f}};
    case AnalyticSceneType::CaveOverhangScene: return {{-1.00f, -0.95f, -1.00f}, {1.00f, 0.90f, 1.00f}};
    }
    return {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
}

} // namespace cynsdf
