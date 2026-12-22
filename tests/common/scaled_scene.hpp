// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "cynsdf/core/cpu_session.hpp"

#include "baked_sphere.hpp"

#include <doctest/doctest.h>

#include <cstddef>
#include <vector>

namespace cynsdf_test {

// The sphere of bakeSphere(unit) above a floor, and particles pushed out of it: one scene, with
// lengths in another unit. Powers of two, so that scaling rounds nothing.
inline constexpr float kUnits[] = {128.0f, 1.0f / 128.0f};

struct ScaledScene {
    std::vector<cynsdf::Vec3> positions; // on the floor
    std::vector<cynsdf::Vec3> normals;
    cynsdf::ShadowAoParams shading{};
    std::vector<cynsdf::ParticleState> particles;
};

inline ScaledScene makeScaledScene(float unit) {
    ScaledScene scene;
    for (int i = -20; i <= 20; ++i) {
        for (int j = -2; j <= 2; ++j) {
            scene.positions.push_back(cynsdf::Vec3{0.05f * static_cast<float>(i), -0.58f, 0.15f * static_cast<float>(j)} * unit);
            scene.normals.push_back({0.0f, 1.0f, 0.0f});
        }
    }
    scene.shading.lightDir = {0.6f, 0.8f, 0.0f};
    scene.shading.shadowMinT *= unit;
    scene.shading.shadowMaxT *= unit;
    scene.shading.aoStepSize *= unit;
    scene.shading.normalBias *= unit;
    for (int i = 0; i < 16; ++i) {
        cynsdf::ParticleState particle{};
        particle.position = cynsdf::normalize(cynsdf::Vec3{1.0f, 0.1f * static_cast<float>(i), -0.4f}) * (0.5f * unit);
        particle.radius = 0.02f * unit;
        scene.particles.push_back(particle);
    }
    return scene;
}

struct ScaledResults {
    std::vector<cynsdf::ShadowAoSample> shading;
    std::vector<cynsdf::ParticleState> particles; // after the collisions
};

// `scaled` must be `reference` with lengths multiplied by `unit`.
inline void checkSameScene(const ScaledResults& reference, const ScaledResults& scaled, float unit) {
    CAPTURE(unit);
    bool shadowed = false, lit = false, occluded = false;
    for (size_t i = 0; i < reference.shading.size(); ++i) {
        CAPTURE(i);
        CHECK(scaled.shading[i].ao == doctest::Approx(reference.shading[i].ao).epsilon(0.002));
        CHECK(scaled.shading[i].softShadow == doctest::Approx(reference.shading[i].softShadow).epsilon(0.002));
        shadowed = shadowed || reference.shading[i].softShadow < 0.1f;
        lit = lit || reference.shading[i].softShadow > 0.9f;
        occluded = occluded || reference.shading[i].ao < 0.9f;
    }
    CHECK(shadowed);
    CHECK(lit);
    CHECK(occluded);
    for (size_t i = 0; i < reference.particles.size(); ++i) {
        CAPTURE(i);
        CHECK(cynsdf::length(scaled.particles[i].position * (1.0f / unit) - reference.particles[i].position) < 2e-5f);
    }
}

} // namespace cynsdf_test
