// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "cynsdf/core/cpu_session.hpp"

#include <vector>

namespace cynsdf_test {

// Rays from all around `center` (between 0.2 and 3 times `reach` away), aimed near it.
inline std::vector<cynsdf::SdfRay> raysAround(cynsdf::Vec3 center, float reach, uint32_t count) {
    cynnl::Rng rng(31ull);
    auto randomVec = [&](float r) {
        return cynsdf::Vec3{rng.nextUniform(-r, r), rng.nextUniform(-r, r), rng.nextUniform(-r, r)};
    };
    std::vector<cynsdf::SdfRay> rays(count);
    for (auto& ray : rays) {
        ray.origin = center + cynsdf::normalize(randomVec(1.0f)) * (reach * rng.nextUniform(0.2f, 3.0f));
        ray.direction = (center + randomVec(reach) - ray.origin) * rng.nextUniform(0.1f, 5.0f);
        ray.maxDistance = 1000.0f;
    }
    return rays;
}

// Distance to the sphere of radius r centred on 0 along a ray: 0 from inside, negative on a miss.
// `outDepth` is how far the ray goes into it, to tell grazing rays apart.
inline float raySphere(const cynsdf::SdfRay& ray, float r, float& outDepth) {
    const cynsdf::Vec3 d = cynsdf::normalize(ray.direction);
    const float b = cynsdf::dot(ray.origin, d);
    const cynsdf::Vec3 closest = ray.origin - d * b;
    outDepth = r - cynsdf::length(closest);
    if (cynsdf::length(ray.origin) <= r) return 0.0f;
    if (outDepth <= 0.0f || b > 0.0f) return -1.0f;
    return -b - std::sqrt(r * r - cynsdf::lengthSq(closest));
}

} // namespace cynsdf_test
