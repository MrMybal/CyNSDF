// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "cynsdf/core/cpu_session.hpp"
#include "cynsdf/core/csg.hpp"

#include <span>
#include <vector>

namespace cynsdf_test {

// `count` instances of asset 0 spread over a cube of side 2 * extent, mostly unions, with every
// other operation among them.
inline std::vector<cynsdf::SdfCsgInstance> scatteredInstances(uint32_t count, float extent) {
    cynnl::Rng rng(2024ull);
    auto coord = [&]() { return rng.nextUniform(-extent, extent); };
    std::vector<cynsdf::SdfCsgInstance> instances;
    for (uint32_t i = 0; i < count; ++i) {
        cynsdf::SdfCsgInstance inst{};
        inst.transform = cynsdf::RigidTransform::fromTranslationRotationScale(
            {coord(), coord(), coord()}, {rng.nextUniform(0.0f, 3.0f), rng.nextUniform(0.0f, 3.0f), 0.0f},
            rng.nextUniform(0.5f, 1.0f));
        inst.op = (i % 8u == 5u) ? cynsdf::CsgOp::Subtract
                : (i % 8u == 6u) ? cynsdf::CsgOp::SmoothSubtract
                : (i % 2u == 1u) ? cynsdf::CsgOp::SmoothUnion : cynsdf::CsgOp::Union;
        inst.smoothness = 0.3f;
        instances.push_back(inst);
    }
    // The last two keep what is within reach of a large sphere: everything here.
    for (const auto op : {cynsdf::CsgOp::Intersect, cynsdf::CsgOp::SmoothIntersect}) {
        cynsdf::SdfCsgInstance inst{};
        inst.transform = cynsdf::RigidTransform::fromTranslationRotationScale({}, {}, 4.0f * extent);
        inst.op = op;
        inst.smoothness = 0.2f;
        instances.push_back(inst);
    }
    return instances;
}

// Half of the points anywhere in the scene, half around the instances.
inline std::vector<cynsdf::Vec3> scatteredPoints(uint32_t count, float extent,
                                                 std::span<const cynsdf::SdfCsgInstance> instances) {
    cynnl::Rng rng(77ull);
    std::vector<cynsdf::Vec3> points(count);
    for (uint32_t i = 0; i < count; ++i) {
        const float reach = (i % 2u == 0u) ? extent : 0.6f;
        points[i] = {rng.nextUniform(-reach, reach), rng.nextUniform(-reach, reach), rng.nextUniform(-reach, reach)};
        if (i % 2u == 1u) {
            const auto& m = instances[i % instances.size()].transform.worldToLocal;
            const float s = instances[i % instances.size()].transform.uniformScale;
            const cynsdf::Vec3 t{m[3], m[7], m[11]}; // centre = -scale^2 * transpose(linear part) * t
            points[i] = points[i] - cynsdf::Vec3{m[0] * t.x + m[4] * t.y + m[8] * t.z,
                                                 m[1] * t.x + m[5] * t.y + m[9] * t.z,
                                                 m[2] * t.x + m[6] * t.y + m[10] * t.z} * (s * s);
        }
    }
    return points;
}

// Every instance evaluated and combined, one after the other.
inline float csgOfAllInstances(const cynsdf::CpuSdfSession& session, std::span<const cynsdf::SdfCsgInstance> instances,
                               cynsdf::Vec3 p, cynnl::CpuPrecisionMode mode = cynnl::CpuPrecisionMode::Fp32) {
    float accum = 0.0f;
    for (size_t i = 0; i < instances.size(); ++i) {
        const auto& inst = instances[i];
        const float d = session.evalDistance(inst.transform.transformPointToLocal(p), false, mode) *
                        inst.transform.uniformScale;
        accum = (i == 0u) ? d : cynsdf::applyCsgOp(inst.op, accum, d, inst.smoothness);
    }
    return accum;
}

} // namespace cynsdf_test
