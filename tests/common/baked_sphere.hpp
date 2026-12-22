// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "cynsdf/bake/baker.hpp"

namespace cynsdf_test {

inline constexpr float kSphereRadius = 0.5f;

inline cynsdf::BakeOptions quickCpuBakeOptions() {
    cynsdf::BakeOptions opts{};
    opts.preset = cynsdf::SdfPreset::Tiny;
    opts.backend = cynsdf::BakeBackend::Cpu;
    opts.totalSteps = 350u;
    opts.sdfBatchSize = 512u;
    opts.eikonalBatchSize = 128u;
    opts.samplePoolSize = 16384u;
    opts.evalSampleCount = 1024u;
    opts.coarseGridResolution = 32u;
    opts.lossParams.huberDelta = 0.05f;
    return opts;
}

// Sphere of radius 0.5 in the middle of [-1.5, 1.5]^3, both multiplied by `unit`. Baked on the CPU:
// quick, and the same on every machine.
inline cynsdf::Result<cynsdf::SdfAsset> bakeSphere(float unit = 1.0f) {
    cynsdf::Aabb box{};
    box.min = cynsdf::Vec3{-1.5f * unit};
    box.max = cynsdf::Vec3{1.5f * unit};
    return cynsdf::bakeSdfCpu([unit](cynsdf::Vec3 p) { return cynsdf::length(p) - kSphereRadius * unit; },
                              box, quickCpuBakeOptions());
}

} // namespace cynsdf_test
