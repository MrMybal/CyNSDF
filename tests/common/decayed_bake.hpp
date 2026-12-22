// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "cynsdf/bake/baker.hpp"

#include <doctest/doctest.h>

namespace cynsdf_test {

// Volume error of a short bake of a torus whose learning rates go down to `minFactor` times their value.
inline float volumeErrorOfShortBake(cynsdf::BakeBackend backend, float minFactor) {
    cynsdf::BakeOptions opts{};
    opts.preset = cynsdf::SdfPreset::Tiny;
    opts.backend = backend;
    opts.totalSteps = 350u;
    opts.sdfBatchSize = 512u;
    opts.eikonalBatchSize = 128u;
    opts.seed = 7u;
    opts.minLearningRateFactor = minFactor;
    auto res = cynsdf::bakeAnalyticSdf(cynsdf::AnalyticSceneType::Torus, opts);
    REQUIRE(res.ok());
    CHECK(res.value().metrics.surfaceMaeNorm < 0.002f);
    return res.value().metrics.volumeMaeNorm;
}

// A bake this short is still learning the volume when it stops: lower rates leave a larger error
// there (1.4 to 1.7 times on both backends), while the same rates leave the same error.
inline void checkLearningRateDecay(cynsdf::BakeBackend backend) {
    const float constantRates = volumeErrorOfShortBake(backend, 1.0f);
    const float decayedRates = volumeErrorOfShortBake(backend, 0.05f);
    INFO("volume error: constant rates " << constantRates << ", decayed rates " << decayedRates);
    CHECK(decayedRates > 1.2f * constantRates);
}

} // namespace cynsdf_test
