// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <cynnl/core/network.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace cynsdf::detail {

// Steps [firstStep, endStep) of a bake, trained at `factor` times the learning rates of the options.
struct LearningRateStage {
    uint32_t firstStep = 0u;
    uint32_t endStep = 0u;
    float factor = 1.0f;
};

// Cosine from 1 down to minFactor, by plateaus: CyNNL fixes the rates of a network when it is
// created, so every change of rate moves the training to a new network. Same plateaus on the CPU
// and the GPU.
inline std::vector<LearningRateStage> learningRateStages(uint32_t totalSteps, float minFactor) {
    constexpr uint32_t kStages = 8u;
    constexpr float kPi = 3.14159265358979323846f;
    minFactor = std::clamp(minFactor, 0.0f, 1.0f);
    const uint32_t count = (minFactor < 1.0f) ? std::min(kStages, std::max(totalSteps, 1u)) : 1u;
    std::vector<LearningRateStage> stages(count);
    for (uint32_t i = 0; i < count; ++i) {
        const float middle = (static_cast<float>(i) + 0.5f) / static_cast<float>(count);
        stages[i].firstStep = static_cast<uint32_t>(static_cast<uint64_t>(totalSteps) * i / count);
        stages[i].endStep = static_cast<uint32_t>(static_cast<uint64_t>(totalSteps) * (i + 1u) / count);
        stages[i].factor = (count > 1u) ? minFactor + (1.0f - minFactor) * 0.5f * (1.0f + std::cos(kPi * middle)) : 1.0f;
    }
    return stages;
}

inline cynnl::NetworkConfig withLearningRate(cynnl::NetworkConfig config, float factor) {
    config.optimizer.learningRate *= factor;
    config.optimizer.encodingLearningRate *= factor;
    return config;
}

// Weights, their average and the state of Adam: `to` goes on training where `from` stopped.
inline void moveTraining(cynnl::CpuNetwork& from, cynnl::CpuNetwork& to) {
    to.mlpMasterParams() = std::move(from.mlpMasterParams());
    to.encMasterParams() = std::move(from.encMasterParams());
    to.mlpEmaParams() = std::move(from.mlpEmaParams());
    to.encEmaParams() = std::move(from.encEmaParams());
    to.mlpOptimStates() = std::move(from.mlpOptimStates());
    to.encOptimStates() = std::move(from.encOptimStates());
    to.syncDerivedWeights();
}

} // namespace cynsdf::detail
