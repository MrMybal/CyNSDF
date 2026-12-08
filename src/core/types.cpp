// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/core/types.hpp"

#include <cmath>

namespace cynsdf {

SdfDomain SdfDomain::fromBounds(const Aabb& worldBounds) noexcept {
    SdfDomain d{};
    d.bounds = worldBounds;
    const Vec3 ext = worldBounds.extent();
    const float maxExt = std::max(ext.x, std::max(ext.y, ext.z));
    d.scale = (maxExt > 1e-6f) ? maxExt : 1.0f;
    d.invScale = 1.0f / d.scale;
    const Vec3 c = worldBounds.center();
    d.origin = c - Vec3{d.scale * 0.5f};
    return d;
}

bool SdfDomain::valid() const noexcept {
    return bounds.valid() &&
           std::isfinite(origin.x) && std::isfinite(origin.y) && std::isfinite(origin.z) &&
           std::isfinite(scale) && scale > 0.0f &&
           std::isfinite(invScale) && invScale > 0.0f;
}

RigidTransform RigidTransform::fromTranslationRotationScale(
    Vec3 translation, Vec3 eulerRadXYZ, float scale) noexcept
{
    const float safeScale = (scale > 1e-6f) ? scale : 1.0f;
    const float invS = 1.0f / safeScale;

    const float cx = std::cos(eulerRadXYZ.x), sx = std::sin(eulerRadXYZ.x);
    const float cy = std::cos(eulerRadXYZ.y), sy = std::sin(eulerRadXYZ.y);
    const float cz = std::cos(eulerRadXYZ.z), sz = std::sin(eulerRadXYZ.z);

    // Rotation R = Rz * Ry * Rx (local -> world)
    const float r00 = cz * cy;
    const float r01 = cz * sy * sx - sz * cx;
    const float r02 = cz * sy * cx + sz * sx;

    const float r10 = sz * cy;
    const float r11 = sz * sy * sx + cz * cx;
    const float r12 = sz * sy * cx - cz * sx;

    const float r20 = -sy;
    const float r21 = cy * sx;
    const float r22 = cy * cx;

    // worldToLocal = invS * R^T * (p - t)
    RigidTransform tf{};
    tf.uniformScale = safeScale;
    tf.worldToLocal[0]  = r00 * invS;
    tf.worldToLocal[1]  = r10 * invS;
    tf.worldToLocal[2]  = r20 * invS;
    tf.worldToLocal[3]  = -(tf.worldToLocal[0] * translation.x + tf.worldToLocal[1] * translation.y + tf.worldToLocal[2] * translation.z);

    tf.worldToLocal[4]  = r01 * invS;
    tf.worldToLocal[5]  = r11 * invS;
    tf.worldToLocal[6]  = r21 * invS;
    tf.worldToLocal[7]  = -(tf.worldToLocal[4] * translation.x + tf.worldToLocal[5] * translation.y + tf.worldToLocal[6] * translation.z);

    tf.worldToLocal[8]  = r02 * invS;
    tf.worldToLocal[9]  = r12 * invS;
    tf.worldToLocal[10] = r22 * invS;
    tf.worldToLocal[11] = -(tf.worldToLocal[8] * translation.x + tf.worldToLocal[9] * translation.y + tf.worldToLocal[10] * translation.z);

    return tf;
}

cynnl::NetworkConfig makePresetNetworkConfig(
    SdfPreset preset,
    cynnl::Activation hiddenActivation,
    uint64_t seed)
{
    cynnl::NetworkConfig cfg{};
    cfg.seed = seed;
    cfg.networkCount = 1u;
    cfg.loss = cynnl::LossType::External; // Split forward/backward with SDF+Eikonal loss

    switch (preset) {
    case SdfPreset::Tiny:
        // 8 levels * 2 = 16 encoded dims, res 8..65, log2Hash=13 (8192 entries) -> ~370 KB (~88x vs 256^3 FP16)
        cfg.encoding = cynnl::EncodingConfig::makeHashGrid3D(8u, 2u, 8u, 1.35f, 13u);
        cfg.mlp.hiddenWidth = 16u;
        cfg.mlp.hiddenLayers = 2u;
        break;
    case SdfPreset::Ultra:
        // 12 levels * 2 = 24 encoded dims, res 8..180, log2Hash=15 (32768 entries) -> ~2.0 MB (~16x vs 256^3, ~130x vs 512^3)
        cfg.encoding = cynnl::EncodingConfig::makeHashGrid3D(12u, 2u, 8u, 1.33f, 15u);
        cfg.mlp.hiddenWidth = 64u;
        cfg.mlp.hiddenLayers = 3u;
        break;
    case SdfPreset::Balanced:
    case SdfPreset::Custom:
    default:
        // 10 levels * 2 = 20 encoded dims, res 8..112, log2Hash=14 (16384 entries) -> ~950 KB (~34x vs 256^3 FP16)
        cfg.encoding = cynnl::EncodingConfig::makeHashGrid3D(10u, 2u, 8u, 1.34f, 14u);
        cfg.mlp.hiddenWidth = 32u;
        cfg.mlp.hiddenLayers = 2u;
        break;
    }

    cfg.mlp.outputDim = 1u;
    cfg.mlp.hiddenActivation = hiddenActivation;
    cfg.mlp.outputActivation = cynnl::Activation::None;
    cfg.mlp.useBias = true;
    cfg.mlp.softplusBeta = 10.0f; // crisp yet smooth when Softplus is chosen
    cfg.mlp.outputLayerInitScale = 0.25f;

    cfg.optimizer.type = cynnl::OptimizerType::Adam;
    cfg.optimizer.learningRate = 1.2e-2f;
    cfg.optimizer.encodingLearningRate = 2.0e-2f;
    cfg.optimizer.beta1 = 0.9f;
    cfg.optimizer.beta2 = 0.99f;
    cfg.optimizer.epsilon = 1e-15f;
    cfg.optimizer.weightDecay = 1e-6f;
    cfg.optimizer.lossScale = 128.0f;
    cfg.optimizer.dynamicLossScale = true;

    cfg.ema.enabled = true;
    cfg.ema.decay = 0.99f;
    cfg.ema.biasCorrectedWarmup = true;

    return cfg;
}

uint32_t defaultCoarseGridResolution(SdfPreset preset) noexcept {
    switch (preset) {
    case SdfPreset::Tiny:     return 16u; // 16^3 FP16 = 8 KiB
    case SdfPreset::Balanced: return 32u; // 32^3 FP16 = 64 KiB
    case SdfPreset::Ultra:    return 32u; // 32^3 FP16 = 64 KiB
    case SdfPreset::Custom:   return 32u;
    }
    return 32u;
}

} // namespace cynsdf
