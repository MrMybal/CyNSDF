// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/core/cpu_session.hpp"
#include "cynsdf/core/eikonal_loss.hpp"

#include <cynnl/core/thread_pool.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace cynsdf {

namespace {

// Fractions of the domain, so that results do not depend on the unit of length (match cynsdf.slang).
constexpr float kShadowHit = 5e-5f;      // closer than this, a shadow ray is blocked
constexpr float kShadowMinStep = 2.5e-3f;
constexpr float kContactGap = 5e-5f;     // left between a particle and the surface

// A particle whose centre is inside the solid is moved until it is out (match cynsdf.slang).
constexpr uint32_t kContactFreeSteps = 3u; // after them, it never turns back
constexpr uint32_t kContactMaxSteps = 16u;

// Occlusion is summed in lengths, then brought back to this step: the default aoStepSize.
constexpr float kAoReferenceStep = 0.06f;

} // namespace

Result<CpuSdfSession> CpuSdfSession::create(SdfAsset asset) {
    if (!asset.valid()) {
        return Status::error(StatusCode::InvalidArgument, "CpuSdfSession::create: invalid SdfAsset");
    }
    CpuSdfSession session;
    session.asset_ = std::move(asset);
    return session;
}

float CpuSdfSession::evalNeuralNormalized(Vec3 pNorm, cynnl::CpuPrecisionMode mode) const {
    const float in[3] = {
        std::clamp(pNorm.x, 0.0f, 1.0f),
        std::clamp(pNorm.y, 0.0f, 1.0f),
        std::clamp(pNorm.z, 0.0f, 1.0f)
    };
    float out[1] = {0.0f};
    asset_.network.infer(in, out, 1u, /*useEmaWeights=*/true, mode, 0u);
    return out[0];
}

float CpuSdfSession::evalDistance(Vec3 worldPos, bool allowCoarseEarlyOut, cynnl::CpuPrecisionMode mode) const {
    const SdfDomain& dom = asset_.meta.domain;
    const float dBox = dom.bounds.distanceOutside(worldPos);
    const Vec3 clamped = clampVec(worldPos, dom.bounds.min, dom.bounds.max);

    if (allowCoarseEarlyOut && asset_.coarseGrid.valid()) {
        const float dCoarse = asset_.coarseGrid.sampleWorld(worldPos);
        const float bandWorld = std::max(asset_.meta.narrowBandNorm * dom.scale,
                                         asset_.coarseGrid.safeEarlyOutMarginWorld());
        if (std::fabs(dCoarse) > bandWorld) {
            return dCoarse;
        }
    }

    const float dClamped = evalNeuralNormalized(dom.worldToNorm(clamped), mode) * dom.scale;
    if (dBox > 0.0f) {
        const float posClamped = std::max(dClamped, 0.0f);
        return std::sqrt(dBox * dBox + posClamped * posClamped);
    }
    return dClamped;
}

Vec3 CpuSdfSession::evalNormalTetra(Vec3 worldPos, float stepNormalized, cynnl::CpuPrecisionMode mode) const {
    const SdfDomain& dom = asset_.meta.domain;
    const float h = (stepNormalized > 0.0f) ? stepNormalized : asset_.meta.eikonalStepNorm;
    const Vec3 clamped = clampVec(worldPos, dom.bounds.min, dom.bounds.max);
    const Vec3 pn = dom.worldToNorm(clamped);

    const float lo = std::clamp(h, 1e-6f, 0.49f);
    const float hi = 1.0f - lo;
    const Vec3 c{std::clamp(pn.x, lo, hi), std::clamp(pn.y, lo, hi), std::clamp(pn.z, lo, hi)};

    float in[12];
    for (uint32_t m = 0; m < 4u; ++m) {
        in[3u * m + 0u] = c.x + h * kTetraOffsets[m].x;
        in[3u * m + 1u] = c.y + h * kTetraOffsets[m].y;
        in[3u * m + 2u] = c.z + h * kTetraOffsets[m].z;
    }
    float out[4] = {};
    asset_.network.infer(in, out, 4u, /*useEmaWeights=*/true, mode, 0u);

    const Vec3 g{
         out[0] - out[1] - out[2] + out[3],
        -out[0] - out[1] + out[2] + out[3],
        -out[0] + out[1] - out[2] + out[3]
    };
    return normalize(g);
}

Status CpuSdfSession::queryDistancesBatch(
    std::span<const Vec3> positions,
    std::span<float> outDistances,
    std::span<Vec3> outNormals,
    bool allowCoarseEarlyOut,
    cynnl::CpuPrecisionMode mode) const
{
    if (!valid()) {
        return Status::error(StatusCode::InvalidArgument, "CpuSdfSession: invalid session");
    }
    const size_t n = positions.size();
    if (outDistances.size() < n) {
        return Status::error(StatusCode::InvalidArgument, "queryDistancesBatch: outDistances too small");
    }
    const bool wantNormals = !outNormals.empty();
    if (wantNormals && outNormals.size() < n) {
        return Status::error(StatusCode::InvalidArgument, "queryDistancesBatch: outNormals too small");
    }
    if (n == 0u) {
        return Status::success();
    }

    const SdfDomain& dom = asset_.meta.domain;
    const float h = asset_.meta.eikonalStepNorm;
    const float lo = std::clamp(h, 1e-6f, 0.49f);
    const float hi = 1.0f - lo;
    const bool hasCoarse = allowCoarseEarlyOut && asset_.coarseGrid.valid();
    const float bandWorld = hasCoarse
        ? std::max(asset_.meta.narrowBandNorm * dom.scale, asset_.coarseGrid.safeEarlyOutMarginWorld())
        : 0.0f;

    // Fast path: evaluate coarse early-out per point, collect neural queries into compact batches.
    std::vector<uint32_t> neuralIndices;
    neuralIndices.reserve(n);
    std::vector<float> dBoxCache(n, 0.0f);

    for (size_t i = 0; i < n; ++i) {
        const Vec3 p = positions[i];
        dBoxCache[i] = dom.bounds.distanceOutside(p);
        if (hasCoarse && !wantNormals) {
            const float dCoarse = asset_.coarseGrid.sampleWorld(p);
            if (std::fabs(dCoarse) > bandWorld) {
                outDistances[i] = dCoarse;
                continue;
            }
        }
        neuralIndices.push_back(static_cast<uint32_t>(i));
    }

    if (!neuralIndices.empty()) {
        const uint32_t mCount = static_cast<uint32_t>(neuralIndices.size());
        const uint32_t ptsPerQuery = wantNormals ? 5u : 1u;
        std::vector<float> inBuf(static_cast<size_t>(mCount) * ptsPerQuery * 3u);
        std::vector<float> outBuf(static_cast<size_t>(mCount) * ptsPerQuery);

        cynnl::parallelFor(mCount, [&](uint32_t begin, uint32_t end, uint32_t) {
            for (uint32_t k = begin; k < end; ++k) {
                const Vec3 p = positions[neuralIndices[k]];
                const Vec3 clamped = clampVec(p, dom.bounds.min, dom.bounds.max);
                const Vec3 pn = dom.worldToNorm(clamped);
                const size_t base = static_cast<size_t>(k) * ptsPerQuery * 3u;
                inBuf[base + 0u] = std::clamp(pn.x, 0.0f, 1.0f);
                inBuf[base + 1u] = std::clamp(pn.y, 0.0f, 1.0f);
                inBuf[base + 2u] = std::clamp(pn.z, 0.0f, 1.0f);

                if (wantNormals) {
                    const float cx = std::clamp(pn.x, lo, hi);
                    const float cy = std::clamp(pn.y, lo, hi);
                    const float cz = std::clamp(pn.z, lo, hi);
                    for (uint32_t t = 0; t < 4u; ++t) {
                        const size_t tb = base + static_cast<size_t>(t + 1u) * 3u;
                        inBuf[tb + 0u] = cx + h * kTetraOffsets[t].x;
                        inBuf[tb + 1u] = cy + h * kTetraOffsets[t].y;
                        inBuf[tb + 2u] = cz + h * kTetraOffsets[t].z;
                    }
                }
            }
        });

        asset_.network.infer(inBuf, outBuf, mCount * ptsPerQuery, /*useEmaWeights=*/true, mode, 0u);

        cynnl::parallelFor(mCount, [&](uint32_t begin, uint32_t end, uint32_t) {
            for (uint32_t k = begin; k < end; ++k) {
                const uint32_t idx = neuralIndices[k];
                const size_t ob = static_cast<size_t>(k) * ptsPerQuery;
                const float dClamped = outBuf[ob] * dom.scale;
                const float dBox = dBoxCache[idx];
                if (dBox > 0.0f) {
                    const float posC = std::max(dClamped, 0.0f);
                    outDistances[idx] = std::sqrt(dBox * dBox + posC * posC);
                } else {
                    outDistances[idx] = dClamped;
                }
                if (wantNormals) {
                    const float y0 = outBuf[ob + 1u];
                    const float y1 = outBuf[ob + 2u];
                    const float y2 = outBuf[ob + 3u];
                    const float y3 = outBuf[ob + 4u];
                    outNormals[idx] = normalize(Vec3{
                         y0 - y1 - y2 + y3,
                        -y0 - y1 + y2 + y3,
                        -y0 + y1 - y2 + y3
                    });
                }
            }
        });
    }

    return Status::success();
}

Status CpuSdfSession::resolveParticleCollisions(
    std::span<ParticleState> particles,
    std::span<CollisionResult> outResults,
    bool resolveElastic,
    bool useCoarseEarlyOut,
    cynnl::CpuPrecisionMode mode) const
{
    if (!valid()) {
        return Status::error(StatusCode::InvalidArgument, "CpuSdfSession: invalid session");
    }
    const size_t n = particles.size();
    if (outResults.size() < n) {
        return Status::error(StatusCode::InvalidArgument, "resolveParticleCollisions: outResults too small");
    }
    if (n == 0u) {
        return Status::success();
    }

    const SdfDomain& dom = asset_.meta.domain;
    const bool hasCoarse = useCoarseEarlyOut && asset_.coarseGrid.valid();
    const float safeMargin = hasCoarse ? asset_.coarseGrid.safeEarlyOutMarginWorld() : 0.0f;

    // Pass 1: O(1) AABB & CoarseGrid3D early-out rejection
    std::vector<uint32_t> candidates;
    candidates.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        const ParticleState& p = particles[i];
        const float dBox = dom.bounds.distanceOutside(p.position);
        if (dBox > p.radius) {
            outResults[i] = {hasCoarse ? asset_.coarseGrid.sampleWorld(p.position) : dBox,
                             normalize(p.position - dom.bounds.center()), 0u};
            continue;
        }
        if (hasCoarse) {
            const float dCoarse = asset_.coarseGrid.sampleWorld(p.position);
            if (dCoarse > p.radius + safeMargin) {
                outResults[i] = {dCoarse, {0.0f, 1.0f, 0.0f}, 0u};
                continue;
            }
        }
        candidates.push_back(static_cast<uint32_t>(i));
    }

    if (candidates.empty()) {
        return Status::success();
    }

    // Pass 2: Evaluate neural SDF on candidate particles
    const uint32_t cCount = static_cast<uint32_t>(candidates.size());
    std::vector<float> inBuf(static_cast<size_t>(cCount) * 3u);
    std::vector<float> outDist(cCount);
    // The distance, in world units, of the first ids.size() particles of outDist.
    const auto evalDistances = [&](const std::vector<uint32_t>& ids) {
        const uint32_t count = static_cast<uint32_t>(ids.size());
        cynnl::parallelFor(count, [&](uint32_t begin, uint32_t end, uint32_t) {
            for (uint32_t k = begin; k < end; ++k) {
                const Vec3 clamped = clampVec(particles[ids[k]].position, dom.bounds.min, dom.bounds.max);
                const Vec3 pn = dom.worldToNorm(clamped);
                inBuf[3u * k + 0u] = std::clamp(pn.x, 0.0f, 1.0f);
                inBuf[3u * k + 1u] = std::clamp(pn.y, 0.0f, 1.0f);
                inBuf[3u * k + 2u] = std::clamp(pn.z, 0.0f, 1.0f);
            }
        });
        asset_.network.infer(std::span<const float>(inBuf.data(), static_cast<size_t>(count) * 3u),
                             std::span<float>(outDist.data(), count), count, /*useEmaWeights=*/true, mode, 0u);
        for (uint32_t k = 0; k < count; ++k) {
            const float dBox = dom.bounds.distanceOutside(particles[ids[k]].position);
            const float dClamped = outDist[k] * dom.scale;
            outDist[k] = (dBox > 0.0f) ? std::sqrt(dBox * dBox + std::max(dClamped, 0.0f) * std::max(dClamped, 0.0f))
                                       : dClamped;
        }
    };
    evalDistances(candidates);

    // Collect penetrating particles for 4-point tetrahedral normal evaluation
    std::vector<uint32_t> penetrating;
    penetrating.reserve(cCount);
    for (uint32_t k = 0; k < cCount; ++k) {
        const uint32_t idx = candidates[k];
        const float dWorld = outDist[k];
        outResults[idx].signedDistance = dWorld;
        outResults[idx].contactNormal = {0.0f, 1.0f, 0.0f};
        outResults[idx].penetrated = (dWorld < particles[idx].radius) ? 1u : 0u;
        if (outResults[idx].penetrated) {
            penetrating.push_back(idx);
        }
    }

    if (!penetrating.empty()) {
        const float h = asset_.meta.eikonalStepNorm;
        const float lo = std::clamp(h, 1e-6f, 0.49f);
        const float hi = 1.0f - lo;
        std::vector<float> tetraIn(penetrating.size() * 4u * 3u);
        std::vector<float> tetraOut(penetrating.size() * 4u);

        // Every penetrating particle is moved once; then those whose centre was inside the
        // solid go on until it is out.
        std::vector<uint32_t> active = penetrating;
        std::vector<float> depth(active.size());
        for (size_t k = 0; k < active.size(); ++k) {
            depth[k] = outResults[active[k]].signedDistance;
        }

        for (uint32_t step = 0u; step < kContactMaxSteps && !active.empty(); ++step) {
            const uint32_t count = static_cast<uint32_t>(active.size());
            cynnl::parallelFor(count, [&](uint32_t begin, uint32_t end, uint32_t) {
                for (uint32_t k = begin; k < end; ++k) {
                    const Vec3 clamped = clampVec(particles[active[k]].position, dom.bounds.min, dom.bounds.max);
                    const Vec3 pn = dom.worldToNorm(clamped);
                    const float cx = std::clamp(pn.x, lo, hi);
                    const float cy = std::clamp(pn.y, lo, hi);
                    const float cz = std::clamp(pn.z, lo, hi);
                    for (uint32_t m = 0; m < 4u; ++m) {
                        const size_t base = (static_cast<size_t>(k) * 4u + m) * 3u;
                        tetraIn[base + 0u] = cx + h * kTetraOffsets[m].x;
                        tetraIn[base + 1u] = cy + h * kTetraOffsets[m].y;
                        tetraIn[base + 2u] = cz + h * kTetraOffsets[m].z;
                    }
                }
            });

            asset_.network.infer(std::span<const float>(tetraIn.data(), static_cast<size_t>(count) * 12u),
                                 std::span<float>(tetraOut.data(), static_cast<size_t>(count) * 4u), count * 4u,
                                 /*useEmaWeights=*/true, mode, 0u);

            cynnl::parallelFor(count, [&](uint32_t begin, uint32_t end, uint32_t) {
                for (uint32_t k = begin; k < end; ++k) {
                    const uint32_t idx = active[k];
                    const size_t base = static_cast<size_t>(k) * 4u;
                    const Vec3 n = normalize(Vec3{
                         tetraOut[base + 0u] - tetraOut[base + 1u] - tetraOut[base + 2u] + tetraOut[base + 3u],
                        -tetraOut[base + 0u] - tetraOut[base + 1u] + tetraOut[base + 2u] + tetraOut[base + 3u],
                        -tetraOut[base + 0u] + tetraOut[base + 1u] - tetraOut[base + 2u] + tetraOut[base + 3u]
                    });
                    if (step < kContactFreeSteps || dot(n, outResults[idx].contactNormal) >= 0.0f) {
                        outResults[idx].contactNormal = n;
                    }
                    if (resolveElastic) {
                        ParticleState& pt = particles[idx];
                        pt.position = pt.position +
                                      outResults[idx].contactNormal * ((pt.radius - depth[k]) + kContactGap * dom.scale);
                    }
                }
            });
            if (!resolveElastic) {
                break;
            }

            std::erase_if(active, [&](uint32_t idx) { return outResults[idx].signedDistance >= 0.0f; });
            if (active.empty()) {
                break;
            }
            evalDistances(active);
            uint32_t inside = 0u;
            for (uint32_t k = 0; k < static_cast<uint32_t>(active.size()); ++k) {
                if (outDist[k] < 0.0f) {
                    active[inside] = active[k];
                    depth[inside++] = outDist[k];
                }
            }
            active.resize(inside);
        }

        if (resolveElastic) {
            cynnl::parallelFor(static_cast<uint32_t>(penetrating.size()), [&](uint32_t begin, uint32_t end, uint32_t) {
                for (uint32_t k = begin; k < end; ++k) {
                    ParticleState& pt = particles[penetrating[k]];
                    const Vec3 n = outResults[penetrating[k]].contactNormal;
                    const float vn = dot(pt.velocity, n);
                    if (vn < 0.0f) {
                        const Vec3 vNormal = n * vn;
                        const Vec3 vTangent = pt.velocity - vNormal;
                        pt.velocity = vTangent * (1.0f - std::clamp(pt.friction, 0.0f, 1.0f)) -
                                      vNormal * std::clamp(pt.restitution, 0.0f, 1.0f);
                    }
                }
            });
        }
    }

    return Status::success();
}

// Matches cynsdfRaycast in shaders/public/cynsdf.slang.
SdfRayHit CpuSdfSession::raycast(const SdfRay& ray, const RaycastParams& params, cynnl::CpuPrecisionMode mode) const {
    // Normalized units: shortest step, where to stop refining a hit, and share of the distance taken
    // as a step (the network is not exactly 1-Lipschitz).
    constexpr float kMinStep = 1e-3f;
    constexpr float kPrecision = 1e-5f;
    constexpr float kStepRatio = 0.9f;
    constexpr uint32_t kMaxBisections = 12u;

    SdfRayHit out{};
    out.distance = ray.maxDistance;
    const float dirLength = length(ray.direction);
    if (!valid() || !(dirLength > 0.0f) || !std::isfinite(dirLength) || !std::isfinite(lengthSq(ray.origin))) {
        return out;
    }
    const Vec3 dir = ray.direction * (1.0f / dirLength);
    const SdfDomain& dom = asset_.meta.domain;

    // The surface is inside the domain: keep that part of the ray, measured from where it starts.
    float tNear = 0.0f, tFar = ray.maxDistance;
    for (uint32_t axis = 0; axis < 3u; ++axis) {
        const float inv = 1.0f / ((std::fabs(dir[axis]) > 1e-12f) ? dir[axis] : 1e-12f);
        const float t0 = (dom.bounds.min[axis] - ray.origin[axis]) * inv;
        const float t1 = (dom.bounds.max[axis] - ray.origin[axis]) * inv;
        tNear = std::max(tNear, std::min(t0, t1));
        tFar = std::min(tFar, std::max(t0, t1));
    }
    if (!(tNear <= tFar)) {
        return out;
    }
    const Vec3 start = ray.origin + dir * tNear;
    const float tEnd = tFar - tNear;

    const bool useCoarse = (params.useCoarseEarlyOut != 0u) && asset_.coarseGrid.valid();
    const float coarseMargin = useCoarse ? asset_.coarseGrid.safeEarlyOutMarginWorld() : 0.0f;

    float t = 0.0f;
    float tOutside = 0.0f; // last point known to be outside the solid
    bool found = false;
    for (uint32_t s = 0; s < std::max(params.maxSteps, 1u); ++s) {
        const Vec3 p = start + dir * t;
        const float dc = useCoarse ? asset_.coarseGrid.sampleWorld(p) : 0.0f;
        const bool usedCoarse = useCoarse && dc > coarseMargin * 1.5f;
        const float d = usedCoarse ? dc - coarseMargin : evalDistance(p, false, mode);
        if (d <= 0.0f) {
            found = true;
            break;
        }
        tOutside = t;
        if (t >= tEnd) {
            break;
        }
        t = std::min(t + std::max(usedCoarse ? d : kStepRatio * d, kMinStep * dom.scale), tEnd);
    }
    if (!found) {
        return out;
    }
    float tInside = t;
    for (uint32_t i = 0; i < kMaxBisections && tInside - tOutside > kPrecision * dom.scale; ++i) {
        const float mid = 0.5f * (tOutside + tInside);
        (evalDistance(start + dir * mid, false, mode) <= 0.0f ? tInside : tOutside) = mid;
    }
    out.position = start + dir * tOutside;
    out.distance = tNear + tOutside;
    out.normal = evalNormalTetra(out.position, 0.0f, mode);
    out.hit = 1u;
    return out;
}

Status CpuSdfSession::raycastBatch(
    std::span<const SdfRay> rays,
    std::span<SdfRayHit> outHits,
    const RaycastParams& params,
    cynnl::CpuPrecisionMode mode) const
{
    if (!valid()) {
        return Status::error(StatusCode::InvalidArgument, "CpuSdfSession: invalid session");
    }
    if (outHits.size() < rays.size()) {
        return Status::error(StatusCode::InvalidArgument, "raycastBatch: outHits too small");
    }
    cynnl::parallelFor(static_cast<uint32_t>(rays.size()), [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t i = begin; i < end; ++i) {
            outHits[i] = raycast(rays[i], params, mode);
        }
    }, 64u);
    return Status::success();
}

float CpuSdfSession::traceSoftShadow(
    Vec3 worldPos, Vec3 surfaceNormal, const ShadowAoParams& params, cynnl::CpuPrecisionMode mode) const
{
    const Vec3 L = normalize(params.lightDir);
    const Vec3 ro = worldPos + normalize(surfaceNormal) * params.normalBias;
    const bool useCoarse = (params.useCoarseEarlyOut != 0u) && asset_.coarseGrid.valid();
    const float coarseMargin = useCoarse ? asset_.coarseGrid.safeEarlyOutMarginWorld() : 0.0f;

    float res = 1.0f;
    const float hitDistance = kShadowHit * asset_.meta.domain.scale;
    const float minStep = kShadowMinStep * asset_.meta.domain.scale;
    float t = std::max(params.shadowMinT, hitDistance);
    const uint32_t steps = std::max(params.shadowSteps, 1u);

    for (uint32_t s = 0; s < steps && t < params.shadowMaxT; ++s) {
        const Vec3 p = ro + L * t;
        const float dc = useCoarse ? asset_.coarseGrid.sampleWorld(p) : 0.0f;
        const bool usedCoarse = useCoarse && dc > coarseMargin * 1.5f;
        const float d = usedCoarse ? dc : evalDistance(p, false, mode);
        if (d < hitDistance) {
            return 0.0f;
        }
        res = std::min(res, std::clamp(params.shadowPenumbraK * d / t, 0.0f, 1.0f));
        // Only the step is reduced by the margin of the grid: the penumbra needs the distance itself.
        t += std::max(usedCoarse ? d - coarseMargin : d, minStep);
    }
    return std::clamp(res, 0.0f, 1.0f);
}

float CpuSdfSession::evalAmbientOcclusion(
    Vec3 worldPos, Vec3 surfaceNormal, const ShadowAoParams& params, cynnl::CpuPrecisionMode mode) const
{
    const Vec3 N = normalize(surfaceNormal);
    const bool useCoarse = (params.useCoarseEarlyOut != 0u) && asset_.coarseGrid.valid();
    const uint32_t steps = std::max(params.aoSteps, 1u);

    float occ = 0.0f;
    float weight = 1.0f;
    for (uint32_t i = 1u; i <= steps; ++i) {
        const float h = params.aoStepSize * static_cast<float>(i);
        const Vec3 p = worldPos + N * h;
        const float d = evalDistance(p, useCoarse, mode);
        occ += std::max(h - d, 0.0f) * weight;
        weight *= 0.65f;
    }
    const float occScale = (params.aoStepSize > 0.0f) ? kAoReferenceStep / params.aoStepSize : 0.0f;
    return std::clamp(1.0f - params.aoIntensity * occScale * occ, 0.0f, 1.0f);
}

Status CpuSdfSession::evaluateSoftShadowAo(
    std::span<const Vec3> worldPositions,
    std::span<const Vec3> worldNormals,
    std::span<ShadowAoSample> outSamples,
    const ShadowAoParams& params,
    cynnl::CpuPrecisionMode mode) const
{
    if (!valid()) {
        return Status::error(StatusCode::InvalidArgument, "CpuSdfSession: invalid session");
    }
    const size_t n = worldPositions.size();
    if (worldNormals.size() < n || outSamples.size() < n) {
        return Status::error(StatusCode::InvalidArgument, "evaluateSoftShadowAo: buffer size mismatch");
    }
    cynnl::parallelFor(static_cast<uint32_t>(n), [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t i = begin; i < end; ++i) {
            if (lengthSq(worldNormals[i]) < 1e-8f) {
                outSamples[i] = {1.0f, 1.0f};
                continue;
            }
            outSamples[i].softShadow = traceSoftShadow(worldPositions[i], worldNormals[i], params, mode);
            outSamples[i].ao = evalAmbientOcclusion(worldPositions[i], worldNormals[i], params, mode);
        }
    }, 64u);
    return Status::success();
}

float CpuSdfSession::evalCsgDistance(
    std::span<const CpuSdfSession* const> sessions,
    std::span<const SdfCsgInstance> instances,
    Vec3 worldPos,
    bool allowCoarseEarlyOut,
    cynnl::CpuPrecisionMode mode)
{
    if (instances.empty() || sessions.empty()) {
        return 1e6f;
    }
    float accum = 1e6f;
    bool initialized = false;

    for (const auto& inst : instances) {
        if (inst.assetIndex >= sessions.size() || sessions[inst.assetIndex] == nullptr) {
            continue;
        }
        const Vec3 pLocal = inst.transform.transformPointToLocal(worldPos);
        if (initialized) {
            // evalDistance() is never below the distance to the box (kBelow: rounding).
            constexpr float kBelow = 1.0f - 1e-6f;
            const float dBox = sessions[inst.assetIndex]->domain().bounds.distanceOutside(pLocal);
            if (dBox > 0.0f && csgOpKeepsAccum(inst.op, accum, dBox * inst.transform.uniformScale * kBelow,
                                               inst.smoothness)) {
                continue;
            }
        }
        const float dLocal = sessions[inst.assetIndex]->evalDistance(pLocal, allowCoarseEarlyOut, mode);
        const float dWorld = dLocal * inst.transform.uniformScale;
        if (!initialized) {
            accum = dWorld;
            initialized = true;
        } else {
            accum = applyCsgOp(inst.op, accum, dWorld, inst.smoothness);
        }
    }
    return accum;
}

Vec3 CpuSdfSession::evalCsgNormalTetra(
    std::span<const CpuSdfSession* const> sessions,
    std::span<const SdfCsgInstance> instances,
    Vec3 worldPos,
    float stepWorld,
    cynnl::CpuPrecisionMode mode)
{
    const float h = std::max(stepWorld, 1e-5f);
    Vec3 g{0.0f};
    for (uint32_t m = 0; m < 4u; ++m) {
        const float d = evalCsgDistance(sessions, instances, worldPos + kTetraOffsets[m] * h, false, mode);
        g = g + kTetraOffsets[m] * d;
    }
    return normalize(g);
}

} // namespace cynsdf
