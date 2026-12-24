// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

import cynsdf;

struct CollisionPushConstants {
    uint maxCount;
    uint resolveElastic;
    uint useCoarseEarlyOut;
    uint useIndirectCount;
};

[[vk::push_constant]] ConstantBuffer<CollisionPushConstants> pc;

[[vk::binding(0, 0)]] StructuredBuffer<CynsdfDomainDesc>       gDomain;
[[vk::binding(1, 0)]] StructuredBuffer<CynnlInlineEvalDesc>    gNnDesc;
[[vk::binding(2, 0)]] ByteAddressBuffer                        gCoarseGrid;
[[vk::binding(3, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gEncSlices;
[[vk::binding(4, 0)]] StructuredBuffer<CynnlGridLevelDesc>     gGridLevels;
[[vk::binding(5, 0)]] ByteAddressBuffer                        gEncParamsFp16;
[[vk::binding(6, 0)]] StructuredBuffer<CynnlLayerDesc>         gMlpLayers;
[[vk::binding(7, 0)]] ByteAddressBuffer                        gMlpFp16;
[[vk::binding(8, 0)]] StructuredBuffer<CynnlCoopLayerMeta>     gCoopLayers;
[[vk::binding(9, 0)]] ByteAddressBuffer                        gCoopWeights;
[[vk::binding(10, 0)]] ByteAddressBuffer                       gCoopBiases;
[[vk::binding(11, 0)]] RWStructuredBuffer<CynsdfParticle>      gParticles;
[[vk::binding(12, 0)]] RWStructuredBuffer<CynsdfCollisionResult> gResults;
[[vk::binding(13, 0)]] StructuredBuffer<uint>                  gIndirectCount;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    uint idx = cynnlLinearThreadIndex(groupId, localId, 64u);
    uint count = (pc.useIndirectCount != 0u) ? min(gIndirectCount[0], pc.maxCount) : pc.maxCount;
    if (idx >= count) {
        return;
    }

    CynsdfDomainDesc dom = gDomain[0];
    CynsdfParticle pt = gParticles[idx];
    float3 pos = float3(pt.posX, pt.posY, pt.posZ);

    CynsdfCollisionResult res;
    res.signedDistance = 0.0;
    res.normalX = 0.0;
    res.normalY = 1.0;
    res.normalZ = 0.0;
    res.penetrated = 0u;
    res.usedNeural = 0u;
    res.pad0 = 0u;
    res.pad1 = 0u;

    // 1. O(1) AABB + CoarseGrid3D early-out rejection
    float dBox = cynsdfDistanceOutsideBounds(dom, pos);
    if (pc.useCoarseEarlyOut != 0u) {
        if (dBox > pt.radius) {
            res.signedDistance = (dom.hasCoarseGrid != 0u)
                ? cynsdfSampleCoarseGridWorld(dom, gCoarseGrid, pos)
                : dBox;
            gResults[idx] = res;
            return;
        }
        if (dom.hasCoarseGrid != 0u) {
            float dCoarse = cynsdfSampleCoarseGridWorld(dom, gCoarseGrid, pos);
            if (dCoarse > pt.radius + dom.coarseSafeMarginWorld) {
                res.signedDistance = dCoarse;
                gResults[idx] = res;
                return;
            }
        }
    }

    // 2. Single cynnlEvalInline call site: phase 0 evaluates the distance, phases 1..4 the normal, only
    // if penetrating! A centre inside the solid starts again at phase 0 where it was moved to.
    CynnlInlineEvalDesc nnDesc = gNnDesc[0];
    CynnlInlineBuffers net;
    net.encodingSlices = gEncSlices;
    net.gridLevels = gGridLevels;
    net.encodingParamsFp16 = gEncParamsFp16;
    net.mlpLayers = gMlpLayers;
    net.mlpFp16 = gMlpFp16;
    net.coopLayers = gCoopLayers;
    net.coopWeights = gCoopWeights;
    net.coopBiases = gCoopBiases;

    float h = dom.eikonalStepNorm;
    float lo = clamp(h, 1e-6, 0.49);

    float3 at = pos;
    float3 pNorm = (clamp(at, cynsdfBoundsMin(dom), cynsdfBoundsMax(dom)) - cynsdfDomainOrigin(dom)) * dom.invDomainScale;
    float dWorld = 0.0;
    float3 grad = float3(0.0, 0.0, 0.0);
    float3 n = float3(0.0, 1.0, 0.0);
    uint step = 0u;
    uint phase = 0u;
    res.usedNeural = 1u;

    while (step < kCynsdfContactMaxSteps) {
        float3 c = clamp(pNorm, float3(lo, lo, lo), float3(1.0 - lo, 1.0 - lo, 1.0 - lo));
        float3 qNorm = (phase == 0u) ? pNorm : (c + cynsdfTetraOffset(phase - 1u) * h);
        float y = cynsdfEvalNeuralNorm(nnDesc, net, qNorm);
        if (phase == 0u) {
            float dClamped = y * dom.domainScale;
            dWorld = (dBox > 0.0) ? sqrt(dBox * dBox + max(dClamped, 0.0) * max(dClamped, 0.0)) : dClamped;
            if (step == 0u) {
                res.signedDistance = dWorld;
                if (dWorld >= pt.radius) {
                    break; // Not penetrating -> skip tetrahedral normal completely!
                }
                res.penetrated = 1u;
            } else if (dWorld >= 0.0) {
                break; // The centre is out: the rest is an ordinary contact, for the next pass.
            }
            grad = float3(0.0, 0.0, 0.0);
            phase = 1u;
            continue;
        }
        grad += cynsdfTetraOffset(phase - 1u) * y;
        if (phase < 4u) {
            phase += 1u;
            continue;
        }

        float len = length(grad);
        float3 fresh = (len > 1e-12) ? (grad / len) : float3(0.0, 1.0, 0.0);
        if (step < kCynsdfContactFreeSteps || dot(fresh, n) >= 0.0) {
            n = fresh;
        }
        if (pc.resolveElastic == 0u) {
            break;
        }
        at = at + n * ((pt.radius - dWorld) + kCynsdfContactGap * dom.domainScale);
        if (res.signedDistance >= 0.0) {
            break;
        }
        dBox = cynsdfDistanceOutsideBounds(dom, at);
        pNorm = (clamp(at, cynsdfBoundsMin(dom), cynsdfBoundsMax(dom)) - cynsdfDomainOrigin(dom)) * dom.invDomainScale;
        step += 1u;
        phase = 0u;
    }

    if (res.penetrated != 0u) {
        res.normalX = n.x;
        res.normalY = n.y;
        res.normalZ = n.z;

        if (pc.resolveElastic != 0u) {
            pt.posX = at.x;
            pt.posY = at.y;
            pt.posZ = at.z;

            float3 vel = float3(pt.velX, pt.velY, pt.velZ);
            float vn = dot(vel, n);
            if (vn < 0.0) {
                float3 vNormal = n * vn;
                float3 vTangent = vel - vNormal;
                float3 newVel = vTangent * (1.0 - clamp(pt.friction, 0.0, 1.0)) -
                                vNormal * clamp(pt.restitution, 0.0, 1.0);
                pt.velX = newVel.x;
                pt.velY = newVel.y;
                pt.velZ = newVel.z;
            }
            gParticles[idx] = pt;
        }
    }

    gResults[idx] = res;
}
