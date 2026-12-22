// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

import cynsdf;

[[vk::push_constant]] ConstantBuffer<CynsdfShadowAoParams> pc;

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
[[vk::binding(11, 0)]] StructuredBuffer<float4>                gWorldPos;
[[vk::binding(12, 0)]] StructuredBuffer<float4>                gWorldNormal;
[[vk::binding(13, 0)]] RWStructuredBuffer<float2>              gOutShadowAo;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    uint idx = cynnlLinearThreadIndex(groupId, localId, 64u);
    if (idx >= pc.pixelCount) {
        return;
    }

    float4 n4 = gWorldNormal[idx];
    if (dot(n4.xyz, n4.xyz) < 1e-8 || n4.w == 0.0) {
        gOutShadowAo[idx] = float2(1.0, 1.0);
        return;
    }

    CynsdfDomainDesc dom = gDomain[0];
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

    float3 pos = gWorldPos[idx].xyz;
    float3 norm = normalize(n4.xyz);
    float3 L = normalize(float3(pc.lightDirX, pc.lightDirY, pc.lightDirZ));
    float3 ro = pos + norm * pc.normalBias;
    bool useCoarse = (pc.useCoarseEarlyOut != 0u) && (dom.hasCoarseGrid != 0u);
    float coarseMargin = dom.coarseSafeMarginWorld;
    float bandWorld = max(dom.narrowBandNorm * dom.domainScale, coarseMargin);

    uint shadowSteps = max(pc.shadowSteps, 1u);
    uint aoSteps = max(pc.aoSteps, 1u);
    uint totalSteps = shadowSteps + aoSteps;

    float shadow = 1.0;
    float hitDistance = kCynsdfShadowHit * dom.domainScale;
    float t = max(pc.shadowMinT, hitDistance);
    bool shadowDone = false;

    float occ = 0.0;
    float aoWeight = 1.0;

    // Unified single-call-site loop: [0..shadowSteps-1] cone soft shadow, [shadowSteps..totalSteps-1] SDF AO.
    for (uint s = 0u; s < totalSteps; ++s) {
        bool isShadow = (s < shadowSteps);
        if (isShadow && (shadowDone || t >= pc.shadowMaxT)) {
            continue;
        }

        float3 p;
        float hAo = 0.0;
        if (isShadow) {
            p = ro + L * t;
        } else {
            uint aoIdx = s - shadowSteps + 1u;
            hAo = pc.aoStepSize * float(aoIdx);
            p = pos + norm * hAo;
        }

        float d = 0.0;
        bool skippedNeural = false;
        if (useCoarse) {
            d = cynsdfSampleCoarseGridWorld(dom, gCoarseGrid, p);
            skippedNeural = isShadow ? (d > coarseMargin * 1.5) : (abs(d) > bandWorld);
        }
        if (!skippedNeural) {
            d = cynsdfEvalDistance(dom, nnDesc, net, gCoarseGrid, p, false);
        }

        if (isShadow) {
            if (d < hitDistance) {
                shadow = 0.0;
                shadowDone = true;
            } else {
                shadow = min(shadow, clamp(pc.shadowPenumbraK * d / t, 0.0, 1.0));
                // Only the step is reduced by the margin of the grid: the penumbra needs the distance itself.
                t += max(skippedNeural ? d - coarseMargin : d, kCynsdfShadowMinStep * dom.domainScale);
            }
        } else {
            occ += max(hAo - d, 0.0) * aoWeight;
            aoWeight *= 0.65;
        }
    }

    float ao = clamp(1.0 - pc.aoIntensity * cynsdfAoScale(pc) * occ, 0.0, 1.0);
    gOutShadowAo[idx] = float2(clamp(shadow, 0.0, 1.0), ao);
}
