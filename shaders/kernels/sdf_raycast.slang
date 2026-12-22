// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

import cynsdf;

struct RaycastPushConstants {
    uint rayCount;
    uint maxSteps;
    uint useCoarseEarlyOut;
    uint pad0;
};

[[vk::push_constant]] ConstantBuffer<RaycastPushConstants> pc;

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
[[vk::binding(11, 0)]] StructuredBuffer<CynsdfRay>             gRays;
[[vk::binding(12, 0)]] RWStructuredBuffer<CynsdfRayHit>        gOutHits;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    uint idx = cynnlLinearThreadIndex(groupId, localId, 64u);
    if (idx >= pc.rayCount) {
        return;
    }
    CynnlInlineBuffers net;
    net.encodingSlices = gEncSlices;
    net.gridLevels = gGridLevels;
    net.encodingParamsFp16 = gEncParamsFp16;
    net.mlpLayers = gMlpLayers;
    net.mlpFp16 = gMlpFp16;
    net.coopLayers = gCoopLayers;
    net.coopWeights = gCoopWeights;
    net.coopBiases = gCoopBiases;

    CynsdfRaycastParams params;
    params.maxSteps = pc.maxSteps;
    params.useCoarseEarlyOut = pc.useCoarseEarlyOut;
    gOutHits[idx] = cynsdfRaycast(gDomain[0], gNnDesc[0], net, gCoarseGrid, gRays[idx], params);
}
