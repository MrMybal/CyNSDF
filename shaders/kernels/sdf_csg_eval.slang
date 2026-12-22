// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

import cynsdf;

struct CsgPushConstants {
    uint pointCount;
    uint instanceCount;
    uint computeNormals;
    float normalStepWorld;
    uint assetCount;
};

[[vk::push_constant]] ConstantBuffer<CsgPushConstants> pc;

[[vk::binding(0, 0)]] StructuredBuffer<CynsdfAssetGpuDesc> gAssets;
[[vk::binding(1, 0)]] StructuredBuffer<CynsdfCsgInstance>  gInstances;
[[vk::binding(2, 0)]] StructuredBuffer<float4>             gPositions;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4>           gOutNormalDist;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    uint idx = cynnlLinearThreadIndex(groupId, localId, 64u);
    if (idx >= pc.pointCount) {
        return;
    }

    float3 pWorld = gPositions[idx].xyz;
    float h = max(pc.normalStepWorld, 1e-5);
    uint numIters = (pc.computeNormals != 0u) ? 5u : 1u;

    float dCenter = 0.0;
    float3 grad = float3(0.0, 0.0, 0.0);

    // Single cynnlEvalInline call site across center + 4 tetrahedral normal vertices
    for (uint iter = 0u; iter < numIters; ++iter) {
        float3 q = (iter == 0u) ? pWorld : (pWorld + cynsdfTetraOffset(iter - 1u) * h);
        float d = cynsdfEvalCsgDistance(gAssets, pc.assetCount, gInstances, pc.instanceCount, q, false);
        if (iter == 0u) {
            dCenter = d;
        } else {
            grad += cynsdfTetraOffset(iter - 1u) * d;
        }
    }

    float3 n = float3(0.0, 1.0, 0.0);
    if (pc.computeNormals != 0u) {
        float len = length(grad);
        n = (len > 1e-12) ? (grad / len) : float3(0.0, 1.0, 0.0);
    }
    gOutNormalDist[idx] = float4(n, dCenter);
}
