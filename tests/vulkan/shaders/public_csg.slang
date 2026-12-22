// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT
//
// Test only: same bindings as shaders/kernels/sdf_csg_eval.slang, but calling the public functions of
// cynsdf.slang that an application would use in its own shaders.

import cynsdf;

struct PushConstants {
    uint pointCount;
    uint instanceCount;
    uint computeNormals;
    float normalStepWorld;
    uint assetCount;
};

[[vk::push_constant]] ConstantBuffer<PushConstants> pc;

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
    float3 p = gPositions[idx].xyz;
    gOutNormalDist[idx] = float4(
        cynsdfEvalCsgNormalTetra(gAssets, pc.assetCount, gInstances, pc.instanceCount, p, pc.normalStepWorld),
        cynsdfEvalCsgDistance(gAssets, pc.assetCount, gInstances, pc.instanceCount, p, false));
}
