// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT
//
// Test only: cynsdfRaycast through buffer addresses, behind the bindings of sdf_csg_eval.slang (the
// rays take the place of the instances, the hits the place of the results).

import cynsdf;

struct PushConstants {
    uint rayCount;
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]] ConstantBuffer<PushConstants> pc;

[[vk::binding(0, 0)]] StructuredBuffer<CynsdfAssetGpuDesc> gAssets;
[[vk::binding(1, 0)]] StructuredBuffer<CynsdfRay>          gRays;
[[vk::binding(2, 0)]] StructuredBuffer<float4>             gUnused;
[[vk::binding(3, 0)]] RWStructuredBuffer<CynsdfRayHit>     gOutHits;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    uint idx = cynnlLinearThreadIndex(groupId, localId, 64u);
    if (idx >= pc.rayCount) {
        return;
    }
    CynsdfAssetGpuDesc asset = gAssets[0];
    CynsdfRaycastParams params;
    params.maxSteps = 192u;
    params.useCoarseEarlyOut = 1u;
    gOutHits[idx] = cynsdfRaycast(asset.domain, asset.nnDesc, asset.nnAddr,
                                  CynnlBytesAt(asset.domain.coarseGridAddr), gRays[idx], params);
}
