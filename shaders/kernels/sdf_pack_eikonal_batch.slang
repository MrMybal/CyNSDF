// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT
//
// GPU-side batch packer for VkSdfBaker: gathers `sdfCount` samples from the GPU-resident
// stratified dataset pool and appends `4 * eikonalCount` regular tetrahedral vertices.

import cynnl;

struct PackPushConstants {
    uint poolCount;
    uint sdfCount;
    uint eikonalCount;
    uint seedLo;
    uint seedHi;
    float eikonalStep;
    uint pad0;
    uint pad1;
};

[[vk::push_constant]] ConstantBuffer<PackPushConstants> pc;

[[vk::binding(0, 0)]] StructuredBuffer<float>   gPoolPoints;   // [poolCount * 3]
[[vk::binding(1, 0)]] StructuredBuffer<float>   gPoolTargets;  // [poolCount]
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gBatchInputs;  // [(sdfCount + 4*eikonalCount) * 3]
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gBatchTargets; // [sdfCount]

float hashToUnitFloat(uint v) {
    return float(cynnlPcgHash(v) >> 8u) * (1.0 / 16777216.0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    uint tid = cynnlLinearThreadIndex(groupId, localId, 64u);
    uint totalTasks = pc.sdfCount + pc.eikonalCount;
    if (tid >= totalTasks) {
        return;
    }

    uint gSeed = cynnlGatherSeed(pc.seedLo, pc.seedHi);

    if (tid < pc.sdfCount) {
        uint srcIdx = cynnlGatherIndexFromSeed(gSeed, tid, pc.poolCount);
        gBatchInputs[3u * tid + 0u] = gPoolPoints[3u * srcIdx + 0u];
        gBatchInputs[3u * tid + 1u] = gPoolPoints[3u * srcIdx + 1u];
        gBatchInputs[3u * tid + 2u] = gPoolPoints[3u * srcIdx + 2u];
        gBatchTargets[tid] = gPoolTargets[srcIdx];
        return;
    }

    uint j = tid - pc.sdfCount;
    float3 center;
    if ((j & 1u) == 0u) {
        uint srcIdx = cynnlGatherIndexFromSeed(gSeed ^ 0xA5A55A5Au, j, pc.poolCount);
        center = float3(
            gPoolPoints[3u * srcIdx + 0u],
            gPoolPoints[3u * srcIdx + 1u],
            gPoolPoints[3u * srcIdx + 2u]);
    } else {
        uint h0 = gSeed ^ (j * 3u + 17u);
        center = float3(
            hashToUnitFloat(h0),
            hashToUnitFloat(h0 + 1u),
            hashToUnitFloat(h0 + 2u));
    }

    float h = pc.eikonalStep;
    float lo = clamp(h, 1e-6, 0.49);
    float3 c = clamp(center, float3(lo, lo, lo), float3(1.0 - lo, 1.0 - lo, 1.0 - lo));

    uint baseSample = pc.sdfCount + 4u * j;
    float3 offs[4] = {
        float3( h, -h, -h),
        float3(-h, -h,  h),
        float3(-h,  h, -h),
        float3( h,  h,  h)
    };
    [unroll]
    for (uint m = 0u; m < 4u; ++m) {
        uint s = baseSample + m;
        float3 v = c + offs[m];
        gBatchInputs[3u * s + 0u] = v.x;
        gBatchInputs[3u * s + 1u] = v.y;
        gBatchInputs[3u * s + 2u] = v.z;
    }
}
