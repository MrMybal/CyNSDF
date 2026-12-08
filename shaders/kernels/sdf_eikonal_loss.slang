// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT
//
// GPU split forward/backward loss kernel for CyNNL 0.4.0:
//   Computes exact analytical dL/dOut for surface-weighted Huber SDF loss + 4-point
//   regular tetrahedral Eikonal loss, matching src/core/eikonal_loss.cpp.

import cynnl;

struct EikonalLossPushConstants {
    uint sdfCount;
    uint eikonalCount;
    float huberDelta;
    float surfaceWeight;
    float surfaceBand;
    float eikonalWeight;
    float eikonalStep;
    float eikonalEpsilon;
};

[[vk::push_constant]] ConstantBuffer<EikonalLossPushConstants> pc;

[[vk::binding(0, 0)]] StructuredBuffer<float>   gPredictions;  // [sdfCount + 4*eikonalCount]
[[vk::binding(1, 0)]] StructuredBuffer<float>   gSdfTargets;   // [sdfCount]
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gDLdOut;       // [sdfCount + 4*eikonalCount]

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    uint tid = cynnlLinearThreadIndex(groupId, localId, 64u);
    uint totalTasks = pc.sdfCount + pc.eikonalCount;
    if (tid >= totalTasks) {
        return;
    }

    if (tid < pc.sdfCount) {
        float y = gPredictions[tid];
        float t = gSdfTargets[tid];
        float r = y - t;
        float ar = abs(r);
        float delta = max(pc.huberDelta, 1e-6);
        float band = max(pc.surfaceBand, 1e-6);
        float w = 1.0 + pc.surfaceWeight * exp(-abs(t) / band);
        float dLossDy = (ar <= delta) ? (r / delta) : ((r > 0.0) ? 1.0 : -1.0);
        gDLdOut[tid] = w * dLossDy / float(pc.sdfCount);
        return;
    }

    uint j = tid - pc.sdfCount;
    uint base = pc.sdfCount + 4u * j;
    float y0 = gPredictions[base + 0u];
    float y1 = gPredictions[base + 1u];
    float y2 = gPredictions[base + 2u];
    float y3 = gPredictions[base + 3u];

    float h = max(pc.eikonalStep, 1e-6);
    float inv4h = 1.0 / (4.0 * h);
    float gx = ( y0 - y1 - y2 + y3) * inv4h;
    float gy = (-y0 - y1 + y2 + y3) * inv4h;
    float gz = (-y0 + y1 - y2 + y3) * inv4h;

    float normSq = gx * gx + gy * gy + gz * gz;
    float normSmooth = sqrt(normSq + max(pc.eikonalEpsilon, 1e-12));
    float diff = normSmooth - 1.0;

    float prefactor = (2.0 * pc.eikonalWeight / float(pc.eikonalCount)) * inv4h;
    float scale = prefactor * (diff / normSmooth);

    gDLdOut[base + 0u] = scale * ( gx - gy - gz);
    gDLdOut[base + 1u] = scale * (-gx - gy + gz);
    gDLdOut[base + 2u] = scale * (-gx + gy - gz);
    gDLdOut[base + 3u] = scale * ( gx + gy + gz);
}
