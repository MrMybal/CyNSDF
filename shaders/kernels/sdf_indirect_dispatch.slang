// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

struct IndirectPushConstants {
    uint maxCount;
    uint groupSize;
    uint maxGroupsX;
    uint pad0;
};

[[vk::push_constant]] ConstantBuffer<IndirectPushConstants> pc;

[[vk::binding(0, 0)]] StructuredBuffer<uint>   gCountIn;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gDispatchArgs; // {x, y, z}

[shader("compute")]
[numthreads(1, 1, 1)]
void main() {
    uint n = min(gCountIn[0], pc.maxCount);
    uint groups = (n + pc.groupSize - 1u) / pc.groupSize;
    if (groups == 0u) {
        gDispatchArgs[0] = 0u;
        gDispatchArgs[1] = 1u;
        gDispatchArgs[2] = 1u;
        return;
    }
    uint maxX = max(pc.maxGroupsX, 1u);
    if (groups <= maxX) {
        gDispatchArgs[0] = groups;
        gDispatchArgs[1] = 1u;
        gDispatchArgs[2] = 1u;
    } else {
        uint y = (groups + maxX - 1u) / maxX;
        uint x = (groups + y - 1u) / y;
        gDispatchArgs[0] = x;
        gDispatchArgs[1] = y;
        gDispatchArgs[2] = 1u;
    }
}
