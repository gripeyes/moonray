// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

inline bool meshBounds(const device float* node, float3 p, float3 wi, float limit)
{
    float first = kLightEpsilon, last = limit;
    for (uint axis = 0; axis < 3; ++axis) {
        const float lower = node[axis];
        const float upper = node[axis + 3];
        if (wi[axis] == 0.f) {
            if (p[axis] < lower || p[axis] > upper) return false;
        } else {
            const float a = (lower - p[axis]) / wi[axis];
            const float b = (upper - p[axis]) / wi[axis];
            first = max(first, min(a, b));
            last = min(last, max(a, b));
        }
    }
    return first <= last;
}

inline LightSample hitMeshTree(const device Frame& frame, const device Light& light,
                               float3 p, float3 wi, float limit)
{
    const device float* table = frame.curves + light.meshStart;
    const device float* nodes = table + 10 * light.meshCount;
    const uint end = uint(nodes[6]);
    LightSample best = {};
    for (uint i = 0; i < end;) {
        const device float* node = nodes + 9 * i;
        if (!meshBounds(node, p, wi, limit)) {
            i = uint(node[6]);
            continue;
        }
        const uint first = uint(node[7]), count = uint(node[8]);
        for (uint j = first; j < first + count; ++j) {
            hitMeshTriangle(light, table, j, p, wi, limit, best);
        }
        ++i;
    }
    return best;
}
