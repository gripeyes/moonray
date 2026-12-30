// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace moonray {
namespace native {

inline float2 deepRaster(const device Frame& frame, const device float* layers, uint pixel)
{
    const device float* record = layers + pixel * frame.layerFloats + frame.deepOffset - 1;
    return float2(record[kDeepSurfaceRaster], record[kDeepSurfaceRaster + 1]);
}

inline void recordDeepSurface(const device Frame& frame, device float* pixel,
                              thread const Hit& hit, float rayZ)
{
    device float* record = pixel + frame.deepOffset - 1;
    const float3 geometric = hit.entering ? hit.ng : -hit.ng;
    record[0] = hit.distance;
    record[1] = rayZ;
    record[2] = geometric.x;
    record[3] = geometric.y;
    record[4] = geometric.z;

    // Scene preparation appends the storage description after the visible AOVs.
    const device Layer& ids = frame.layers[frame.layerCount];
    for (uint i = 0; i < ids.channels; ++i) {
        record[kDeepSurfaceHitFloats + i] = readPrimvar(frame, hit, ids.attribute + i, 1).x;
    }
}

} // namespace native
} // namespace moonray
