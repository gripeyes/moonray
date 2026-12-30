// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

constant bool kConvexMedia = kExtraFeatures & EXTRA_CONVEX_MEDIA;

inline bool convexMediumInterval(const device Frame& frame, const device Medium& medium,
                                 float3 origin, float3 direction,
                                 thread float& begin, thread float& end)
{
    const float3 p = origin + float3(medium.toLocal[3], medium.toLocal[7], medium.toLocal[11]);
    const device float* planes = frame.volumeGrids + medium.planeOffset;
    for (uint i = 0; i < medium.planeCount; ++i, planes += 4) {
        const float3 normal(planes[0], planes[1], planes[2]);
        const float offset = planes[3] - dot(normal, p);
        const float slope = dot(normal, direction);
        if (slope == 0.f) {
            if (offset <= 0.f) return false;
        } else if (slope > 0.f) {
            end = min(end, offset / slope);
        } else {
            begin = max(begin, offset / slope);
        }
        if (end - begin <= 1e-6f) return false;
    }
    return true;
}
