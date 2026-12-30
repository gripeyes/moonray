// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

constant bool kMediaOverlap = kExtraFeatures & EXTRA_MEDIA_OVERLAP;

// Shadow attenuation for SUM is the integral of each active extinction.
inline float3 overlapShadow(const device Frame& frame, float3 p, float3 wi,
                            float begin, float end, uint mask)
{
    float3 opticalDepth = 0.f;
    for (uint i = 0; i < frame.mediumCount; ++i) {
        const device Medium& medium = frame.media[i];
        float entry = begin, exit = end;
        if (mediumInterval(medium, p, wi, mask, entry, exit)) {
            opticalDepth += float3(medium.extinction) * (exit - entry);
        }
    }
    const float3 tr = exp(-opticalDepth);
    return luma(tr) > .005f ? tr : float3(0.f);
}

// In SUM mode each interval uses the extinction and emission of all
// media active there. Process intervals front to back so other volumes
// also attenuate the light emitted by the interval.
inline float3 integrateOverlap(const device Frame& frame, float3 p, float3 wi,
                               float start, float stop, uint mask, thread float3& transmittance)
{
    float2 bounds[kMaxNativeMedia];
    uint ids[kMaxNativeMedia];
    uint count = 0;
    float begin = stop;
    for (uint i = 0; i < frame.mediumCount; ++i) {
        float entry = start, exit = stop;
        if (mediumInterval(frame.media[i], p, wi, mask, entry, exit)) {
            bounds[count] = float2(entry, exit);
            ids[count++] = i;
            begin = min(begin, entry);
        }
    }

    float3 radiance = 0.f;
    while (begin < stop) {
        float end = stop;
        float3 extinction = 0.f, emission = 0.f;
        for (uint j = 0; j < count; ++j) {
            if (begin >= bounds[j].y) continue;
            if (begin < bounds[j].x) {
                end = min(end, bounds[j].x);
            } else {
                end = min(end, bounds[j].y);
                const device Medium& medium = frame.media[ids[j]];
                extinction += float3(medium.extinction);
                emission += float3(medium.emission);
            }
        }
        const float3 tau = extinction * (end - begin);
        const float3 tr = exp(-tau);
        const float3 integral = select((1.f - tr) / max(extinction, 1e-6f),
                                       (end - begin) * (1.f - .5f * tau), tau < 1e-3f);
        radiance += transmittance * emission * select(float3(0.f), integral, extinction > 1e-6f);
        transmittance *= tr;
        begin = end;
    }
    return radiance;
}
