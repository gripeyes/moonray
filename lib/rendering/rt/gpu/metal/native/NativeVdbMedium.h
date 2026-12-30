// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "NativeVdbField.h"

struct VdbRuns
{
    const device float* density;
    float3 origin, direction;
    int3 block, stride;
    float3 boundary;
    float start, end;

    VdbRuns(const device Frame& frame, const device Medium& medium, float3 p, float3 wi,
            float begin, float finish)
        : density(frame.volumeGrids + medium.grid),
          origin(rowsTimes(medium.toLocal, p, 1.f) + float3(medium.gridCenter)),
          direction(rowsTimes(medium.toLocal, wi, 0.f)),
          start(begin),
          end(finish)
    {
        const float3 indexBlock = (origin + start * direction) * .125f;
        const bool3 negative = direction < 0.f;
        block = int3(select(floor(indexBlock), ceil(indexBlock) - 1.f, negative));
        stride = select(int3(1), int3(-1), negative);
        updateBoundary();
    }

    void updateBoundary()
    {
        const float3 plane = float3(block + select(int3(0), int3(1), direction > 0.f)) * 8.f;
        boundary = select(float3(kInfinity), (plane - origin) / direction, direction != 0.f);
    }

    bool next(thread float& begin, thread float& finish)
    {
        const device float* topology = density + as_type<uint>(density[kVolumeTopology]);
        bool active = false;
        while (start < end) {
            const bool occupied = sparseVoxel(topology, 8 * block) != 0.f;
            if (active && !occupied) {
                finish = start;
                return true;
            }
            if (!active && occupied) {
                begin = start;
                active = true;
            }
            const float edge = min(boundary.x, min(boundary.y, boundary.z));
            const bool3 crossing = boundary == edge;
            block += select(int3(0), stride, crossing);
            start = clamp(edge, start, end);
            updateBoundary();
        }
        finish = end;
        return active;
    }

    float sample(float t, uint mode) const
    {
        return sparseIndexSample(density, origin + t * direction, mode);
    }
};

inline float3 vdbShadow(const device Frame& frame, const device Medium& medium,
                        float3 p, float3 wi, float begin, float end, float jitter, uint depth, float time,
                        float3 prefixT = 1.f)
{
    p = vdbRayOrigin(frame, medium, p, time);
    VdbRuns runs(frame, medium, p, wi, begin, end);
    const float step = medium.shadowStep * float(max(1u, depth) - uint(depth > 1u));
    const float3 extinction(medium.extinction);
    const bool baked = medium.extinctionGrid >= 0;
    float3 transmittance = 1.f;
    while (runs.next(begin, end)) {
        float opticalLength = 0.f;
        float3 opticalDepth = 0.f;
        const float first = begin + step * jitter;
        const uint count = uint(ceil(max(0.f, (end - first) / step)));
        for (uint i = 0; i < count; ++i) {
            const float t = first + float(i) * step;
            if (t >= end) break;
            const float delta = runs.sample(t, 0u) * step;
            if (baked) {
                const float3 sigma = vdbRgbField(frame.volumeGrids + medium.extinctionGrid, p + t * wi);
                opticalDepth += sigma * delta;
            } else {
                opticalLength += delta;
                opticalDepth = extinction * opticalLength;
            }
            if (volumeLuminance(opticalDepth) > log(volumeLuminance(prefixT * transmittance) / .005f)) return 0.f;
        }
        transmittance *= exp(-opticalDepth);
        if (volumeLuminance(prefixT * transmittance) <= .005f) return 0.f;
    }
    return transmittance;
}

// CPU decoupledRayMarching samples at one jittered grid over each occupied
// run. Each sample represents the interval ending there. Scatter distance
// queries walk that same piecewise-constant field in optical coordinates.
struct VdbOpticalResult
{
    float opticalLength;
    float distance;
    bool opaque;
    bool occupied;
    float3 emission;
    float3 opticalDepth;
};

template<class Events>
inline VdbOpticalResult
vdbOptical(const device Frame& frame, const device Medium& medium, float3 p, float3 wi,
           float begin, float end, float jitter, uint depth, float time, thread Events& events, float3 prefixT,
           float target = kInfinity)
{
    p = vdbRayOrigin(frame, medium, p, time);
    VdbRuns runs(frame, medium, p, wi, begin, end);
    const float step = medium.step * float(max(1u, depth) - uint(depth > 1u));
    const float3 extinction(medium.extinction);
    const uint mode = depth == 0 ? medium.gridInterpolation : 0u;
    const bool baked = medium.extinctionGrid >= 0;
    const bool emissive = depth == 0 && medium.temperatureGrid >= 0;
    VdbOpticalResult result = {};
    while (runs.next(begin, end)) {
        result.occupied = true;
        const float first = begin + step * jitter;
        const uint count = uint(ceil(max(0.f, (end - first) / step)));
        float previous = begin;
        for (uint i = 0; i <= count; ++i) {
            if (volumeLuminance(prefixT * exp(-result.opticalDepth)) < .005f) {
                result.opaque = true;
                return result;
            }
            const float t = min(end, first + float(i) * step);
            const float density = runs.sample(t, mode);
            const float delta = t - previous;
            const float next = result.opticalLength + density * delta;
            if (density > 0.f && delta > 0.f) {
                result.distance = t;
                if (target < next) {
                    result.distance = previous + (target - result.opticalLength) / density;
                    return result;
                }
            }
            if (emissive && delta > 0.f) {
                const float3 temperature = vdbRgbField(frame.volumeGrids + medium.temperatureGrid, p + t * wi);
                const float3 emission = float3(medium.emission) * temperature;
                result.emission += exp(-result.opticalDepth) * emission * delta;
                if constexpr (Events::enabled) {
                    events.sample(t, prefixT * exp(-result.opticalDepth), emission * delta);
                }
            }
            const float3 sigma = baked
                ? vdbRgbField(frame.volumeGrids + medium.extinctionGrid, p + t * wi)
                : extinction;
            if constexpr (Events::enabled) {
                if (delta > 0.f) {
                    events.segment(previous, t, sigma * density, prefixT * exp(-result.opticalDepth));
                }
            }
            if (baked) result.opticalDepth += sigma * (density * delta);
            else result.opticalDepth = extinction * next;
            result.opticalLength = next;
            previous = t;
            if (t == end) break;
        }
    }
    return result;
}
