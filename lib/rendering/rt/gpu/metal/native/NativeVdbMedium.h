// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

constant bool kVdbMedium = kExtraFeatures & EXTRA_VDB_MEDIUM;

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
        const device float* topology = density + as_type<uint>(density[15]);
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
                        float3 p, float3 wi, float begin, float end, float jitter, uint depth)
{
    VdbRuns runs(frame, medium, p, wi, begin, end);
    const float step = medium.shadowStep * float(max(1u, depth) - uint(depth > 1u));
    const float3 extinction(medium.extinction);
    float3 transmittance = 1.f;
    while (runs.next(begin, end)) {
        float opticalLength = 0.f;
        const float first = begin + step * jitter;
        const uint count = uint(ceil(max(0.f, (end - first) / step)));
        for (uint i = 0; i < count; ++i) {
            const float t = first + float(i) * step;
            if (t >= end) break;
            opticalLength += runs.sample(t, 0u) * step;
            if (volumeLuminance(extinction * opticalLength) > log(volumeLuminance(transmittance) / .005f)) return 0.f;
        }
        transmittance *= exp(-extinction * opticalLength);
        if (volumeLuminance(transmittance) <= .005f) return 0.f;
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
};

inline VdbOpticalResult
vdbOptical(const device Frame& frame, const device Medium& medium, float3 p, float3 wi,
           float begin, float end, float jitter, uint depth, float target = kInfinity)
{
    VdbRuns runs(frame, medium, p, wi, begin, end);
    const float step = medium.step * float(max(1u, depth) - uint(depth > 1u));
    const float3 extinction(medium.extinction);
    const uint mode = depth == 0 ? medium.gridInterpolation : 0u;
    const bool emissive = depth == 0 && medium.temperatureGrid >= 0;
    VdbOpticalResult result = {};
    while (runs.next(begin, end)) {
        result.occupied = true;
        const float first = begin + step * jitter;
        const uint count = uint(ceil(max(0.f, (end - first) / step)));
        float previous = begin;
        for (uint i = 0; i <= count; ++i) {
            if (volumeLuminance(exp(-extinction * result.opticalLength)) < .005f) {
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
                const float3 temperature = vdbTemperature(frame.volumeGrids + medium.temperatureGrid, p + t * wi);
                result.emission += exp(-extinction * result.opticalLength) * float3(medium.emission) * temperature * delta;
            }
            result.opticalLength = next;
            previous = t;
            if (t == end) break;
        }
    }
    return result;
}
