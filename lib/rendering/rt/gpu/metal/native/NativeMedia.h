// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace moonray {
namespace native {

constant bool kMedia = kExtraFeatures & EXTRA_MEDIA;

#include "NativeConvexMedium.h"
#include "NativeVdbMotion.h"

// The CPU finds a VDB through the box around its active voxels, on a ray without an end.
inline bool hitsVdbProxy(const device Frame& frame, const device Medium& m, float3 p, float3 d, float nearT)
{
    const device float* grid = frame.volumeGrids + m.grid;
    const device float* topology = grid + as_type<uint>(grid[kVolumeTopology]);
    float entry = -kInfinity, exit = kInfinity;
    for (uint i = 0; i != 3; ++i) {
        const float lower = topology[kTopologyLower + i] - m.gridCenter[i];
        const float upper = topology[kTopologyUpper + i] - m.gridCenter[i];
        if (d[i] == 0.f) {
            if (p[i] < lower || p[i] > upper) return false;
        } else {
            const float a = (lower - p[i]) / d[i], b = (upper - p[i]) / d[i];
            entry = max(entry, min(a, b));
            exit = min(exit, max(a, b));
        }
    }
    return exit >= max(entry, nearT);
}

// Keep metric distances when the primitive transform contains scale.
inline bool mediumInterval(const device Frame& frame, const device Medium& m, float3 origin, float3 dir, uint mask,
                           thread float& begin, thread float& end, float time = 0.f)
{
    if (!(m.visibility & mask)) return false;
    if (kConvexMedia && m.planeCount) return convexMediumInterval(frame, m, origin, dir, begin, end);
    if (kVdbMedium && m.grid >= 0) origin = vdbRayOrigin(frame, m, origin, time);
    const float3 p = rowsTimes(m.toLocal, origin, 1.f);
    const float3 d = rowsTimes(m.toLocal, dir, 0.f);
    const float3 extent(m.halfSize);
    if (kVdbMedium && m.grid >= 0 && !hitsVdbProxy(frame, m, p, d, begin)) return false;
    for (uint i = 0; i != 3; ++i) {
        if (d[i] == 0.f) {
            if (abs(p[i]) >= extent[i]) return false;
        } else {
            const float a = (-extent[i] - p[i]) / d[i], b = (extent[i] - p[i]) / d[i];
            begin = max(begin, min(a, b));
            end = min(end, max(a, b));
        }
    }
    return end - begin > 1e-6f;
}

// scene_rdl2::math::luminance is used for volume opacity and for selecting
// the representative assignment and phase in overlapping CPU volumes.
inline float volumeLuminance(float3 color)
{
    return dot(color, float3(.299f, .587f, .114f));
}

#include "NativeVolumeEvents.h"
#include "NativeVdbMedium.h"

constant bool kMediaOverlap = kExtraFeatures & EXTRA_MEDIA_OVERLAP;

inline float3 overlapShadow(const device Frame& frame, float3 p, float3 wi,
                            float begin, float end, uint mask, Random rng, uint depth, float time);

inline float3 mediumT(const device Frame& frame, float3 origin, float3 direction,
                      float begin, float end, uint mask, Random rng, uint depth, float time)
{
    if (!kMedia || !frame.mediumCount) return 1.f;
    if (kMediaOverlap) return overlapShadow(frame, origin, direction, begin, end, mask, rng, depth, time);
    const device Medium& m = frame.media[0];
    if (!mediumInterval(frame, m, origin, direction, mask, begin, end, time)) return 1.f;
    if (kVdbMedium && m.grid >= 0) return vdbShadow(frame, m, origin, direction, begin, end, rng.pair().x, depth, time);
    const float3 tr = exp(-float3(m.extinction) * (end - begin));
    return volumeLuminance(tr) > 1.f - .995f ? tr : float3(0.f);
}

inline float3 shadowMedium(const device Frame& frame, float3 p, thread const LightSample& s,
                           float nearT, Random rng, uint depth, float time = 0.f)
{
    return mediumT(frame, p, s.direction, nearT, s.distance * kShadowEnd, 1u << 1, rng, depth, time);
}

template<class Trace, class Events>
inline float3 singleScatter(const device Frame& frame, const device Tile* tiles, const device HitGroupData* records,
                            thread const Trace& tracer, const device Medium* grid, float3 origin, float3 direction,
                            float begin, float end, float time, uint nonMirror, Random rng,
                            float length, float jitter, uint depth, int assignmentId,
                            float3 sigmaT, float3 sigmaS, float anisotropy,
                            float3 prefixT, thread Events& events)
{
    const device Assignment& assignment = frame.assignments[assignmentId];
    const uint samples = nonMirror ? 1u : frame.volumeSamples * frame.lightSamples;
    if (!samples || !assignment.lightCount || maxOf(sigmaS) <= 0.f || !(length > 0.f)) return 0.f;

    // Sample a truncated exponential at the least extinct scattering channel.
    // In the RGB weight, cancel its exponential against the distance PDF.
    const float3 rates = select(float3(kInfinity), sigmaT, sigmaS > 0.f);
    const float rate = min(rates.x, min(rates.y, rates.z));
    const bool exponential = rate * length >= 1e-3f;
    const float cdfEnd = exponential ? 1.f - exp(-rate * length) : 0.f;
    const float integral = exponential ? cdfEnd / rate : length;
    const float3 residual = exponential ? max(sigmaT - rate, 0.f) : sigmaT;
    const float g = abs(anisotropy) <= 1e-3f ? 0.f : anisotropy;
    const float phaseScale = .25f * kInvPi * (1.f - g * g);
    float3 result = 0.f;
    NullVolumeEvents distanceEvents;
    for (uint i = 0; i < samples; ++i) {
        const float u = rng.pair().x;
        const float q = u * cdfEnd;
        // The small-q inverse avoids the cancellation in log(1 - q).
        const float offset = exponential
            ? (q < 1e-3f ? q * (1.f + q * (.5f + q / 3.f)) : -log(1.f - q)) / rate
            : u * length;
        const float distance = kVdbMedium && grid
            ? vdbOptical(frame, *grid, origin, direction, begin, end, jitter, depth, time, distanceEvents, prefixT, offset).distance
            : begin + offset;
        const float3 p = origin + distance * direction;
        const float3 scatterWeight = sigmaS * integral * exp(-residual * offset);
        float3 scatterSources = 0.f;
        for (uint j = 0; j < assignment.lightCount; ++j) {
            const device Light& light = frame.lights[frame.lightLists[assignment.firstLight + j]];
            LightSample s = sampleLight(frame, tiles, light, p, rng.pair(), time, float3(0.f));
            if (!(s.pdf > 0.f) || !isfinite(s.pdf)) continue;
            if (assignment.filtered) {
                const uint chain = frame.lightLists[assignment.firstLight + assignment.lightCount + j];
                const Random filter = {rng.index, mixBits(rng.key ^ rng.dimension ^ 0xc003u), 0u};
                s.radiance *= filterLight(frame, tiles, chain, p, s, 0u, 0u, light, time, filter);
            }
            if (!any(s.radiance != 0.f)) continue;

            // VolumePhase::eval uses wo = -direction and +2*g*dot(wo, wi).
            const float cosine = clamp(dot(direction, s.direction), -1.f, 1.f);
            const float denom = 1.f + g * g - 2.f * g * cosine;
            if (denom <= kLightEpsilon) continue;
            const float phase = phaseScale / (denom * sqrt(denom));
            const float passes = unshadowed(frame, tiles, records, tracer, p, s, 0.f, assignmentId, light);
            if (!(passes > 0.f)) continue;
            const float3 attenuation = shadowMedium(frame, p, s, 0.f,
                Random{rng.index, mixBits(rng.key ^ rng.dimension ^ 0xc004u), 0u}, depth + 1u, time);
            result += scatterWeight * attenuation * s.radiance * (phase * passes / s.pdf);
            if constexpr (Events::enabled) {
                scatterSources += attenuation * s.radiance * (phase * passes / s.pdf);
            }
        }
        if constexpr (Events::enabled) {
            if (any(scatterSources != 0.f)) {
                const float inversePdf = exponential ? integral * exp(rate * offset) : integral;
                events.sample(distance, prefixT * exp(-sigmaT * offset),
                              sigmaS * scatterSources * (inversePdf / float(samples)));
            }
        }
    }
    return result / float(samples);
}

template<class Trace, class Events>
inline float3 integrateMedium(const device Frame& frame, const device Tile* tiles,
                              const device HitGroupData* records, thread const Trace& tracer,
                              const device Medium& medium, float3 origin, float3 direction,
                              float begin, float end, float time, uint depth, uint nonMirror,
                              Random rng, thread float3& transmittance, thread bool& scattered,
                              thread Events& events, float3 prefixT = 1.f)
{
    const float3 sigma(medium.extinction);
    const bool grid = kVdbMedium && medium.grid >= 0;
    const float jitter = grid ? rng.pair().x : .5f;
    const VdbOpticalResult optical = grid
        ? vdbOptical(frame, medium, origin, direction, begin, end, jitter, depth, time, events, prefixT)
        : VdbOpticalResult{end - begin, 0.f, false, true, float3(0.f), sigma * (end - begin)};
    const float3 opticalDepth = optical.opticalDepth;
    transmittance = optical.opaque ? float3(0.f) : exp(-opticalDepth);
    float3 radiance = optical.emission;
    if (!grid) {
        if constexpr (Events::enabled) {
            events.segment(begin, end, sigma, prefixT);
        }
        const float3 integrated = select((1.f - transmittance) / max(sigma, 1e-6f),
            (end - begin) * (1.f - 0.5f * opticalDepth), opticalDepth < 1e-3f);
        radiance = float3(medium.emission) * select(float3(0.f), integrated, sigma > 1e-6f);
    }
    if (!scattered && optical.occupied) {
        scattered = true;
        radiance += singleScatter(frame, tiles, records, tracer, grid ? &medium : nullptr,
            origin, direction, begin, end, time, nonMirror, rng, optical.opticalLength, jitter,
            depth, medium.assignment, sigma, sigma * float3(medium.albedo), medium.g, prefixT, events);
    }
    return radiance;
}

template<class Trace>
inline float3 integrateMedium(const device Frame& frame, const device Tile* tiles,
                              const device HitGroupData* records, thread const Trace& tracer,
                              const device Medium& medium, float3 origin, float3 direction,
                              float begin, float end, float time, uint depth, uint nonMirror,
                              Random rng, thread float3& transmittance, thread bool& scattered)
{
    NullVolumeEvents events;
    return integrateMedium(frame, tiles, records, tracer, medium, origin, direction, begin, end,
                           time, depth, nonMirror, rng, transmittance, scattered, events);
}

#include "NativeMediaOverlap.h"

} // namespace native
} // namespace moonray
