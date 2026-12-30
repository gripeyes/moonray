// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

struct HomogeneousIntervals
{
    float2 bounds[kMaxNativeMedia];
    float begin;
    float stop;

    HomogeneousIntervals(const device Frame& frame, float3 p, float3 wi,
                         float start, float limit, uint mask) : begin(limit), stop(limit)
    {
        for (uint i = 0; i < frame.mediumCount; ++i) {
            float entry = start, exit = limit;
            if (mediumInterval(frame, frame.media[i], p, wi, mask, entry, exit)) {
                bounds[i] = float2(entry, exit);
                begin = min(begin, entry);
            } else {
                bounds[i] = float2(limit);
            }
        }
    }

    uint next(uint count, thread float& entry, thread float& exit)
    {
        entry = begin;
        exit = stop;
        uint active = 0u;
        for (uint i = 0; i < count; ++i) {
            if (entry >= bounds[i].y) continue;
            if (entry < bounds[i].x) {
                exit = min(exit, bounds[i].x);
            } else {
                active |= 1u << i;
                exit = min(exit, bounds[i].y);
            }
        }
        begin = exit;
        return active;
    }
};

inline int dominantMedium(const device Frame& frame, uint active)
{
    float largest = -1.f;
    int selected = -1;
    for (uint i = 0; i < frame.mediumCount; ++i) {
        if (!(active & (1u << i))) continue;
        const device Medium& medium = frame.media[i];
        const float amount = volumeLuminance(float3(medium.extinction));
        // CPU volume IDs for root media follow the layer assignment order.
        if (amount > largest ||
            (amount == largest && medium.assignment < frame.media[selected].assignment)) {
            largest = amount;
            selected = int(i);
        }
    }
    return selected;
}

// CPU RND samples the active volumes in assignment order, with
// probabilities proportional to each volume's extinction luminance.
inline uint randomMedium(const device Frame& frame, uint active, float u, thread float& weight)
{
    float3 total = 0.f;
    for (uint i = 0; i < frame.mediumCount; ++i) {
        if (active & (1u << i)) total += float3(frame.media[i].extinction);
    }
    const float luminance = volumeLuminance(total);
    if (luminance <= 0.f) return ctz(active);

    float3 cumulative = 0.f;
    for (uint i = 0; i < frame.mediumCount; ++i) {
        if (!(active & (1u << i))) continue;
        const float3 extinction(frame.media[i].extinction);
        cumulative += extinction;
        if (u < volumeLuminance(cumulative) / luminance) {
            weight = luminance / volumeLuminance(extinction);
            return i;
        }
    }
    return ctz(active);
}

// Shadow attenuation for SUM is the integral of each active extinction.
inline float3 overlapShadow(const device Frame& frame, float3 p, float3 wi,
                            float begin, float end, uint mask, Random rng)
{
    float3 opticalDepth = 0.f;
    if (frame.volumeOverlapMode != VOLUME_SUM) {
        HomogeneousIntervals intervals(frame, p, wi, begin, end, mask);
        while (intervals.begin < end) {
            float entry, exit;
            const uint active = intervals.next(frame.mediumCount, entry, exit);
            if (!active) continue;
            float weight = 1.f;
            const uint selected = frame.volumeOverlapMode == VOLUME_RND
                ? randomMedium(frame, active, rng.pair().x, weight)
                : uint(dominantMedium(frame, active));
            opticalDepth += float3(frame.media[selected].extinction) * weight * (exit - entry);
        }
    } else {
        for (uint i = 0; i < frame.mediumCount; ++i) {
            const device Medium& medium = frame.media[i];
            float entry = begin, exit = end;
            if (mediumInterval(frame, medium, p, wi, mask, entry, exit)) {
                opticalDepth += float3(medium.extinction) * (exit - entry);
            }
        }
    }
    const float3 tr = exp(-opticalDepth);
    return volumeLuminance(tr) > .005f ? tr : float3(0.f);
}

// In SUM mode each interval uses the extinction and emission of all
// media active there. Process intervals front to back so other volumes
// also attenuate the light emitted by the interval.
template<class Trace, class Events>
inline float3 integrateOverlap(const device Frame& frame, const device Tile* tiles,
                               const device HitGroupData* records, thread const Trace& tracer,
                               float3 p, float3 wi, float start, float stop, uint mask,
                               float time, uint depth, uint nonMirror, Random rng,
                               thread float3& transmittance, thread bool& scattered, thread Events& events)
{
    HomogeneousIntervals intervals(frame, p, wi, start, stop, mask);
    const bool sampleScattering = !scattered;
    scattered |= intervals.begin < stop;
    float3 radiance = 0.f;
    Random selectionRng{rng.index, mixBits(rng.key ^ 0x7d1u), rng.dimension};
    for (uint segment = 0; intervals.begin < stop; ++segment) {
        float begin, end;
        uint active = intervals.next(frame.mediumCount, begin, end);
        if (!active) continue;
        float weight = 1.f;
        const uint chosen = frame.volumeOverlapMode == VOLUME_RND
            ? randomMedium(frame, active, selectionRng.pair().x, weight)
            : uint(dominantMedium(frame, active));
        const int assignment = int(frame.media[chosen].assignment);
        if (frame.volumeOverlapMode != VOLUME_SUM) active = 1u << chosen;

        float3 extinction = 0.f, emission = 0.f, scattering = 0.f, anisotropy = 0.f;
        for (uint j = 0; j < frame.mediumCount; ++j) {
            if (!(active & (1u << j))) continue;
            const device Medium& medium = frame.media[j];
            const float3 sigmaT = float3(medium.extinction) * weight;
            const float3 sigmaS = sigmaT * float3(medium.albedo);
            extinction += sigmaT;
            scattering += sigmaS;
            anisotropy += sigmaS * medium.g;
            emission += float3(medium.emission) * weight;
        }
        if constexpr (Events::enabled) {
            events.segment(begin, end, extinction, transmittance);
        }
        const float3 tau = extinction * (end - begin);
        const float3 tr = exp(-tau);
        const float3 integral = select((1.f - tr) / max(extinction, 1e-6f),
                                       (end - begin) * (1.f - .5f * tau), tau < 1e-3f);
        radiance += transmittance * emission * select(float3(0.f), integral, extinction > 1e-6f);
        const float totalScattering = volumeLuminance(scattering);
        if (sampleScattering && assignment >= 0 && totalScattering > 0.f) {
            const float g = volumeLuminance(anisotropy) / totalScattering;
            const Random segmentRng{rng.index, mixBits(rng.key ^ segment), rng.dimension};
            radiance += transmittance * singleScatter(frame, tiles, records, tracer, nullptr, p, wi,
                begin, end, time, nonMirror, segmentRng, end - begin, 0.f, depth,
                assignment, extinction, scattering, g, transmittance, events);
        }
        transmittance *= tr;
        begin = end;
    }
    return radiance;
}


template<class Trace>
inline float3 integrateOverlap(const device Frame& frame, const device Tile* tiles,
                               const device HitGroupData* records, thread const Trace& tracer,
                               float3 p, float3 wi, float start, float stop, uint mask,
                               float time, uint depth, uint nonMirror, Random rng,
                               thread float3& transmittance, thread bool& scattered)
{
    NullVolumeEvents events;
    return integrateOverlap(frame, tiles, records, tracer, p, wi, start, stop, mask,
                            time, depth, nonMirror, rng, transmittance, scattered, events);
}
