// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shadow attenuation for SUM is the integral of each active extinction.
inline float3 overlapShadow(const device Frame& frame, float3 p, float3 wi,
                            float begin, float end, uint mask)
{
    float3 opticalDepth = 0.f;
    for (uint i = 0; i < frame.mediumCount; ++i) {
        const device Medium& medium = frame.media[i];
        float entry = begin, exit = end;
        if (mediumInterval(frame, medium, p, wi, mask, entry, exit)) {
            opticalDepth += float3(medium.extinction) * (exit - entry);
        }
    }
    const float3 tr = exp(-opticalDepth);
    return volumeLuminance(tr) > .005f ? tr : float3(0.f);
}

// In SUM mode each interval uses the extinction and emission of all
// media active there. Process intervals front to back so other volumes
// also attenuate the light emitted by the interval.
template<class Trace>
inline float3 integrateOverlap(const device Frame& frame, const device Tile* tiles,
                               const device HitGroupData* records, thread const Trace& tracer,
                               float3 p, float3 wi, float start, float stop, uint mask,
                               float time, uint depth, uint nonMirror, Random rng,
                               thread float3& transmittance, thread bool& scattered)
{
    float2 bounds[kMaxNativeMedia];
    uint ids[kMaxNativeMedia];
    uint count = 0;
    float begin = stop;
    for (uint i = 0; i < frame.mediumCount; ++i) {
        float entry = start, exit = stop;
        if (mediumInterval(frame, frame.media[i], p, wi, mask, entry, exit)) {
            bounds[count] = float2(entry, exit);
            ids[count++] = i;
            begin = min(begin, entry);
        }
    }

    const bool sampleScattering = !scattered;
    scattered |= count != 0;
    float3 radiance = 0.f;
    for (uint segment = 0; begin < stop; ++segment) {
        float end = stop;
        float3 extinction = 0.f, emission = 0.f, scattering = 0.f, anisotropy = 0.f;
        float dominant = 0.f;
        int assignment = -1;
        for (uint j = 0; j < count; ++j) {
            if (begin >= bounds[j].y) continue;
            if (begin < bounds[j].x) {
                end = min(end, bounds[j].x);
            } else {
                end = min(end, bounds[j].y);
                const device Medium& medium = frame.media[ids[j]];
                const float3 sigmaT(medium.extinction);
                const float3 sigmaS = sigmaT * float3(medium.albedo);
                extinction += sigmaT;
                scattering += sigmaS;
                anisotropy += sigmaS * medium.g;
                emission += float3(medium.emission);
                const float amount = volumeLuminance(sigmaT);
                // CPU volume IDs for root media follow layer assignment order.
                const int candidateAssignment = int(medium.assignment);
                if (amount > dominant || (amount == dominant && candidateAssignment < assignment)) {
                    dominant = amount;
                    assignment = candidateAssignment;
                }
            }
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
                assignment, extinction, scattering, g);
        }
        transmittance *= tr;
        begin = end;
    }
    return radiance;
}
