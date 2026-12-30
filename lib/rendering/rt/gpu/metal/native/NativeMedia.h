// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace moonray {
namespace native {

constant bool kMedia = kExtraFeatures & EXTRA_MEDIA;

// Keep metric distances when the primitive transform contains scale.
inline bool mediumInterval(const device Medium& m, float3 origin, float3 dir, uint mask,
                           thread float& begin, thread float& end)
{
    if (!(m.visibility & mask)) return false;
    const float3 p = rowsTimes(m.toLocal, origin, 1.f);
    const float3 d = rowsTimes(m.toLocal, dir, 0.f);
    const float3 extent(m.halfSize);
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

inline float3 mediumT(const device Frame& frame, float3 origin, float3 direction,
                      float begin, float end, uint mask)
{
    if (!kMedia || !frame.mediumCount) return 1.f;
    const device Medium& m = frame.media[0];
    if (!mediumInterval(m, origin, direction, mask, begin, end)) return 1.f;
    const float3 tr = exp(-float3(m.extinction) * (end - begin));
    return luma(tr) > 1.f - .995f ? tr : float3(0.f);
}

inline float3 shadowMedium(const device Frame& frame, float3 p, thread const LightSample& s, float nearT)
{
    return mediumT(frame, p, s.direction, nearT, s.distance * kShadowEnd, 1u << 1);
}

template<class Trace>
inline float3 singleScatter(const device Frame& frame, const device Tile* tiles, const device HitGroupData* records,
                            thread const Trace& tracer, const device Medium& medium, float3 origin, float3 direction,
                            float begin, float end, float time, uint nonMirror, Random rng)
{
    const device Assignment& assignment = frame.assignments[medium.assignment];
    const uint samples = nonMirror ? 1u : frame.volumeSamples * frame.lightSamples;
    const float3 sigmaT(medium.extinction);
    const float3 sigmaS = sigmaT * float3(medium.albedo);
    if (!samples || !assignment.lightCount || maxOf(sigmaS) <= 0.f || !(end > begin)) return 0.f;

    // Sample a truncated exponential at the least extinct scattering channel.
    // In the RGB weight, cancel its exponential against the distance PDF.
    const float length = end - begin;
    const float3 rates = select(float3(kInfinity), sigmaT, sigmaS > 0.f);
    const float rate = min(rates.x, min(rates.y, rates.z));
    const bool exponential = rate * length >= 1e-3f;
    const float cdfEnd = exponential ? 1.f - exp(-rate * length) : 0.f;
    const float integral = exponential ? cdfEnd / rate : length;
    const float3 residual = exponential ? max(sigmaT - rate, 0.f) : sigmaT;
    const float3 start = origin + begin * direction;
    const float g = abs(medium.g) <= 1e-3f ? 0.f : medium.g;
    const float phaseScale = .25f * kInvPi * (1.f - g * g);
    float3 result = 0.f;
    for (uint i = 0; i < samples; ++i) {
        const float u = rng.pair().x;
        const float q = u * cdfEnd;
        // The small-q inverse avoids the cancellation in log(1 - q).
        const float offset = exponential
            ? (q < 1e-3f ? q * (1.f + q * (.5f + q / 3.f)) : -log(1.f - q)) / rate
            : u * length;
        const float3 p = start + offset * direction;
        const float3 scatterWeight = sigmaS * integral * exp(-residual * offset);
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
            const float passes = unshadowed(frame, tiles, records, tracer, p, s, 0.f, medium.assignment, light);
            if (!(passes > 0.f)) continue;
            const float3 attenuation = shadowMedium(frame, p, s, 0.f);
            result += scatterWeight * attenuation * s.radiance * (phase * passes / s.pdf);
        }
    }
    return result / float(samples);
}

} // namespace native
} // namespace moonray
