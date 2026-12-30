// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Included by NativeSurface.h after shadowTerminator.
inline void setupToonDiffuse(const device Frame& frame, const device Tile* tiles,
                             thread const GraphContext& ctx, const device Material& material,
                             float3 normal, thread Lobe& lobe)
{
    const device ToonData& toon = frame.toonData[material.toonIndex - 1];
    lobe.kind = LOBE_TOON_DIFFUSE;
    lobe.normal = normal;
    lobe.toonIndex = material.toonIndex;
    if (!toon.version) {
        lobe.tangent = float3(clamp(average(evaluate(frame, tiles, toon.terminatorShift, ctx)), -1.f, 1.f),
                              saturate(average(evaluate(frame, tiles, toon.flatness, ctx))),
                              saturate(average(evaluate(frame, tiles, toon.falloff, ctx))));
    } else {
        lobe.roughness = 1.f;
        lobe.alpha = average(evaluate(frame, tiles, toon.inputScale, ctx));
    }
}

inline float3 evalToonFlatDiffuse(thread const Surface& surface, thread const Lobe& lobe,
                                  float3 wo, float3 wi, thread float& pdf)
{
    const float halfPi = .5f * kPi;
    const float shift = 1.f + lobe.tangent.x;
    const float theta = min(halfPi, shift * acos(clamp(dot(lobe.normal, wi), -1.f, 1.f)));
    const float cutoff = 1.f + 100.f * square(square(1.f - lobe.tangent.z));
    const float width = halfPi / cutoff;
    const float scale = theta > halfPi - width ? cos((theta + width - halfPi) * cutoff) : 1.f;
    const float3 normal = normalize(mix(lobe.normal, wi, lobe.tangent.y * scale));
    const float nl = max(0.f, cos(min(halfPi, shift * acos(clamp(dot(normal, wi), -1.f, 1.f)))));
    const float nv = max(0.f, dot(normal, wo));
    const float s = dot(wi, wo) - nl * nv;
    const float t = s > 0.f ? max(nl, nv) + 1.e-6f : 1.f;
    const float variance = square(lobe.roughness * halfPi);
    const float a = 1.f - .5f * variance / (variance + .33f);
    const float b = .45f * variance / (variance + .09f);
    pdf = nl * (a + b * s / t) * kInvPi;
    const float fix = shadowTerminator(surface.shadowFix, surface.ng, normal, wi);
    const float normalization = 1.f - .25f * pow(lobe.tangent.y, log(.75f) / log(.5f));
    return lobe.color * lobe.weight * lobe.under * (pdf * normalization * fix);
}

inline float3 evalToonDiffuse(const device Frame& frame, thread const Surface& surface,
                              thread const Lobe& lobe, float3 wo, float3 wi, thread float& pdf)
{
    const device ToonData& toon = frame.toonData[lobe.toonIndex - 1];
    if (!toon.version) return evalToonFlatDiffuse(surface, lobe, wo, wi, pdf);
    float3 normal = lobe.normal;
    if (toon.extendRamp && dot(normal, wi) < 0.f) {
        normal = normalize(mix(cross(wi, cross(normal, wi)), wi, 1.e-6f));
    }
    const float cosTheta = dot(normal, wi);
    pdf = max(cosTheta, 1.e-6f) * kInvPi;
    const float3 ramp = evaluateRampSpan(frame.curves + toon.rampOffset, int(toon.rampCount),
                                         (1.f - cosTheta) / lobe.alpha);
    const float norm = toon.version == 1u ? .5f * kInvPi : kInvPi;
    const float fix = shadowTerminator(surface.shadowFix, surface.ng, normal, wi);
    return saturate(ramp * lobe.color) * lobe.weight * lobe.under * (fix * norm);
}
