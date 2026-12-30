// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Longitudinal density and inverse-CDF sample used by the CPU HairBsdfLobe.
inline float hairBesselI0(float x)
{
    float sum = 1.f;
    float term = 1.f;
    for (int i = 1; i < 10; ++i) {
        term *= (x * x) / float(4 * i * i);
        sum += term;
    }
    return sum;
}

inline float hairLongitudinalDensity(float variance, float2 incoming, float2 outgoing)
{
    if (variance < kHairEpsilon) return 0.f;
    const float inv = 1.f / variance;
    const float b = incoming.x * outgoing.x * inv;
    const float x = incoming.y * outgoing.y * inv;
    if (variance > .1f)
        return .5f * inv * exp(-b) * hairBesselI0(x) / sinh(inv);
    const float logI0 = x > 12.f ? x + .5f * (log(1.125f / x) - log(2.f * kPi)) :
                                      log(hairBesselI0(x));
    return exp(logI0 - b - inv + .6931f + log(.5f * inv));
}

inline uint hairCompactBits(uint v)
{
    v &= 0x55555555u;
    v = (v ^ (v >> 1)) & 0x33333333u;
    v = (v ^ (v >> 2)) & 0x0f0f0f0fu;
    v = (v ^ (v >> 4)) & 0x00ff00ffu;
    return (v ^ (v >> 8)) & 0xffffu;
}

inline float2 hairShiftAngle(float2 xy, float shift)
{
    const float s = sin(shift), c = cos(shift);
    return float2(xy.x * c + xy.y * s, abs(xy.y * c - xy.x * s));
}

inline float hairRadialCosine(float sine)
{
    return sqrt(max(1.f - sine * sine, 0.f));
}

inline float hairReflectionFresnel(thread const Lobe& lobe, float cosine)
{
    return dielectricFresnel(lobe.reflectedRatio > 0.f ? cosine * lobe.reflected : cosine, lobe.ratio);
}

inline float3 evalHairReflection(thread const Lobe& lobe, float3 wo, float3 wi, thread float& pdf)
{
    const float sinThetaI = clamp(dot(lobe.normal, wi), -1.f, 1.f);
    const float sinThetaO = clamp(dot(lobe.normal, wo), -1.f, 1.f);
    const float2 outgoing(sinThetaO, hairRadialCosine(sinThetaO));
    const float2 incoming(sinThetaI, hairRadialCosine(sinThetaI));
    const Basis frame = hairViewBasis(lobe.normal, wo);
    const float3 across = wi - lobe.normal * sinThetaI;
    const float cosPhi = dot(across, across) > kHairEpsilon ?
        clamp(dot(normalize(across), frame.x), -1.f, 1.f) : 1.f;
    const float azimuthal = .25f * sqrt(.5f * (1.f + cosPhi));
    pdf = max(0.f, azimuthal * hairLongitudinalDensity(lobe.alpha, hairShiftAngle(incoming, lobe.spread), outgoing));
    const float difference = .5f * abs(asin(sinThetaO) - asin(sinThetaI));
    return lobe.color * lobe.weight * (hairReflectionFresnel(lobe, cos(difference)) * pdf);
}

inline float3 sampleHairReflection(thread const Lobe& lobe, float3 wo, float2 u)
{
    if (lobe.alpha < kHairEpsilon) return float3(0.f);
    const uint bits = uint(u.x * 4294967296.f);
    const float2 eps = float2(hairCompactBits(bits), hairCompactBits(bits >> 1)) * (1.f / 65536.f);
    const float x = max(eps.x, 1e-5f);
    const float c = 1.f + lobe.alpha * log(x + (1.f - x) * exp(-2.f / lobe.alpha));
    const float sinOut = clamp(dot(lobe.normal, wo), -1.f, 1.f);
    const float sine = clamp(-c * sinOut + hairRadialCosine(c) * cos(2.f * kPi * eps.y) *
                           hairRadialCosine(sinOut), -1.f, 1.f);
    const float sinIn = clamp(hairShiftAngle(float2(sine, hairRadialCosine(sine)), -lobe.spread).x, -1.f, 1.f);
    const float phi = 2.f * asin(clamp(2.f * u.y - 1.f, -1.f, 1.f));
    const Basis frame = hairViewBasis(lobe.normal, wo);
    return normalize(lobe.normal * sinIn + hairRadialCosine(sinIn) * (frame.x * cos(phi) + frame.y * sin(phi)));
}

inline void buildHairReflection(thread Surface& surface, const device Frame& frame,
                                 const device Tile* tiles, const device Material& material,
                                 thread const GraphContext& ctx, bool diffuseOnly, float minRoughness)
{
    if (diffuseOnly) {
        buildHairDiffuse(surface, frame, tiles, material, ctx, false);
        return;
    }
    Lobe lobe = {};
    lobe.kind = LOBE_HAIR_R;
    lobe.normal = normalize(ctx.dpds);
    lobe.color = evaluate(frame, tiles, material.hairTint, ctx);
    lobe.roughness = clamp(average(evaluate(frame, tiles, material.hairRoughness, ctx)),
                           max(.01f, minRoughness), 1.f - kHairEpsilon);
    lobe.spread = clamp(average(evaluate(frame, tiles, material.hairShift, ctx)), -10.f, 10.f) * (kPi / 180.f);
    const float r = lobe.roughness, r2 = r * r, r4 = r2 * r2;
    const float r8 = r4 * r4, r16 = r8 * r8;
    lobe.alpha = square(.726f * r + .812f * r2 + 3.7f * r16 * r4);
    lobe.ratio = 1.f / material.hairIor;
    lobe.reflectedRatio = float(material.hairFresnel);
    lobe.reflected = hairRadialCosine(2.f * ctx.st.y - 1.f);
    lobe.pick = 1.f;
    lobe.weight = 1.f;
    lobe.under = 1.f;
    lobe.lightSet = material.diffuseLightSet;
    surface.lobes[surface.count++] = lobe;
}
