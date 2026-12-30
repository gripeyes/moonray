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

inline float hairReflectionFresnel(thread const Lobe& lobe, thread const HairScattering& hair, float2 theta)
{
    if (lobe.reflectedRatio == 0.f) return dielectricFresnel(theta.y, lobe.ratio);
    if (lobe.reflectedRatio == 1.f) return dielectricFresnel(theta.y * lobe.reflected, lobe.ratio);
    const float eta = 1.f / lobe.ratio;
    const float longitudinal = sqrt(max(eta * eta - theta.x * theta.x, 0.f));
    const float incident = lobe.reflected * theta.y;
    const float transmitted = longitudinal * sqrt(max(1.f - square(lobe.ratio * lobe.alphaV), 0.f));
    const float fs = square((incident - transmitted) / (incident + transmitted));
    const float parallel = eta * eta * incident;
    const float fp = square((parallel - transmitted) / (parallel + transmitted));
    const float oneLayer = fs / (1.f + fs) + fp / (1.f + fp);
    return saturate(hair.cuticleLayers * oneLayer / (1.f + (hair.cuticleLayers - 1.f) * oneLayer));
}

inline float hairAzimuthalVariance(float r)
{
    const float r2 = r * r, r4 = r2 * r2, r8 = r4 * r4, r16 = r8 * r8;
    return max(.626657069f * (.265f * r + 1.194f * r2 + 5.372f * r16 * r4 * r2), .05f);
}

inline float hairLongitudinalVariance(float r)
{
    const float r2 = r * r, r4 = r2 * r2, r8 = r4 * r4, r16 = r8 * r8;
    return square(.726f * r + .812f * r2 + 3.7f * r16 * r4);
}

inline float hairLogisticCDF(float x, float scale)
{
    return 1.f / (1.f + exp(-x / scale));
}

inline float hairTransmissionDensity(float angle, float scale)
{
    const float e = exp(-abs(angle) / scale);
    return e / (scale * square(1.f + e) * (hairLogisticCDF(kPi, scale) - hairLogisticCDF(-kPi, scale)));
}

inline float sampleHairTransmission(float u, float scale)
{
    const float lower = hairLogisticCDF(-kPi, scale);
    const float cdf = mix(lower, hairLogisticCDF(kPi, scale), u);
    const float angle = cdf <= kHairEpsilon ? 0.f : clamp(-scale * log(1.f / cdf - 1.f), -kPi, kPi);
    return angle + kPi;
}

inline float3 hairAbsorptionCoefficient(float3 color, float r)
{
    const float r2 = r * r, r3 = r2 * r, r4 = r2 * r2;
    const float denom = 5.969f - .215f * r + 2.532f * r2 - 10.73f * r3 + 5.574f * r4 + .245f * r4 * r;
    const float3 a = log(max(color, float3(kHairEpsilon))) / denom;
    return a * a;
}

inline float3 hairAbsorption(thread const Lobe& lobe, thread const HairScattering& hair,
                             float2 outgoing, float etaPrimeAngle)
{
    const float eta = 1.f / lobe.ratio;
    const float inverseEtaPrime = cos(etaPrimeAngle) / sqrt(max(eta * eta - square(sin(etaPrimeAngle)), 0.f));
    const float gamma = outgoing.y <= kHairEpsilon ? 0.f : hairRadialCosine(lobe.alphaV * inverseEtaPrime);
    const float theta = hairRadialCosine(outgoing.x * lobe.ratio);
    return theta <= kHairEpsilon ? float3(1.f) : exp(-hair.absorption * (2.f * gamma / theta));
}

inline float3 hairSaturateTransmission(float3 absorption, float phi, float saturation)
{
    const float t = saturate((phi * kInvPi - .8f) / .2f);
    if (t <= kHairEpsilon || abs(saturation - 1.f) <= kHairEpsilon) return absorption;
    const float y = dot(absorption, float3(.212671f, .715160f, .072169f));
    return saturate(mix(float3(y), absorption, mix(1.f, saturation, t * t * (3.f - 2.f * t))));
}

inline float3 hairSamplingWeights(thread const Lobe& lobe, thread const HairScattering& hair,
                                 float3 absorption, float3 transmission, float cosThetaOut)
{
    const float fresnel = hairReflectionFresnel(lobe, hair, float2(hairRadialCosine(cosThetaOut), cosThetaOut));
    const float oneMinusFSq = square(1.f - fresnel);
    const float3 luminance(.299f, .587f, .114f);
    float3 weight(0.f);
    if (hair.flags & HAIR_SCATTER_R) weight.x = max(.2f, fresnel);
    if (hair.flags & HAIR_SCATTER_TRT) weight.y = fresnel * oneMinusFSq * dot(absorption * absorption, luminance);
    if (hair.flags & HAIR_SCATTER_TT) weight.z = oneMinusFSq * dot(transmission, luminance);
    const float sum = weight.x + weight.y + weight.z;
    return sum > kHairEpsilon ? weight / sum : weight;
}

#include "NativeHairGlints.metal.h"

inline float3 evalHairOrders(thread const Lobe& lobe, thread const HairScattering& hair,
                             float2 outgoing, float2 incoming, float phiD, float phiSum, float difference,
                             float3 absorption, float3 transmission, float3 weights, thread float& pdf)
{
    const float fresnel = hairReflectionFresnel(lobe, hair, float2(sin(difference), cos(difference)));
    const float oneMinusFSq = square(1.f - fresnel);
    const float azimuth = .25f * max(0.f, cos(.5f * phiD));
    float3 density(0.f), value(0.f);
    if (hair.flags & HAIR_SCATTER_R) {
        density.x = azimuth * hairLongitudinalDensity(hair.longitudinalVariance.x,
                        hairShiftAngle(incoming, hair.shift.x), outgoing);
        value += hair.tints[0] * (fresnel * density.x);
    }
    if (hair.flags & HAIR_SCATTER_TRT) {
        const float longitudinal = hairLongitudinalDensity(hair.longitudinalVariance.y,
                                       hairShiftAngle(incoming, hair.shift.y), outgoing);
        density.y = azimuth * longitudinal;
        const float3 azimuthWithAbsorption = hair.flags & HAIR_SCATTER_GLINT ?
            hairGlintDensity(lobe, hair, phiD, phiSum, difference, outgoing, azimuth, absorption) :
            azimuth * absorption * absorption;
        value += hair.tints[1] * azimuthWithAbsorption * (fresnel * oneMinusFSq * longitudinal);
    }
    if (hair.flags & HAIR_SCATTER_TT) {
        density.z = hairTransmissionDensity(hairWrapAngle(phiD - kPi), hair.ttAzimuthalVariance) *
                    hairLongitudinalDensity(hair.longitudinalVariance.z, hairShiftAngle(incoming, hair.shift.z), outgoing);
        value += hair.tints[2] * transmission * (oneMinusFSq * density.z);
    }
    if (hair.flags & HAIR_SCATTER_TRRT) {
        // Unlike the individual-lobe path, HairOneSampleLobe fixes TRRT roughness at 1.
        const float compensation = fresnel * fresnel * oneMinusFSq;
        value += compensation * absorption * absorption * absorption /
                 clamp(1.f - fresnel * absorption, float3(kHairEpsilon), float3(1.f)) *
                 (hairLongitudinalDensity(hairLongitudinalVariance(1.f), incoming, outgoing) * .5f * kInvPi);
    }
    pdf = weights.x + weights.y + weights.z <= kHairEpsilon ? .25f * kInvPi : max(0.f, dot(weights, density));
    return value * lobe.weight;
}

inline float sampleHairLongitudinal(float u, float variance, float shift, float2 outgoing)
{
    const uint bits = uint(min(u, 0x1.fffffep-1f) * 4294967296.f);
    const float2 eps = float2(hairCompactBits(bits), hairCompactBits(bits >> 1)) * (1.f / 65536.f);
    const float x = max(eps.x, 1e-5f);
    const float c = 1.f + variance * log(x + (1.f - x) * exp(-2.f / variance));
    const float sine = clamp(-c * outgoing.x + hairRadialCosine(c) * cos(2.f * kPi * eps.y) * outgoing.y, -1.f, 1.f);
    return clamp(hairShiftAngle(float2(sine, hairRadialCosine(sine)), -shift).x, -1.f, 1.f);
}

#include "NativeHairSeparate.metal.h"

inline float3 evalHairReflection(thread const Lobe& lobe, thread const HairScattering& hair,
                                 float3 wo, float3 wi, thread float& pdf)
{
    const float sinThetaI = clamp(dot(lobe.normal, wi), -1.f, 1.f);
    const float sinThetaO = clamp(dot(lobe.normal, wo), -1.f, 1.f);
    const float2 outgoing(sinThetaO, hairRadialCosine(sinThetaO));
    const float2 incoming(sinThetaI, hairRadialCosine(sinThetaI));
    const bool separate = lobe.hairOrder() != HAIR_ORDER_MIXTURE;
    if (separate && abs(sinThetaI) >= 1.f - kHairEpsilon) {
        pdf = 0.f;
        return 0.f;
    }
    const HairAzimuthFrame frame = separate ? separateHairFrame(lobe, hair, wo) : hairAzimuthFrame(lobe, hair, wo);
    const float3 across = wi - lobe.normal * sinThetaI;
    float phiIn = 0.f;
    if (dot(across, across) > kHairEpsilon) {
        phiIn = frame.custom ? atan2(dot(across, frame.basis.y), dot(across, frame.basis.x)) :
                               acos(clamp(dot(normalize(across), frame.basis.x), -1.f, 1.f));
    }
    const float phiD = hairWrapAngle(frame.outgoing - phiIn);
    const float difference = .5f * abs(asin(sinThetaO) - asin(sinThetaI));
    const float3 absorption = hairAbsorption(lobe, hair, outgoing, difference);
    if (separate) return evalSeparateHair(lobe, hair, outgoing, incoming, frame.outgoing, phiIn, absorption, pdf);
    const float3 transmission = hairSaturateTransmission(absorption, abs(phiD), hair.ttSaturation);
    return evalHairOrders(lobe, hair, outgoing, incoming, phiD, frame.outgoing + phiIn, difference, absorption, transmission,
                          hairSamplingWeights(lobe, hair, absorption, transmission, outgoing.y), pdf);
}

inline float3 sampleHairReflection(thread const Lobe& lobe, thread const HairScattering& hair,
                                   float3 wo, float2 u, thread float3& value, thread float& pdf)
{
    if (lobe.hairOrder() != HAIR_ORDER_MIXTURE) return sampleSeparateHair(lobe, hair, wo, u, value, pdf);
    if (!(hair.flags & (HAIR_SCATTER_R | HAIR_SCATTER_TRT | HAIR_SCATTER_TT | HAIR_SCATTER_TRRT))) return 0.f;
    const float sinOut = clamp(dot(lobe.normal, wo), -1.f, 1.f);
    const float thetaOut = asin(sinOut);
    const float2 outgoing(sinOut, hairRadialCosine(sinOut));
    const HairAzimuthFrame frame = hairAzimuthFrame(lobe, hair, wo);
    const float3 absorption = hairAbsorption(lobe, hair, outgoing, thetaOut);
    const float3 weights = hairSamplingWeights(lobe, hair, absorption, absorption, outgoing.y);
    if (weights.x + weights.y + weights.z <= kHairEpsilon) {
        const float z = 1.f - 2.f * u.x, radius = hairRadialCosine(z), phi = 2.f * kPi * u.y;
        const float3 wi = lobe.normal * (radius * cos(phi)) + frame.basis.x * (radius * sin(phi)) + frame.basis.y * z;
        value = evalHairReflection(lobe, hair, wo, wi, pdf);
        return wi;
    }
    const float rt = weights.x + weights.y;
    const int order = u.x < weights.x ? 0 : (u.x < rt || weights.z <= 0.f ? 1 : 2);
    const float offset = order == 0 ? 0.f : (order == 1 ? weights.x : rt);
    const float longitude = (u.x - offset) / max(weights[order], kHairEpsilon);
    const float azimuth = order == 2 ? sampleHairTransmission(u.y, hair.ttAzimuthalVariance) :
                                      2.f * asin(clamp(2.f * u.y - 1.f, -1.f, 1.f));
    const float sinIn = sampleHairLongitudinal(order == 2 ? clamp(longitude, 0.f, .99f) : max(0.f, longitude),
                                               hair.longitudinalVariance[order], hair.shift[order], outgoing);
    const float2 incoming(sinIn, hairRadialCosine(sinIn));
    const float phiIn = hairWrapAngle(frame.outgoing + azimuth);
    const float phiD = hairWrapAngle(frame.outgoing - phiIn);
    const float difference = .5f * abs(thetaOut - asin(sinIn));
    const float3 transmission = hairSaturateTransmission(absorption, abs(phiD), hair.ttSaturation);
    value = evalHairOrders(lobe, hair, outgoing, incoming, phiD, frame.outgoing + phiIn, difference, absorption, transmission, weights, pdf);
    return lobe.normal * sinIn + incoming.y * (frame.basis.x * cos(phiIn) + frame.basis.y * sin(phiIn));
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
    const float rawRoughness = average(evaluate(frame, tiles, material.hairRoughness, ctx));
    const float lowerRoughness = max(.01f, minRoughness), upperRoughness = 1.f - kHairEpsilon;
    lobe.roughness = clamp(rawRoughness, lowerRoughness, upperRoughness);
    lobe.ratio = 1.f / material.hairIor;
    lobe.reflectedRatio = float(material.hairFresnel);
    lobe.alphaV = 2.f * ctx.st.y - 1.f;
    lobe.reflected = hairRadialCosine(lobe.alphaV);
    lobe.pick = 1.f;
    lobe.weight = 1.f;
    lobe.under = 1.f;
    lobe.lightSet = material.diffuseLightSet;

    thread HairScattering& hair = surface.hairScattering;
    const device HairScatteringSlots& slots = material.hairScattering;
    hair.flags = slots.flags;
    const float3 primaryTint = evaluate(frame, tiles, material.hairTint, ctx);
    hair.tints[0] = primaryTint;
    hair.longitudinalVariance.x = hairLongitudinalVariance(lobe.roughness);
    hair.shift.x = clamp(average(evaluate(frame, tiles, material.hairShift, ctx)), -10.f, 10.f) * (kPi / 180.f);
    const float azimuthal = clamp(average(evaluate(frame, tiles, slots.transmissionAzimuthalRoughness, ctx)), .01f, upperRoughness);
    hair.ttAzimuthalRoughness = clamp(azimuthal, lowerRoughness, upperRoughness);
    hair.ttAzimuthalVariance = hairAzimuthalVariance(hair.ttAzimuthalRoughness);
    hair.ttSaturation = 1.f;
    hair.color = saturate(evaluate(frame, tiles, material.albedo, ctx));
    hair.absorption = hairAbsorptionCoefficient(hair.color, azimuthal);
    hair.cuticleLayers = lobe.reflectedRatio == 2.f ? .5f + saturate(average(evaluate(frame, tiles, slots.cuticleThickness, ctx))) : 1.f;
    float roughnessTRT = 0.f, roughnessTT = 0.f;
    if (hair.flags & HAIR_SCATTER_TRT) {
        const float roughness = hair.flags & HAIR_INDEPENDENT_TRT ?
            average(evaluate(frame, tiles, slots.secondaryRoughness, ctx)) : 2.f * rawRoughness;
        roughnessTRT = clamp(roughness, lowerRoughness, upperRoughness);
        hair.longitudinalVariance.y = hairLongitudinalVariance(roughnessTRT);
        hair.shift.y = clamp(average(evaluate(frame, tiles, slots.secondaryShift, ctx)), -10.f, 10.f) * (kPi / 180.f);
        hair.tints[1] = evaluate(frame, tiles, slots.secondaryTint, ctx);
    }
    if (hair.flags & HAIR_SCATTER_TT) {
        const float roughness = hair.flags & HAIR_INDEPENDENT_TT ?
            average(evaluate(frame, tiles, slots.transmissionRoughness, ctx)) : .5f * rawRoughness;
        roughnessTT = clamp(roughness, lowerRoughness, upperRoughness);
        hair.longitudinalVariance.z = hairLongitudinalVariance(roughnessTT);
        hair.shift.z = clamp(average(evaluate(frame, tiles, slots.transmissionShift, ctx)), -10.f, 10.f) * (kPi / 180.f);
        hair.tints[2] = evaluate(frame, tiles, slots.transmissionTint, ctx);
        hair.ttSaturation = average(evaluate(frame, tiles, slots.transmissionSaturation, ctx));
    }
    if (hair.flags & HAIR_SCATTER_GLINT) resolveHairGlints(hair, slots, frame, tiles, ctx, lobe.normal, minRoughness);
    if (hair.flags & HAIR_SCATTER_SEPARATE) {
        if (hair.flags & HAIR_SCATTER_R)
            addSeparateHair(surface, lobe, HAIR_ORDER_R, lobe.roughness, hair.shift.x, 1.f, 1.f, .75f);
        if (hair.flags & HAIR_SCATTER_TT)
            addSeparateHair(surface, lobe, HAIR_ORDER_TT, roughnessTT, hair.shift.z, hair.tints[2], hair.color, hair.ttAzimuthalRoughness);
        if (hair.flags & HAIR_SCATTER_TRT)
            addSeparateHair(surface, lobe, HAIR_ORDER_TRT, roughnessTRT, hair.shift.y, hair.tints[1], hair.color, .75f);
        if (hair.flags & HAIR_SCATTER_TRRT)
            addSeparateHair(surface, lobe, HAIR_ORDER_TRRT, clamp(4.f * rawRoughness, lowerRoughness, upperRoughness), 0.f, 1.f, hair.color, .75f);
        float total = 0.f;
        for (uint i = 0; i < surface.count; ++i) total += surface.lobes[i].pick;
        for (uint i = 0; i < surface.count; ++i) surface.lobes[i].pick /= total;
        return;
    }
    lobe.alpha = hair.longitudinalVariance.x;
    surface.lobes[surface.count++] = lobe;
}
