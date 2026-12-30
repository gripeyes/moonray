// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

inline HairAzimuthFrame separateHairFrame(thread const Lobe& lobe, thread const HairScattering& hair, float3 wo)
{
    if (lobe.hairOrder() == HAIR_ORDER_TRT) return hairAzimuthFrame(lobe, hair, wo);
    return {hairViewBasis(lobe.normal, wo), 0.f, false};
}

inline float3 evalSeparateHair(thread const Lobe& lobe, thread const HairScattering& hair,
                                float2 outgoing, float2 incoming, float phiOut, float phiIn,
                                float3 absorption, thread float& pdf)
{
    const HairOrder order = lobe.hairOrder();
    const float phi = hairWrapAngle(phiOut - phiIn);
    const float difference = .5f * abs(asin(outgoing.x) - asin(incoming.x));
    const bool hasFresnel = hair.flags & HAIR_SCATTER_R;
    const float fresnel = hasFresnel ? hairReflectionFresnel(lobe, hair, float2(sin(difference), cos(difference))) : 1.f;
    const float oneMinusFSq = square(1.f - fresnel);
    const float longitudinal = hairLongitudinalDensity(lobe.alpha, hairShiftAngle(incoming, lobe.spread), outgoing);
    const float azimuth = .25f * max(0.f, cos(.5f * phi));

    switch (order) {
    case HAIR_ORDER_R:
        pdf = longitudinal * azimuth;
        return lobe.weight * (pdf * fresnel);
    case HAIR_ORDER_TT:
        pdf = longitudinal * hairTransmissionDensity(hairWrapAngle(phi - kPi), hair.ttAzimuthalVariance);
        return lobe.weight * hairSaturateTransmission(absorption, abs(phi), hair.ttSaturation) *
               (pdf * (hasFresnel ? oneMinusFSq : 1.f));
    case HAIR_ORDER_TRT: {
        pdf = longitudinal * azimuth;
        const float3 azimuthWithAbsorption = hair.flags & HAIR_SCATTER_GLINT ?
            hairGlintDensity(lobe, hair, phi, phiOut + phiIn, difference, outgoing, azimuth, absorption) :
            azimuth * absorption * absorption;
        return lobe.weight * azimuthWithAbsorption * (longitudinal * (hasFresnel ? fresnel * oneMinusFSq : 1.f));
    }
    default:
        pdf = longitudinal * (.5f * kInvPi);
        if (!hasFresnel) return lobe.weight * pdf;
        // Layered cuticles evaluate their Fresnel directly. The standalone TRRT
        // lobe treats that value as the complement passed down from R.
        const float reflected = lobe.reflectedRatio == 2.f ? 1.f - fresnel : fresnel;
        return lobe.weight * (pdf * square(fresnel) * oneMinusFSq) * absorption * absorption * absorption /
               clamp(1.f - reflected * absorption, float3(kHairEpsilon), float3(1.f));
    }
}

inline float3 sampleSeparateHair(thread const Lobe& lobe, thread const HairScattering& hair,
                                  float3 wo, float2 u, thread float3& value, thread float& pdf)
{
    const HairOrder order = lobe.hairOrder();
    const float sinOut = clamp(dot(lobe.normal, wo), -1.f, 1.f);
    const float2 outgoing(sinOut, hairRadialCosine(sinOut));
    const HairAzimuthFrame frame = separateHairFrame(lobe, hair, wo);
    const float azimuth = order == HAIR_ORDER_TT ? sampleHairTransmission(u.y, hair.ttAzimuthalVariance) :
        order == HAIR_ORDER_TRRT ? kPi * (2.f * u.y - 1.f) : 2.f * asin(clamp(2.f * u.y - 1.f, -1.f, 1.f));
    const float phi = hairWrapAngle(frame.outgoing + azimuth);
    const float sinIn = sampleHairLongitudinal(u.x, lobe.alpha, lobe.spread, outgoing);
    const float2 incoming(sinIn, hairRadialCosine(sinIn));
    // HairBsdfLobe::sample tests the cosine here, while its eval tests dot(T, wi).
    if (incoming.y >= 1.f - kHairEpsilon) return 0.f;
    const float3 absorption = hairAbsorption(lobe, hair, outgoing, asin(sinOut));
    value = evalSeparateHair(lobe, hair, outgoing, incoming, frame.outgoing, phi, absorption, pdf);
    return normalize(lobe.normal * sinIn + incoming.y * (frame.basis.x * cos(phi) + frame.basis.y * sin(phi)));
}

inline void addSeparateHair(thread Surface& surface, Lobe lobe, HairOrder order,
                            float roughness, float shift, float3 tint, float3 color, float azimuthalRoughness)
{
    lobe.flags |= uint(order) << LOBE_HAIR_ORDER_SHIFT;
    lobe.roughness = roughness;
    lobe.alpha = hairLongitudinalVariance(roughness);
    lobe.spread = shift;
    lobe.weight = tint;
    lobe.color = color;
    lobe.oneMinusAverage = azimuthalRoughness;
    lobe.pick = max(luma(tint), 1e-4f);
    surface.lobes[surface.count++] = lobe;
}
