// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

inline float hairWrapAngle(float phi)
{
    return phi - (2.f * kPi) * ceil((phi - kPi) * (.5f * kInvPi));
}

struct HairAzimuthFrame
{
    Basis basis;
    float outgoing;
    bool custom;
};

inline HairAzimuthFrame hairAzimuthFrame(thread const Lobe& lobe, thread const HairScattering& hair, float3 wo)
{
    if (!(hair.flags & HAIR_SCATTER_GLINT) || all(hair.glintNormal == 0.f))
        return {hairViewBasis(lobe.normal, wo), 0.f, false};

    const float3 normal = normalize(hair.glintNormal);
    const float3 binormal = normalize(cross(normal, lobe.normal));
    const float azimuth = atan2(dot(wo, binormal), dot(wo, normal));
    return {{normal, binormal, lobe.normal}, azimuth, true};
}

inline float3 hairGlintDensity(thread const Lobe& lobe, thread const HairScattering& hair,
                               float phiD, float phiSum, float difference, float2 outgoing,
                               float azimuth, float3 absorption)
{
    // Marschner §4.2 and §5.2.3. The eccentric fiber changes caustic location and absorption.
    const float eta = 1.f / lobe.ratio;
    const float eccentricity2 = square(hair.glintEccentricity);
    const float e1 = 2.f * (eta - 1.f) * eccentricity2 - eta + 2.f;
    const float e2 = 2.f * (eta - 1.f) / eccentricity2 - eta + 2.f;
    const float etaStar = .5f * ((e1 + e2) + cos(phiSum) * (e1 - e2));
    const float etaPrime = sqrt(max(etaStar * etaStar - square(sin(difference)), 0.f)) / cos(difference);
    const float hc = sqrt(max((4.f - etaPrime * etaPrime) / 3.f, 0.f));
    const float caustic = etaPrime < 2.f ? hairWrapAngle(4.f * asin(hc / etaPrime) - 2.f * asin(hc)) : 0.f;
    const float g0 = hairTransmissionDensity(0.f, hair.glintRoughness);
    const float g1 = hairTransmissionDensity(hairWrapAngle(phiD - caustic), hair.glintRoughness);
    const float g2 = hairTransmissionDensity(hairWrapAngle(phiD + caustic), hair.glintRoughness);
    const float w1 = g1 / g0, w2 = g2 / g0;
    const float theta = hairRadialCosine(outgoing.x / etaStar);
    const float gamma = outgoing.y <= kHairEpsilon ? 0.f : hairRadialCosine(lobe.alphaV / etaPrime);
    float3 glint = theta <= kHairEpsilon ? float3(1.f) : exp(-hair.absorption * (2.f * gamma / theta));
    glint = mix(float3(max(max(glint.x, glint.y), glint.z)), glint, hair.glintSaturation);
    return (1.f - w1 - w2) * azimuth * absorption * absorption + (w1 * g1 + w2 * g2) * glint * glint;
}

inline void resolveHairGlints(thread HairScattering& hair, const device HairScatteringSlots& slots,
                              const device Frame& frame, const device Tile* tiles,
                              thread const GraphContext& ctx, float3 tangent, float minRoughness)
{
    const float rawRoughness = average(evaluate(frame, tiles, slots.glintRoughness, ctx));
    hair.glintRoughness = clamp(.125f * square(rawRoughness), max(.001f, minRoughness), 1.f - kHairEpsilon);
    hair.glintEccentricity = clamp(average(evaluate(frame, tiles, slots.glintEccentricity, ctx)), .85f, 1.f);
    hair.glintSaturation = average(evaluate(frame, tiles, slots.glintSaturation, ctx));
    const float lo = average(evaluate(frame, tiles, slots.glintMinTwists, ctx));
    const float hi = average(evaluate(frame, tiles, slots.glintMaxTwists, ctx));
    const float scatter = abs(lo - hi) <= kHairEpsilon ? 0.f : evaluate(frame, tiles, slots.glintTag, ctx).x;
    const float angle = 2.f * kPi * mix(lo, hi, abs(scatter + 1.f) <= kHairEpsilon ? 0.f : scatter) * ctx.st.x;
    if (abs(angle) <= kHairEpsilon || all(ctx.dpdt == 0.f)) return;
    const float3 normal = cross(normalize(ctx.dpdt), tangent);
    hair.glintNormal = cos(angle) * normal + sin(angle) * cross(tangent, normal);
}
