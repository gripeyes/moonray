// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

constant float kHairEpsilon = 1e-6f;

inline float hairDiffuseCosine(float3 tangent, float3 direction)
{
    const float longitudinal = dot(tangent, direction);
    return sqrt(abs(1.f - longitudinal * longitudinal));
}

inline float3 evalHairDiffuse(thread const Lobe& lobe, float3 wo, float3 wi, thread float& pdf)
{
    const float longitudinal = dot(lobe.normal, wi);
    pdf = sqrt(max(1.f - longitudinal * longitudinal, 0.f)) * (kInvPi * kInvPi);
    const float3 acrossIn = cross(lobe.normal, wi);
    const float3 acrossOut = cross(lobe.normal, wo);
    const float alignment = dot(acrossIn, acrossOut) / max(length(acrossIn) * length(acrossOut), kHairEpsilon);
    const float3 color = mix(lobe.k, lobe.color, .5f * (1.f + alignment));
    return color * lobe.weight * (hairDiffuseCosine(lobe.normal, wi) * (kInvPi * kInvPi));
}

inline Basis hairViewBasis(float3 tangent, float3 wo)
{
    float3 normal = wo - clamp(dot(tangent, wo), -1.f, 1.f) * tangent;
    float3 binormal = cross(normal, tangent);
    if (dot(binormal, binormal) > kHairEpsilon) {
        normal = normalize(normal);
        binormal = normalize(binormal);
    } else {
        const Basis frame = basisAround(wo);
        normal = frame.x;
        binormal = frame.y;
    }
    return {normal, binormal, tangent};
}

inline float3 sampleHairDiffuse(float3 tangent, float3 wo, float2 u)
{
    const Basis frame = hairViewBasis(tangent, wo);
    const float longitudinal = 2.f * (u.x - .5f);
    const float radial = sqrt(max(1.f - longitudinal * longitudinal, 0.f));
    const float phi = 2.f * kPi * u.y;
    return normalize(longitudinal * tangent + radial * (sin(phi) * frame.x + cos(phi) * frame.y));
}

inline void buildHairDiffuse(thread Surface& surface, const device Frame& frame,
                             const device Tile* tiles, const device Material& material,
                             thread const GraphContext& ctx, bool walks)
{
    Lobe lobe = {};
    lobe.kind = LOBE_HAIR_DIFFUSE;
    lobe.normal = normalize(ctx.dpds);
    lobe.color = saturate(evaluate(frame, tiles, material.albedo, ctx));
    lobe.k = saturate(evaluate(frame, tiles, material.hairBack, ctx));
    lobe.roughness = 1.f;
    float subsurface = 0.f;
    if (kWalk && kLegacyWalk && material.diffusion && (material.flags & MATERIAL_LEGACY_WALK)) {
        float3 distance = evaluate(frame, tiles, material.scatterDistance, ctx);
        if (!(material.hairScattering.flags & HAIR_SCATTER_RESOLVED_RADIUS)) {
            distance = saturate(distance) * max(0.f, average(evaluate(frame, tiles, material.walkDensity, ctx)));
        }
        if (any(distance != 0.f)) {
            subsurface = saturate(average(evaluate(frame, tiles, material.hairSubsurface, ctx)));
            if (walks && subsurface > 0.f) {
                surface.scatter.weight = subsurface;
                surface.scatter.color = lobe.color;
                surface.scatter.distance = distance;
                surface.scatter.pick = max(luma(surface.scatter.weight * max(lobe.color, .05f)), 1e-4f);
            }
        }
    }
    lobe.weight = 1.f - subsurface;
    lobe.under = 1.f;
    lobe.lightSet = material.diffuseLightSet;
    if (subsurface < 1.f) {
        lobe.pick = max((1.f - subsurface) * hairDiffuseCosine(lobe.normal, surface.wo) * (kInvPi * kInvPi), 1e-4f);
        const float total = surface.scatter.pick + lobe.pick;
        surface.scatter.pick /= total;
        lobe.pick /= total;
        surface.lobes[surface.count++] = lobe;
    } else if (surface.scatter.pick > 0.f) {
        surface.scatter.pick = 1.f;
    }
}
