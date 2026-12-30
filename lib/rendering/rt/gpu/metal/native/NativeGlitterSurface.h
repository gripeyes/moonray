// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

inline void setGlitterConductor(thread Lobe& lobe, float3 color)
{
    const float3 r = clamp(color, 0.f, .999f);
    const float3 root = sqrt(r);
    lobe.color = r * (1.f - r) / (1.f + r) + (1.f - r) * (1.f + root) / (1.f - root);
    const float3 high = lobe.color + 1.f, low = lobe.color - 1.f;
    lobe.k = sqrt(max(float3(0.f), r * high * high - low * low) / (1.f - r));
}

inline float addGlitterSurface(thread Surface& surface, const device Frame& frame, const device Tile* tiles,
                               const device GlitterData& data, thread const GraphContext& ctx, float3 smooth,
                               bool hifi, uint coated, thread GlitterFlake* scratch)
{
    // Unfinished trial. Verify scratch pressure and compare CPU layering,
    // texture sampling, and signed secondary footprints before integration.
    if (data.debugMode || !ctx.hit->polygon) return 1.f;
    bool additive;
    const GlitterLobes plan = planGlitterAtSurface(frame, tiles, data, ctx, smooth, hifi, scratch,
                                                  surface.glitter, additive);
    const uint first = surface.count;
    Lobe lobe{};
    lobe.normal = adaptNormal(smooth, surface.ng, surface.wo);
    lobe.flags = coated;
    lobe.under = 1.f;
    float weight = 0.f;

    if (plan.macroCount) {
        const GlitterWorleyTables table = glitterTables(frame.curves + data.tables);
        const Basis frame = basisAround(lobe.normal);
        lobe.kind = LOBE_GLITTER_MACRO;
        for (uint i = 0; i < plan.macroCount; ++i) {
            const GlitterMacroLobe macro = plan.macro[i];
            setGlitterConductor(lobe, macro.color);
            lobe.tangent = frame.toGlobal(float3(table.normals[macro.id]));
            lobe.roughness = max(kLightEpsilon, macro.roughness);
            lobe.alpha = max(.001f, square(macro.roughness));
            lobe.weight = macro.weight;
            surface.lobes[surface.count++] = lobe;
            weight += macro.weight;
        }
    }
    if (plan.microWeight > 0.f) {
        lobe.kind = LOBE_GLITTER_MICRO;
        lobe.roughness = max(kLightEpsilon, data.roughness[0]);
        lobe.weight = plan.microWeight;
        surface.glitter.normal = lobe.normal;
        surface.glitter.axes = basisAround(lobe.normal);
        surface.lobes[surface.count++] = lobe;
        weight += plan.microWeight;
    }
    if (plan.denseWeight > 0.f && any(abs(plan.denseColor) >= kGlitterEpsilon)) {
        surface.glitterCount = surface.count - first + 1;
        lobe.kind = LOBE_CONDUCTOR;
        setGlitterConductor(lobe, plan.denseColor);
        const float3 reflectance = clamp(plan.denseColor, 0.f, .999f);
        lobe.average = conductorAverage(reflectance, reflectance);
        addSpecular(surface, frame, lobe, data.flakeRandomness, plan.denseWeight, kLightEpsilon);
        weight += plan.denseWeight;
    }
    surface.glitterCount = surface.count - first;
    return additive ? 1.f : 1.f - saturate(weight);
}
