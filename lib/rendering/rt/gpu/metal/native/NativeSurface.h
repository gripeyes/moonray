// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

// Surface scattering of the native Metal renderer: the lobes MoonRay's
// BsdfBuilder makes for Dwa Base and the USD preview surface.

#pragma once

#include "../../../../shading/bsdf/Eon.h"
#include "../../../../shading/bsdf/GgxLayer.h"

namespace moonray {
namespace native {

// ---- images

struct Tile
{
    texture2d<float> image;
};

inline float4 sampleTile(const device Tile* tiles, int index, float2 st, float mip, bool wrap)
{
    constexpr sampler repeating(coord::normalized, address::repeat, filter::linear, mip_filter::linear);
    constexpr sampler edge(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);
    return wrap ? tiles[index].image.sample(repeating, st, level(mip))
                : tiles[index].image.sample(edge, st, level(mip));
}

inline float3 sampleTexture(const device Frame& frame, const device Tile* tiles,
                            int index, float2 st, float2 footprint)
{
    const device Texture& map = frame.textures[index];
    int tile = map.firstTile;
    if (map.tileCount) {
        const int2 cell = int2(floor(st));
        const int udim = cell.x + 10 * cell.y;
        if (cell.x < 0 || cell.x > 9 || udim < 0 || udim >= map.tileCount) return float3(map.fallback);
        tile += udim;
        st -= float2(cell);
        if (is_null_texture(tiles[tile].image)) return float3(map.fallback);
    }
    st -= float2(map.centerX, map.centerY);
    st = float2(st.x * map.rotationCos - st.y * map.rotationSin,
                st.x * map.rotationSin + st.y * map.rotationCos);
    st += float2(map.centerX, map.centerY);
    st = st * float2(map.scaleX, map.scaleY) + float2(map.offsetX, map.offsetY);
    st.y = 1.f - st.y;

    const float2 texels = footprint * abs(float2(map.scaleX, map.scaleY)) * float2(map.width, map.height);
    const float mip = max(0.f, log2(max(max(texels.x, texels.y), 1e-8f)) + map.mipBias);
    const float4 value = sampleTile(tiles, tile, st, mip, !map.tileCount && (map.flags & TEXTURE_WRAP));
    float3 color = map.flags & TEXTURE_ALPHA_ONLY ? float3(value.w) : value.xyz;
    if (map.flags & TEXTURE_COLOR) {
        const float3 exponent = float3(map.exponent);
        color = select(pow(max(color, 0.f), exponent), color, exponent == 1.f);
        color = color * float3(map.gain) + float3(map.offset);
    }
    return color;
}

inline float3 evaluate(const device Frame& frame, const device Tile* tiles,
                       const device Slot& slot, float2 st, float2 footprint)
{
    const float3 value(slot.value);
    return slot.texture < 0 ? value : value * sampleTexture(frame, tiles, slot.texture, st, footprint);
}

// ---- Fresnel

inline float3 conductorFresnel(float c, float3 eta, float3 k)
{
    const float c2 = c * c;
    const float3 factor = eta * eta + k * k;
    const float3 t = factor * c2;
    const float3 e = 2.f * eta * c;
    return .5f * ((t - e + 1.f) / (t + e + 1.f) + (factor - e + c2) / (factor + e + c2));
}

// ratio is incident / transmitted
inline float dielectricFresnel(float c, float ratio)
{
    c = clamp(c, -1.f, 1.f);
    const float sin2 = ratio * ratio * (1.f - c * c);
    if (sin2 >= 1.f) return 1.f;
    const float ct = sqrt(1.f - sin2);
    c = abs(c);
    const float parallel = (c - ratio * ct) / (c + ratio * ct);
    const float perpendicular = (ratio * c - ct) / (ratio * c + ct);
    return .5f * (parallel * parallel + perpendicular * perpendicular);
}

inline float dielectricAverage(float neta)
{
    if (neta > 1.f) return (neta - 1.f) / (4.08567f + 1.00071f * neta);
    if (neta < 1.f) return (1.f / neta - 1.f) / (4.08567f + 1.00071f / neta);
    return 0.f;
}

inline float3 conductorAverage(float3 r, float3 e)
{
    const float3 r2 = r * r, e2 = e * e;
    return .087237f + .0230685f * e - .0864902f * e2 + .0774594f * e2 * e + .782654f * r -
           .136432f * r2 + .278708f * r2 * r + .19744f * e * r + .0360605f * e2 * r - .2586f * e * r2;
}

// ---- energy lost between microfacets, by ReflectionAlbedo

inline float ggxAlbedo(const device float* table, float c, float roughness)
{
    const float r = roughness * 32.f;
    const int low = int(r);
    const int high = min(low + 1, 32);
    const float column = saturate(c) * 32.f;
    const int last = 33 * 33 - 1;
    return mix(table[min(int(ceil(low * 33 + column)), last)],
               table[min(int(ceil(high * 33 + column)), last)], r - low);
}

inline float ggxOneMinusAverage(const device float* table, float roughness)
{
    const float r = roughness * 32.f;
    const int low = int(r);
    return mix(table[33 * 33 + low], table[33 * 33 + min(low + 1, 32)], r - low);
}

// ---- lobes

enum LobeKind : uint { LOBE_CONDUCTOR, LOBE_DIELECTRIC, LOBE_LAMBERT, LOBE_EON };

struct Lobe
{
    float3 normal;
    uint kind;
    float3 color;       // eta of metal, albedo of diffuse
    float roughness;
    float3 k;
    float alpha;
    float3 average;     // of the Fresnel. Black turns compensation off
    float ratio;        // of the dielectric
    float3 weight;      // of the single bounce lobe
    float under;        // what the lobes above let through
    float pick;         // chance of being sampled
    float oneMinusAverage;

    bool diffuse() const thread { return kind >= LOBE_LAMBERT; }
};

constant uint kMaxLobes = 6;

struct Surface
{
    float3 position, ng, n, wo;
    float3 emission;
    uint shadowFix;
    uint count;
    Lobe lobes[kMaxLobes];
};

inline float shadowTerminator(uint mode, float3 ng, float3 n, float3 wi)
{
    switch (mode) {
    case 1: {
        const float d = mix(.14944f, .01999f, saturate(dot(n, ng)));
        const float t = saturate(dot(ng, wi) / d);
        return t * t * (3.f - 2.f * t);
    }
    case 2:
    case 4: {
        const float other = mode == 2 ? length(cross(ng, n)) : dot(ng, n);
        const float g = saturate(min(1.f, dot(ng, wi) / (max(kLightEpsilon, dot(n, wi)) * max(kLightEpsilon, other))));
        return g * (1.f + g * (1.f - g));
    }
    case 3: {
        const float d = min(abs(dot(ng, n)), 1.f);
        const float alpha2 = saturate(.125f * (1.f - d * d) / (d * d));
        const float c = max(abs(dot(ng, wi)), kLightEpsilon);
        return 2.f / (1.f + sqrt(1.f + alpha2 * (1.f - c * c) / (c * c)));
    }
    default: return 1.f;
    }
}

// Bends a normal so that the mirror direction stays above the surface
inline float3 adaptNormal(float3 n, float3 ng, float3 wo)
{
    const float3 r = 2.f * dot(n, wo) * n - wo;
    const float d = dot(r, ng);
    if (d >= .001f) return n;
    return normalize(wo + normalize(r + (.001f - d) * ng));
}

inline float3 lobeFresnel(thread const Lobe& lobe, float c)
{
    return lobe.kind == LOBE_CONDUCTOR ? conductorFresnel(c, lobe.color, lobe.k)
                                       : float3(dielectricFresnel(c, lobe.ratio));
}

// The cosine is included
inline float3 evalLobe(const device Frame& frame, thread const Surface& surface, thread const Lobe& lobe,
                       float3 wi, thread float& pdf)
{
    pdf = 0.f;
    const float3 n = lobe.normal;
    const float co = dot(n, surface.wo), ci = dot(n, wi);
    if (ci <= 0.f || (co <= 0.f && lobe.kind != LOBE_LAMBERT)) return 0.f;
    const float fix = shadowTerminator(surface.shadowFix, surface.ng, n, wi);

    if (lobe.kind == LOBE_LAMBERT) {
        pdf = ci * kInvPi;
        return lobe.color * lobe.weight * (lobe.under * fix * ci * kInvPi);
    }
    if (lobe.kind == LOBE_EON) {
        const float3 side = cross(n, surface.wo);
        const float3 x = dot(side, side) > 1e-12f ? normalize(cross(side, n)) : basisAround(n).x;
        pdf = shading::eonPdf(co, ci, dot(wi, x), lobe.roughness);
        const auto response = shading::eonEval(co, ci, dot(surface.wo - co * n, wi - ci * n), lobe.roughness);
        return float3(shading::eonTint(response, lobe.color.x), shading::eonTint(response, lobe.color.y),
                      shading::eonTint(response, lobe.color.z)) * lobe.weight * (lobe.under * fix * ci);
    }

    const float3 sum = surface.wo + wi;
    if (dot(sum, sum) < 1e-12f) return 0.f;
    const float3 m = normalize(sum);
    const float cmi = dot(m, wi), cm = dot(m, n);
    if (cmi <= 0.f || cm <= 0.f) return 0.f;

    const float c2 = min(cm * cm, 1.f);
    const float tan2 = (1.f - c2) / c2;
    const float alpha2 = lobe.alpha * lobe.alpha;
    const float d = .25f * alpha2 / (kPi * c2 * c2 * square(alpha2 + tan2));
    const float g = 4.f / ((1.f + sqrt(1.f + alpha2 * (1.f - co * co) / (co * co))) *
                           (1.f + sqrt(1.f + alpha2 * (1.f - ci * ci) / (ci * ci))));
    float3 f = lobeFresnel(lobe, cmi) * lobe.weight * (g * d / co);

    const float wide2 = square((1.2f - .2f * sqrt(co)) * lobe.alpha);
    pdf = .25f * wide2 / (kPi * c2 * c2 * square(wide2 + tan2)) * cm / cmi;

    const float w = lobe.oneMinusAverage > 0.f ? max(0.f, lobe.roughness - .5f) : 0.f;
    if (w > 0.f) {
        const float ei = 1.f - ggxAlbedo(frame.ggx, ci, lobe.roughness);
        const float eo = 1.f - ggxAlbedo(frame.ggx, co, lobe.roughness);
        const float3 a = lobe.average;
        const float missing = lobe.oneMinusAverage;
        f += a * a * ((1.f - missing) * eo * ei * ci * kInvPi / missing) / (1.f - a * missing);
        pdf = mix(pdf, ci * ei * kInvPi / missing, w);
    }
    return f * (lobe.under * fix);
}

inline float3 sampleLobe(thread const Surface& surface, thread const Lobe& lobe, float2 u)
{
    const float3 n = lobe.normal;
    const Basis basis = basisAround(n);
    if (lobe.kind == LOBE_LAMBERT) {
        const float2 p = toDisk(u);
        return basis.toGlobal(float3(p, sqrt(max(0.f, 1.f - dot(p, p)))));
    }
    const float co = dot(n, surface.wo);
    if (lobe.kind == LOBE_EON) {
        const float3 side = cross(n, surface.wo);
        const float3 x = dot(side, side) > 1e-12f ? normalize(cross(side, n)) : basis.x;
        float3 d;
        float dx, dy, dz;
        shading::eonSample(co, lobe.roughness, u.x, u.y, dx, dy, dz);
        d = dx * x + dy * cross(n, x) + dz * n;
        return normalize(d);
    }
    const float w = lobe.oneMinusAverage > 0.f ? max(0.f, lobe.roughness - .5f) : 0.f;
    float c;
    const bool compensation = u.x < w;
    if (compensation) {
        const float r = lobe.roughness;
        c = pow(u.x / w, 1.1933f * r * r - 2.0969f * r + 1.3698f);
    } else {
        const float r1 = (u.x - w) / (1.f - w);
        const float alpha = (1.2f - .2f * sqrt(max(co, 0.f))) * lobe.alpha;
        c = 1.f / sqrt(1.f + alpha * alpha * r1 / max(1.f - r1, 1e-7f));
    }
    const float s = sqrt(max(0.f, 1.f - c * c)), phi = 2.f * kPi * u.y;
    const float3 m = basis.toGlobal(float3(s * cos(phi), s * sin(phi), c));
    return compensation ? m : normalize(2.f * dot(m, surface.wo) * m - surface.wo);
}

inline float3 lobeAlbedo(thread const Surface& surface, thread const Lobe& lobe)
{
    const float c = saturate(dot(lobe.normal, surface.wo));
    if (lobe.kind == LOBE_LAMBERT || lobe.kind == LOBE_EON) return lobe.color * lobe.weight * lobe.under;
    return (lobeFresnel(lobe, c) * lobe.weight + lobe.average * lobe.average * max(0.f, lobe.roughness - .5f)) *
           lobe.under;
}

// How much light passes the attenuator under a dielectric lobe
inline float underDielectric(float c, float ratio, float roughness, float weight, bool directional)
{
    const float straight = 1.f - weight * dielectricFresnel(c, ratio);
    const float spread = saturate(1.f - pow(1.f - roughness * roughness, 3.f));
    const float legacy = mix(straight, 1.f - weight * dielectricFresnel(1.f, ratio), spread);
    return directional && ratio < 1.f ? shading::ggxLayerTransmission(c, roughness, 1.f / ratio, legacy, weight)
                                      : legacy;
}

inline void addSpecular(thread Surface& surface, const device Frame& frame, thread const Lobe& start,
                        float roughness, float3 weight, float minRoughness)
{
    if (maxOf(weight) < kLightEpsilon || surface.count >= kMaxLobes) return;
    Lobe lobe = start;
    lobe.weight = weight;
    lobe.roughness = clamp(roughness, minRoughness, 1.f);
    lobe.alpha = max(.001f, lobe.roughness * lobe.roughness);
    lobe.oneMinusAverage = maxOf(lobe.average) > 0.f && lobe.roughness > .5f
        ? ggxOneMinusAverage(frame.ggx, lobe.roughness) : 0.f;
    surface.lobes[surface.count++] = lobe;
}

inline void buildSurface(thread Surface& surface, const device Frame& frame,
                         const device Tile* tiles, const device Material& material,
                         float2 st, float2 footprint, bool entering, float minRoughness, bool diffuseOnly)
{
    surface.count = 0;
    surface.emission = evaluate(frame, tiles, material.emission, st, footprint);
#define VALUE(name) evaluate(frame, tiles, material.name, st, footprint)

    const float specular = saturate(average(VALUE(specular)));
    const float metallic = saturate(average(VALUE(metallic)));
    const float3 albedo = saturate(VALUE(albedo));
    const float roughness = saturate(average(VALUE(roughness)));
    const float second = saturate(average(VALUE(secondarySpecular)));
    const float secondRoughness = second > 0.f ? saturate(average(VALUE(secondaryRoughness))) : 0.f;
    const float3 mirror = adaptNormal(surface.n, surface.ng, surface.wo);
    const float c = max(0.f, dot(mirror, surface.wo));
    const bool eon = material.flags & MATERIAL_EON;
    const bool outside = entering || (material.flags & MATERIAL_THIN);

    Lobe lobe = {};
    lobe.normal = mirror;
    lobe.under = 1.f;

    const float coat = average(VALUE(coat));
    if (coat > 0.f && !diffuseOnly) {
        lobe.kind = LOBE_DIELECTRIC;
        lobe.ratio = outside ? 1.f / material.coatIor : material.coatIor;
        lobe.average = dielectricAverage(1.f / lobe.ratio);
        addSpecular(surface, frame, lobe, average(VALUE(coatRoughness)), coat, minRoughness);
    }

    float through = 1.f;
    const float metal = specular * metallic;
    if (metal > kLightEpsilon) {
        const float3 r = clamp(VALUE(metallicColor), 0.f, .999f);
        const float3 edge = clamp(VALUE(metallicEdgeColor), 0.f, .999f);
        const float3 root = sqrt(r);
        const float3 eta = edge * (1.f - r) / (1.f + r) + (1.f - edge) * (1.f + root) / (1.f - root);
        lobe.kind = LOBE_CONDUCTOR;
        lobe.color = eta;
        lobe.k = sqrt(max(float3(0.f), r * (eta + 1.f) * (eta + 1.f) - (eta - 1.f) * (eta - 1.f)) / (1.f - r));
        lobe.average = conductorAverage(r, edge);
        if (!diffuseOnly) {
            addSpecular(surface, frame, lobe, roughness, metal * (1.f - second), minRoughness);
            addSpecular(surface, frame, lobe, secondRoughness, metal * second, minRoughness);
        }
        through = 1.f - metal;
        if (through < kLightEpsilon) through = 0.f;
    }

    if (through > 0.f) {
        float under = 1.f;
        if (specular > kLightEpsilon) {
            lobe.kind = LOBE_DIELECTRIC;
            lobe.color = 0.f;
            lobe.ratio = outside ? 1.f / material.ior : material.ior;
            lobe.average = dielectricAverage(1.f / lobe.ratio);
            const float first = specular * (1.f - second), other = specular * second;
            if (!diffuseOnly) {
                addSpecular(surface, frame, lobe, roughness, first * through, minRoughness);
                addSpecular(surface, frame, lobe, secondRoughness, other * through, minRoughness);
            }
            if (first > kLightEpsilon) under *= underDielectric(c, lobe.ratio, roughness, first, eon);
            if (other > kLightEpsilon) under *= underDielectric(c, lobe.ratio, secondRoughness, other, eon);
        }
        if (maxOf(albedo) > 0.f && surface.count < kMaxLobes) {
            lobe = {};
            lobe.kind = eon ? LOBE_EON : LOBE_LAMBERT;
            lobe.normal = surface.n;
            lobe.color = albedo;
            lobe.roughness = eon ? saturate(average(VALUE(diffuseRoughness))) : 1.f;
            lobe.weight = through;
            lobe.under = under;
            surface.lobes[surface.count++] = lobe;
        }
    }
#undef VALUE

    float total = 0.f;
    for (uint i = 0; i < surface.count; ++i) {
        thread Lobe& l = surface.lobes[i];
        l.pick = l.kind == LOBE_LAMBERT || dot(l.normal, surface.wo) > 0.f ? max(luma(lobeAlbedo(surface, l)), 1e-4f) : 0.f;
        total += l.pick;
    }
    for (uint i = 0; i < surface.count; ++i) surface.lobes[i].pick /= max(total, 1e-20f);
}

// Sum of all lobes. diffuseScale and specularScale belong to the light
inline float3 evalSurface(const device Frame& frame, thread const Surface& surface, float3 wi,
                          float diffuseScale, float specularScale, uint visibility, thread float& pdf)
{
    pdf = 0.f;
    float3 f = 0.f;
    for (uint i = 0; i < surface.count; ++i) {
        thread const Lobe& lobe = surface.lobes[i];
        if (lobe.pick <= 0.f) continue;
        float p;
        const float3 value = evalLobe(frame, surface, lobe, wi, p);
        pdf += lobe.pick * p;
        if (!(visibility & (lobe.diffuse() ? 1u << 2 : 1u << 4))) continue;
        f += value * (lobe.diffuse() ? diffuseScale : specularScale);
    }
    return f;
}

} // namespace native
} // namespace moonray
