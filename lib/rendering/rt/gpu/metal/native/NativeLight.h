// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

// Lights of the native Metal renderer.

#pragma once

#include "../../../../pbr/light/AreaShaping.hh"
#include "../../../../pbr/light/IesLookup.hh"
#include "../../../../pbr/light/SphericalDisk.hh"
#include "../../../../pbr/light/SphericalTriangle.hh"
#include "../../../../pbr/light/SphericalRectangle.hh"

namespace moonray {
namespace native {

struct LightSample
{
    float3 direction;
    float distance;
    float3 radiance;
    float pdf;              // per solid angle. 0 has no light
};

constant float kLightDistance = 1e20f;

inline bool inLightSet(const device Frame& frame, uint set, uint light)
{
    return !set || (frame.lightLists[set - 1 + light / 32] & (1u << (light % 32)));
}

inline bool inParentLightSets(const device Frame& frame, const device Path& path, uint light)
{
    for (uint i = 0; i < kParentLightSets && path.parentLightSets[i]; ++i) {
        if (!inLightSet(frame, path.parentLightSets[i], light)) return false;
    }
    return true;
}

inline void inheritLobeLightSet(device Path& path)
{
    if (!path.lobeLightSet) return;
    for (uint i = 0; i < kParentLightSets; ++i) {
        if (!path.parentLightSets[i]) {
            path.parentLightSets[i] = path.lobeLightSet;
            break;
        }
    }
    path.lobeLightSet = 0;
}

// Images are looked up by a table of cumulative rows, then one per row
inline float2 sampleImage(const device float* table, uint width, uint height, float2 u, thread float& density)
{
    uint row = 0, column = 0;
    for (uint high = height; high - row > 1;) {
        const uint middle = (row + high) / 2;
        if (table[middle] <= u.y) row = middle; else high = middle;
    }
    const device float* line = table + height + 1 + row * (width + 1);
    for (uint high = width; high - column > 1;) {
        const uint middle = (column + high) / 2;
        if (line[middle] <= u.x) column = middle; else high = middle;
    }
    const float rows = table[row + 1] - table[row], columns = line[column + 1] - line[column];
    density = rows * columns * width * height;
    return float2((column + saturate((u.x - line[column]) / max(columns, 1e-20f))) / width,
                  (row + saturate((u.y - table[row]) / max(rows, 1e-20f))) / height);
}

inline float2 aperturePoint(const device Frame& frame, float2 u)
{
    if (frame.apertureWidth) {
        float pdf;
        return 2.f * sampleImage(frame.curves + frame.apertureOffset, frame.apertureWidth,
                                  frame.apertureHeight, u, pdf) - 1.f;
    }
    if (!frame.apertureSides) return toDisk(u);
    const float pos = u.x * frame.apertureSides;
    const uint i = min(uint(pos), frame.apertureSides - 1), j = (i + 1) % frame.apertureSides;
    const device float* p = frame.curves + frame.apertureOffset;
    return sqrt(u.y) * mix(float2(p[2*i], p[2*i+1]), float2(p[2*j], p[2*j+1]), pos - i);
}

inline float imageDensity(const device float* table, uint width, uint height, float2 st)
{
    const uint row = min(uint(st.y * height), height - 1), column = min(uint(st.x * width), width - 1);
    const device float* line = table + height + 1 + row * (width + 1);
    return (table[row + 1] - table[row]) * (line[column + 1] - line[column]) * width * height;
}

inline float3 lightImage(const device Tile* tiles, const device Light& light, float2 st)
{
    constexpr sampler nearest(coord::normalized, address::clamp_to_edge, filter::nearest);
    return tiles[light.image].image.sample(nearest, st, level(0)).xyz;
}

inline float2 domeCoordinates(float3 d)
{
    float u = atan2(d.y, d.x) * (.5f * kInvPi);
    if (u < 0.f) u += 1.f;
    return float2(1.f - u, 1.f - acos(clamp(d.z, -1.f, 1.f)) * kInvPi);
}

// The part of a flat light that p can see through the spread, as center and
// half size. False when it is easier to use the whole light.
inline bool spreadBox(const device Light& light, float3 toLight, thread float2& center, thread float2& size)
{
    if (!kLightExtras || !(light.flags & LIGHT_SPREAD) || light.image >= 0) return false;
    const float2 p(-dot(toLight, float3(light.x)), -dot(toLight, float3(light.y)));
    const float2 half2(light.halfWidth, light.halfHeight);
    const float reach = abs(dot(toLight, float3(light.z))) * light.tanSpread;
    const float2 low = max(p - reach, -half2), high = min(p + reach, half2);
    center = .5f * (low + high);
    size = max(.5f * (high - low), 0.f);
    return light.type == LIGHT_RECT || 4.f * size.x * size.y < light.area;
}

// Emission by direction: shaping, or the eggcrate of an unshaped spread
inline float3 lightShape(const device Light& light, float3 direction)
{
    const float3 d(dot(direction, float3(light.x)), dot(direction, float3(light.y)), dot(direction, float3(light.z)));
    if (light.flags & LIGHT_SHAPED) {
        const bool sphere = light.type == LIGHT_SPHERE;
        float tint;
        const float white = pbr::areaEmissionWeight(d.x, d.y, sphere ? -d.z : d.z, light.focus, light.coneAngle,
                                                    light.coneSoftness, tint, sphere);
        return white + float3(light.focusTint) * tint;
    }
    if (light.flags & LIGHT_SPREAD) {
        const float2 part = max(1.f - abs(d.xy / (d.z * light.tanSpread)), 0.f);
        return part.x * part.y;
    }
    return 1.f;
}

inline float spotFalloff(uint curve, float t)
{
    t = saturate(t);
    switch (curve) {
    case 0: return t > 0.f ? 1.f : 0.f;
    case 2: return t * t;
    case 3: return t * (2.f - t);
    case 4: return t * t * (3.f - 2.f * t);
    default: return t;
    }
}

// Rationalized 1 - cos(theta_max) stays positive for tiny distant emitters.
inline float sphereCap(float radius2, float distance2)
{
    const float s2 = min(1.f, radius2 / distance2);
    return s2 / (1.f + sqrt(1.f - s2));
}

// Match unpackNormal. The minimum snorm code is unused by pack_float_to_snorm2x16.
// Transmission may see both hemispheres, so it draws without a cosine warp.
constant uint kNoLightNormal = 0x80008000u;

inline uint packLightNormal(float3 n)
{
    float2 p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if (n.z < 0.f) p = copysign(1.f - abs(p.yx), p);
    return pack_float_to_snorm2x16(p);
}

inline float3 lightSamplingNormal(uint packed)
{
    return packed == kNoLightNormal ? float3(0.f) : unpackNormal(packed);
}

// An untextured, full-spread emitter can be sampled directly in solid angle.
// Return zero to keep the existing area proposal. The choice depends on the
// light and the previous vertex only, never on a draw or the direction hit.
template<bool draw>
inline float closeLightPdf(const device Light& light, float3 toLight, float3 n,
                           float2 random, float3 ray, thread float2& q)
{
    if (light.image >= 0 || (light.flags & LIGHT_SPREAD) ||
        (light.type != LIGHT_RECT && light.type != LIGHT_DISK)) return 0.f;
    const float3 x(light.x), y(light.y), z(light.z);
    const float3 p(-dot(toLight, x), -dot(toLight, y), -dot(toLight, z));
    if (light.type == LIGHT_RECT) {
        pbr::SphericalRectangle rect;
        pbr::sphericalRectangleInit(rect, p.x, p.y, p.z, light.halfWidth, light.halfHeight);
        if (rect.solidAngle <= 0.f) return 0.f;
        pbr::CosineWarp warp;
        pbr::cosineWarpInit(warp, rect, dot(n, x), dot(n, y), -dot(n, z) * p.z);
        float u, v;
        if (draw) {
            u = 1.f - random.x;
            v = 1.f - random.y;
            pbr::cosineWarpSample(warp, u, v);
            float a, b;
            pbr::sphericalRectangleSample(rect, u, v, a, b);
            q = p.xy + float2(a, b);
        } else {
            // The inverse takes coordinates relative to the shading point.
            pbr::sphericalRectangleInvert(rect, dot(ray, x), dot(ray, y), u, v);
        }
        return pbr::cosineWarpPdf(warp, u, v) / rect.solidAngle;
    }
    const float3 local = p / light.halfWidth; // unit disk
    pbr::SphericalDisk disk;
    pbr::sphericalDiskInit(disk, local.x, local.y, local.z);
    if (disk.total <= 0.f) return 0.f;
    if (draw) {
        float a, b;
        const float pdf = pbr::sphericalDiskSample(disk, local.x, local.y, local.z, random.x, random.y, a, b);
        q = float2(a, b) * light.halfWidth;
        return pdf;
    }
    return pbr::sphericalDiskPdf(disk, dot(ray, x), dot(ray, y), dot(ray, z));
}

// The unshadowed light arriving at p from direction, if the ray meets the light
// The same triangle density is used for light draws and BSDF hits.
// The CPU's Arvo map switches to area sampling for small solid angles.
inline float meshAngle(float3 a, float3 u, float3 v)
{
    if (!pbr::sphericalTriangleNear(a, a + u, a + v)) return 0.f;
    const float omega = pbr::sphericalTriangleAngle(a, a + u, a + v);
    return omega > .001f && omega < 6.2f ? omega : 0.f;
}

inline float3 meshVector(const device float* data)
{
    return float3(data[0], data[1], data[2]);
}

inline LightSample meshEmission(const device Light& light, const device float* table, uint index,
                                float3 direction, float distance, float3 normal, float omega)
{
    const float cosine = -dot(normalize(normal), direction);
    if (!(cosine >= 1.e-5f && distance > kLightEpsilon)) return {};
    const device float* row = table + 10 * index;
    const float area = .5f * length(normal);
    const float prob = (row[9] - (index ? row[-1] : 0.f)) / light.area;
    const float pdf = omega > 0.f ? prob / omega : prob * distance * distance / (area * cosine);
    return {direction, distance, float3(light.radiance), pdf};
}

inline LightSample sampleMesh(const device Frame& frame, const device Light& light, float3 p, float2 random)
{
    const device float* table = frame.curves + light.meshStart;
    const float pick = random.x * light.area;
    uint left = 0, right = light.meshCount - 1;
    while (left < right) {
        const uint mid = (left + right) >> 1;
        if (pick < table[mid * 10 + 9]) right = mid;
        else left = mid + 1;
    }
    const device float* row = table + left * 10;
    const float prior = left ? row[-1] : 0.f;
    const float t = saturate((pick - prior) / (row[9] - prior));
    const float3 a = meshVector(row) - p, u = meshVector(row + 3), v = meshVector(row + 6);
    const float omega = meshAngle(a, u, v);
    float b, c;
    if (omega > 0.f) {
        pbr::sphericalTriangleSample(a, a + u, a + v, omega, t, random.y, b, c);
    } else {
        const float r = sqrt(t);
        b = r * (1.f - random.y);
        c = r * random.y;
    }
    const float3 segment = a + b * u + c * v;
    const float d = length(segment);
    if (!(d > kLightEpsilon)) return {};
    return meshEmission(light, table, left, segment / d, d, cross(u, v), omega);
}

inline LightSample hitMesh(const device Frame& frame, const device Light& light, float3 p, float3 wi, float limit)
{
    const device float* table = frame.curves + light.meshStart;
    LightSample best = {};
    for (uint i = 0; i < light.meshCount; ++i) {
        const device float* row = table + i * 10;
        const float3 a = meshVector(row) - p, u = meshVector(row + 3), v = meshVector(row + 6);
        const float3 normal = cross(u, v);
        const float det = dot(normal, wi);
        if (det == 0.f) continue;
        const float t = dot(normal, a) / det;
        if (!(t > kLightEpsilon && t < limit)) continue;
        const float3 q = cross(a, wi);
        const float b = dot(q, v) / det, c = -dot(q, u) / det;
        if (b < 0.f || c < 0.f || b + c > 1.f) continue;
        best = meshEmission(light, table, i, wi, t, normal, meshAngle(a, u, v));
        limit = t;
    }
    return best;
}

inline LightSample lightAlongOpen(const device Frame& frame, const device Tile* tiles, const device Light& light,
                              float3 p, float3 direction, float limit, bool camera, float3 n,
                              float drawnPdf = -1.f)
{
    LightSample s = {direction, kLightDistance, float3(light.radiance), 0.f};
    const float3 x(light.x), y(light.y), z(light.z);
    // Evaluate the same angular profile on emitter hits and light samples.
    // The area / solid-angle proposal stays unchanged in both MIS techniques.
    if (kLightExtras && light.ies) {
        s.radiance *= iesLookup(frame.curves + (light.ies - 1), -dot(direction, x),
                                dot(direction, y), -dot(direction, z));
    }
    switch (light.type) {
    case LIGHT_MESH:
        if (kFeatures & FEATURE_MESH_LIGHT) return hitMesh(frame, light, p, direction, limit);
        return {};
    case LIGHT_RECT:
    case LIGHT_DISK:
    case LIGHT_SPOT: {
        const float cosine = -dot(direction, z);
        if (abs(cosine) < kLightEpsilon) return s;
        if (!(light.flags & LIGHT_TWO_SIDED) && (cosine < 0.f) != bool(light.flags & LIGHT_REVERSE)) return s;
        const float3 toLight = float3(light.position) - p;
        const float t = -dot(toLight, z) / cosine;
        if (t <= 0.f || t > limit) return s;
        const float3 local = direction * t - toLight;
        float2 q(dot(local, x), dot(local, y));
        const float2 half2(light.halfWidth, light.halfHeight), unit = q / half2;
        if (light.type == LIGHT_RECT ? any(abs(unit) > 1.f) : dot(unit, unit) > 1.f) return s;
        const float toAngle = t * t / abs(cosine);
        s.distance = t;
        if (kLightExtras && light.type == LIGHT_SPOT) {
            const float height = -dot(toLight, z), focus = light.focalDistance;
            const float2 pool(light.focalRadius, light.focalRadiusY);
            const float2 at = ((height - focus) * q - focus * float2(dot(toLight, x), dot(toLight, y))) / height / pool;
            const float falloff = spotFalloff(light.falloff, (1.f - length(at)) * light.falloffGradient);
            float3 image = 1.f;
            if (light.image >= 0) image = lightImage(tiles, light, float2(.5f, .5f) + float2(.5f, -.5f) * at);
            s.radiance *= camera ? mix(float3(light.blackLevel), image, falloff) : image * falloff;
            s.pdf = toAngle / light.area;
            if (height <= focus * half2.x / (half2.x + pool.x)) {
                s.pdf *= square(half2.x / pool.x * (focus - height) / height);
            }
            return s;
        }
        // Direct draws already computed the density. A BSDF hit must recover it.
        const float closePdf = drawnPdf >= 0.f ? drawnPdf : camera ? 0.f :
            closeLightPdf<false>(light, toLight, n, float2(0.f), direction * t, q);
        s.pdf = closePdf > 0.f ? closePdf : toAngle / light.area;
        const float2 st = .5f - .5f * unit;
        if (light.image >= 0) {
            s.radiance *= lightImage(tiles, light, st);
            if (light.type == LIGHT_RECT) {
                s.pdf *= imageDensity(frame.distributions + light.distribution, light.imageWidth, light.imageHeight, st);
            }
        }
        if (kLightExtras && (light.flags & (LIGHT_SHAPED | LIGHT_SPREAD))) {
            s.radiance *= lightShape(light, direction);
            float2 center, size;
            if (spreadBox(light, toLight, center, size)) {
                s.pdf = maxOf(s.radiance) > 0.f && size.x * size.y > 0.f ? toAngle / (4.f * size.x * size.y) : 0.f;
            }
        }
        return s;
    }
    case LIGHT_SPHERE: {
        const float3 toLight = float3(light.position) - p;
        const float d2 = dot(toLight, toLight), r2 = square(light.halfHeight);
        const float along = dot(toLight, direction);
        const float3 miss = toLight - along * direction;
        const float half2 = r2 - dot(miss, miss);
        if (half2 < 0.f) return s;
        const bool inside = d2 < r2;
        const bool reverse = light.flags & LIGHT_REVERSE;
        if (inside && !reverse) return s;
        const float t = reverse ? along + sqrt(half2) : along - sqrt(half2);
        if (t <= 0.f || t > limit) return s;
        s.distance = t;
        s.pdf = inside ? .25f * kInvPi : .5f * kInvPi / sphereCap(r2, d2);
        if (light.image >= 0) {
            const float3 out = normalize(direction * t - toLight);
            const float3 n(dot(out, x), dot(out, y), dot(out, z));
            s.radiance *= lightImage(tiles, light, float2(atan2(-n.z, -n.x) * (.5f * kInvPi) + .5f,
                                                          acos(clamp(n.y, -1.f, 1.f)) * kInvPi));
        }
        if (kLightExtras && (light.flags & LIGHT_SHAPED)) s.radiance *= lightShape(light, direction);
        return s;
    }
    case LIGHT_CYLINDER: {
        if (!kLightExtras) return {};
        // Round y. Without an image only the side that can be seen is sampled.
        const float3 toLight = float3(light.position) - p;
        const float up = dot(toLight, y), slope = dot(direction, y);
        const float2 center(dot(toLight, x), dot(toLight, z)), way(dot(direction, x), dot(direction, z));
        const float r = light.halfWidth, a = dot(way, way), b = dot(center, way), d2 = dot(center, center);
        if (a < 1e-12f) return s;
        const float2 miss = center - way * (b / a);
        const float half2 = square(r) - dot(miss, miss);
        const bool reverse = light.flags & LIGHT_REVERSE;
        if ((!reverse && (d2 <= square(r) || b <= 0.f)) || half2 <= 0.f) return s;
        const float t = b / a + (reverse ? 1.f : -1.f) * sqrt(half2 / a);
        const float height = t * slope - up;
        if (t <= 0.f || t > limit || abs(height) > light.halfHeight) return s;
        const float2 out = (way * t - center) / r;
        const float cosine = (reverse ? 1.f : -1.f) * dot(way, out);
        if (cosine <= 1e-6f) return s;
        s.distance = t;
        const float nearAngle = d2 > square(r) ? acos(min(r / sqrt(d2), 1.f)) : 0.f;
        const float angle = light.image >= 0 ? kPi : (reverse ? kPi - nearAngle : nearAngle);
        s.pdf = t * t / (cosine * 4.f * angle * r * light.halfHeight);
        if (light.image >= 0) {
            const float turn = atan2(out.y, out.x) * (.5f * kInvPi);
            const float2 st(.5f - .5f * height / light.halfHeight, turn < 0.f ? turn + 1.f : turn);
            s.radiance *= lightImage(tiles, light, st);
            s.pdf *= imageDensity(frame.distributions + light.distribution, light.imageWidth, light.imageHeight, st);
        }
        return s;
    }
    case LIGHT_DISTANT:
        if (limit < kLightDistance || -dot(direction, z) < light.cosAngle) return s;
        if (light.image >= 0) {
            const float scale = .5f / sqrt(max(light.versine * (1.f - dot(direction, z)), 1e-20f));
            const float2 st = saturate(.5f - scale * float2(dot(direction, x), dot(direction, y)));
            s.radiance *= lightImage(tiles, light, st);
            s.pdf = imageDensity(frame.distributions + light.distribution, light.imageWidth, light.imageHeight, st) *
                    .125f / light.versine;
            return s;
        }
        s.pdf = .5f * kInvPi / max(light.versine, 1e-12f);
        return s;
    default: {
        if (limit < kLightDistance) return s;
        const float3 local(dot(direction, x), dot(direction, y), dot(direction, z));
        if ((light.flags & LIGHT_HEMISPHERE) && local.z < 0.f) return s;
        s.pdf = light.flags & LIGHT_HEMISPHERE ? .5f * kInvPi : .25f * kInvPi;
        if (light.image >= 0) {
            const float2 st = domeCoordinates(local);
            s.radiance *= lightImage(tiles, light, st);
            s.pdf = imageDensity(frame.distributions + light.distribution, light.imageWidth, light.imageHeight, st) *
                    .5f * kInvPi * kInvPi / max(sqrt(max(0.f, 1.f - local.z * local.z)), 1e-6f);
        }
        return s;
    }
    }
}

inline LightSample sampleLightOpen(const device Frame& frame, const device Tile* tiles, const device Light& light,
                               float3 p, float2 u, float3 n)
{
    float drawnPdf = 0.f;
    const float3 x(light.x), y(light.y), z(light.z);
    float3 direction;
    float limit = kInfinity;
    switch (light.type) {
    case LIGHT_MESH:
        if (kFeatures & FEATURE_MESH_LIGHT) return sampleMesh(frame, light, p, u);
        return {};
    case LIGHT_RECT:
    case LIGHT_DISK:
    case LIGHT_SPOT: {
        const float2 half2(light.halfWidth, light.halfHeight);
        float2 q, center, size;
        drawnPdf = closeLightPdf<true>(light, float3(light.position) - p, n, u, float3(0.f), q);
        if (drawnPdf > 0.f) {
            direction = float3(light.position) - p + q.x * x + q.y * y;
            break;
        }
        if (spreadBox(light, float3(light.position) - p, center, size)) {
            q = center + (1.f - 2.f * u) * size;
        } else if (light.type == LIGHT_DISK) {
            q = toDisk(u) * half2;
        } else if (kLightExtras && light.type == LIGHT_SPOT) {
            // Over the lens, or from nearby over the pool of light
            const float3 local = p - float3(light.position);
            const float height = dot(local, z), focus = light.focalDistance;
            const float2 pool(light.focalRadius, light.focalRadiusY);
            q = height > focus * half2.x / (half2.x + pool.x) ? toDisk(u) * half2
                : (height * toDisk(u) * pool - focus * float2(dot(local, x), dot(local, y))) / (height - focus);
        } else {
            float density;
            const float2 st = light.image < 0 ? u : sampleImage(frame.distributions + light.distribution,
                                                                light.imageWidth, light.imageHeight, u, density);
            q = (1.f - 2.f * st) * half2 * .999999f;
        }
        direction = float3(light.position) + q.x * x + q.y * y - p;
        break;
    }
    case LIGHT_SPHERE: {
        const float3 toLight = float3(light.position) - p;
        const float d2 = dot(toLight, toLight), r2 = square(light.halfHeight);
        const bool inside = d2 < r2;
        if (inside && !(light.flags & LIGHT_REVERSE)) return {};
        const float q = u.x * (inside ? 2.f : sphereCap(r2, d2));
        const float c = 1.f - q;
        const float s = sqrt(q * (2.f - q)), phi = 2.f * kPi * u.y;
        direction = basisAround(inside ? float3(0, 0, 1) : normalize(toLight)).toGlobal(float3(s * cos(phi), s * sin(phi), c));
        break;
    }
    case LIGHT_CYLINDER: {
        if (!kLightExtras) return {};
        const float3 toLight = float3(light.position) - p;
        const float2 center(dot(toLight, x), dot(toLight, z));
        const float r = light.halfWidth, d = length(center);
        const bool reverse = light.flags & LIGHT_REVERSE;
        if (d <= r && !reverse) return {};
        float2 out;
        float height;
        if (light.image >= 0) {
            float density;
            const float2 st = sampleImage(frame.distributions + light.distribution,
                                          light.imageWidth, light.imageHeight, u, density);
            out = float2(cos(2.f * kPi * st.y), sin(2.f * kPi * st.y));
            height = 1.f - 2.f * st.x;
            if ((reverse ? -1.f : 1.f) * dot(out, center + out * r) >= 0.f) return {};
        } else {
            // The far arc is the complement of the front cap. From inside,
            // all azimuths are visible and even the centre has a valid basis.
            const float nearAngle = d > r ? acos(r / d) : 0.f;
            const float angle = (2.f * u.y - 1.f) * (reverse ? kPi - nearAngle : nearAngle);
            const float2 axis = d > r ? (reverse ? center : -center) / d : float2(1, 0);
            out = cos(angle) * axis + sin(angle) * float2(-axis.y, axis.x);
            height = 2.f * u.x - 1.f;
        }
        direction = toLight + r * (out.x * x + out.y * z) + height * .999999f * light.halfHeight * y;
        break;
    }
    case LIGHT_DISTANT: {
        if (light.image >= 0) {
            float density;
            const float2 st = sampleImage(frame.distributions + light.distribution,
                                          light.imageWidth, light.imageHeight, u, density);
            const float2 q = st - .5f;
            if (dot(q, q) > .25f) return LightSample{};
            // Equal-area disk to spherical cap, including rejected corners in the PDF.
            const float b = 4.f * light.versine;
            const float zz = b * dot(q, q) - 1.f;
            const float scale = -sqrt(max(0.f, b * (1.f - zz)));
            return {normalize(scale * (q.x * x + q.y * y) + zz * z), kLightDistance,
                    float3(light.radiance) * lightImage(tiles, light, st), density * .125f / light.versine};
        }
        // 1 - cos keeps its precision for the sun
        const float v = u.x * light.versine;
        const float s = sqrt(max(0.f, v * (2.f - v))), phi = 2.f * kPi * u.y;
        LightSample result;
        result.direction = -(s * cos(phi) * x + s * sin(phi) * y + (1.f - v) * z);
        result.distance = kLightDistance;
        result.radiance = float3(light.radiance);
        result.pdf = .5f * kInvPi / max(light.versine, 1e-12f);
        return result;
    }
    default: {
        float c, phi;
        if (light.image >= 0) {
            float density;
            const float2 st = sampleImage(frame.distributions + light.distribution,
                                          light.imageWidth, light.imageHeight, u, density);
            c = cos((1.f - st.y) * kPi);
            phi = (1.f - st.x) * 2.f * kPi;
        } else {
            c = light.flags & LIGHT_HEMISPHERE ? u.x : 1.f - 2.f * u.x;
            phi = 2.f * kPi * u.y;
        }
        const float s = sqrt(max(0.f, 1.f - c * c));
        direction = s * cos(phi) * x + s * sin(phi) * y + c * z;
        break;
    }
    }
    return lightAlongOpen(frame, tiles, light, p, normalize(direction), limit, false, n, drawnPdf);
}

// Transform both MIS techniques into the same shutter-open frame. Rigid
// motion leaves distance, projected area and solid angle unchanged.
inline float3 lightOpenPoint(const device Light& light, float3 p, float t)
{
    const float3 center(light.position);
    return center + shutterRotate(p - center - t * float3(light.motionShift),
                                   float3(light.rotation), light.motionCos, -t);
}

inline LightSample lightAlong(const device Frame& frame, const device Tile* tiles, const device Light& light,
                              float3 p, float3 direction, float limit, bool camera, float t, float3 n)
{
    if (!kLightExtras || !(light.flags & LIGHT_MOVING))
        return lightAlongOpen(frame, tiles, light, p, direction, limit, camera, n);
    const float3 d = shutterRotate(direction, float3(light.rotation), light.motionCos, -t);
    n = shutterRotate(n, float3(light.rotation), light.motionCos, -t);
    LightSample s = lightAlongOpen(frame, tiles, light, lightOpenPoint(light, p, t), d, limit, camera, n);
    s.direction = direction;
    return s;
}

inline LightSample sampleLight(const device Frame& frame, const device Tile* tiles, const device Light& light,
                               float3 p, float2 u, float t, float3 n)
{
    if (!kLightExtras || !(light.flags & LIGHT_MOVING)) return sampleLightOpen(frame, tiles, light, p, u, n);
    n = shutterRotate(n, float3(light.rotation), light.motionCos, -t);
    LightSample s = sampleLightOpen(frame, tiles, light, lightOpenPoint(light, p, t), u, n);
    if (s.pdf > 0.f) s.direction = shutterRotate(s.direction, float3(light.rotation), light.motionCos, t);
    return s;
}

// ---- light filters

inline float3 rowsTimes(const device float* rows, float3 p, float w)
{
    const float4 v(p, w);
    return float3(dot(v, float4(rows[0], rows[1], rows[2], rows[3])),
                  dot(v, float4(rows[4], rows[5], rows[6], rows[7])),
                  dot(v, float4(rows[8], rows[9], rows[10], rows[11])));
}

inline float3 curveAt(const device float* curve, float t)
{
    const float at = saturate(t) * kCurveSteps;
    const int low = min(int(at), kCurveSteps - 1);
    const device float* c = curve + 3 * low;
    return mix(float3(c[0], c[1], c[2]), float3(c[3], c[4], c[5]), at - low);
}

inline float3 filterLocal(const device Frame& frame, const device LightFilter& f, const device Light& light,
                          float3 v, float w, float t)
{
    if (f.motion < 0) {
        if (f.motion == -3) {
            if (light.flags & LIGHT_MOVING) v = shutterRotate(v, float3(light.rotation), light.motionCos, -t);
            return float3(dot(v, float3(light.x)), dot(v, float3(light.y)), dot(v, float3(light.z)));
        }
        if (f.motion == -2)
            v = w > 0.f ? lightOpenPoint(light, v, t) : shutterRotate(v, float3(light.rotation), light.motionCos, -t);
        return rowsTimes(f.toFilter, v, w);
    }
    const device float* a = frame.curves + f.motion;
    const device float* b = a + 16;
    v -= w * mix(float3(a[0], a[1], a[2]), float3(b[0], b[1], b[2]), t);
    const float4 q0(a[3], a[4], a[5], a[6]), q1(b[3], b[4], b[5], b[6]);
    const float angle = acos(clamp(dot(q0, q1), 0.f, 1.f));
    const float4 q = angle < 1e-4f ? normalize(mix(q0, q1, t)) :
                     (sin((1.f - t) * angle) * q0 + sin(t * angle) * q1) / sin(angle);
    v += 2.f * cross(q.xyz, cross(q.xyz, v) - q.w * v);
    // Invert the interpolated scale, including shear, as in RodLightFilter.
    const float3 x = mix(float3(a[7], a[8], a[9]), float3(b[7], b[8], b[9]), t);
    const float3 y = mix(float3(a[10], a[11], a[12]), float3(b[10], b[11], b[12]), t);
    const float3 z = mix(float3(a[13], a[14], a[15]), float3(b[13], b[14], b[15]), t);
    return float3(dot(v, cross(y, z)), dot(v, cross(z, x)), dot(v, cross(x, y))) / dot(x, cross(y, z));
}

// Match pbr/core/Util.h quadraticBSplineWarp.
inline float cookieWarp(float r)
{
    if (r < 1.f / 6.f) return pow(6.f * r, 1.f / 3.f) - 1.5f;
    if (r >= 5.f / 6.f) return 1.5f - pow(6.f * (1.f - r), 1.f / 3.f);
    float u = (6.f * r - 3.f) * .25f;
    for (int j = 0; j < 4; ++j) u = (8.f * u * u * u - 12.f * r + 6.f) / (12.f * u * u - 9.f);
    return u;
}

// Sparse Tree4 records from NativeSparseGrid.h. Probe the finest block
// first. Empty slots terminate each chain, even for an all-background grid.
inline float sparseVoxel(const device float* grid, int3 p)
{
    const uint mask = as_type<uint>(grid[19]);
    for (uint level = 1; level <= 3; ++level) {
        const int low = level == 1 ? 7 : level == 2 ? 127 : 4095;
        const int3 key = p & ~low;
        const uint3 q = as_type<uint3>(key) >> 3;
        uint h = q.x * 73856093u ^ q.y * 19349663u ^ q.z * 83492791u;
        for (;;) {
            const device float* entry = grid + 20 + 5 * (h++ & mask);
            const uint kind = uint(entry[3]);
            if (kind == 0) break;
            if ((kind == level || (kind == 4 && level == 1)) &&
                all(int3(as_type<int>(entry[0]), as_type<int>(entry[1]), as_type<int>(entry[2])) == key)) {
                if (kind != 4) return entry[4];
                const int3 local = p & 7;
                return grid[as_type<uint>(entry[4]) + local.x * 64 + local.y * 8 + local.z];
            }
        }
    }
    return grid[18];
}

inline float sparseInterpolate(float3 v, float t, bool quadratic)
{
    if (!quadratic) return mix(v.x, v.y, t);
    return t * (t * (.5f * (v.x + v.z) - v.y) + .5f * (v.z - v.x)) + v.y;
}

inline float sparseSample(const device float* grid, float3 p, uint mode)
{
    float3 index = rowsTimes(grid, p, 1.f);
    if (grid[12] != 0.f) {
        index.xy *= grid[12] / (grid[13] * index.z + 1.f);
        index.z *= grid[14];
        index += float3(grid[15], grid[16], grid[17]);
    }
    if (!all(isfinite(index)) || any(abs(index) >= 2147483648.f)) return grid[18];
    if (mode == 0) return sparseVoxel(grid, int3(round(index)));
    const bool quadratic = mode == 2;
    const int count = quadratic ? 3 : 2;
    const int3 start = int3(floor(index)) - int(quadratic);
    const float3 t = index - floor(index);
    float3 x = 0.f;
    for (int i = 0; i < count; ++i) {
        float3 y = 0.f;
        for (int j = 0; j < count; ++j) {
            float3 z = 0.f;
            for (int k = 0; k < count; ++k)
                z[k] = sparseVoxel(grid, start + int3(i, j, k));
            y[j] = sparseInterpolate(z, t.z, quadratic);
        }
        x[i] = sparseInterpolate(y, t.y, quadratic);
    }
    return sparseInterpolate(x, t.x, quadratic);
}

// FloatRampControl uses the left knot's interpolation mode. Its final
// endpoint belongs to the last span, including constant spans.
inline float densityRamp(const device float* knots, float x)
{
    const int n = int(knots[0]);
    if (n == 0) return 0.f;
    knots++;
    if (x < knots[0] || n == 1) return knots[1];
    if (x > knots[4 * (n - 1)]) return knots[4 * (n - 1) + 1];
    int lo = 0, hi = n - 1;
    while (hi > lo + 1) {
        const int mid = (lo + hi) / 2;
        if (knots[4 * mid] > x) hi = mid;
        else lo = mid;
    }
    const device float* a = knots + 4 * lo;
    const float h = a[4] - a[0], b = a[1], c = a[5];
    if (h <= 1.e-6f) return b;
    const float t = (x - a[0]) / h, tt = t*t;
    switch (int(a[2])) {
    case 0: return b;
    case 1: return mix(b, c, t);
    case 2: return mix(b, c, tt);
    case 3: return mix(b, c, t * (2.f - t));
    case 4: return mix(b, c, sin(t * 1.57079632679f));
    case 5: {
        const float u = lo == 0 ? b : a[-3], v = hi + 1 == n ? c : a[9];
        return b + .5f*t*((c-u) + t*((2.f*u-5.f*b+4.f*c-v) + t*(3.f*(b-c)+v-u)));
    }
    default:
        return mix(b, c, tt*(3.f-2.f*t)) + h*t*(1.f-t)*((1.f-t)*a[3] - t*a[7]);
    }
}

inline float3 vdbFilter(const device Frame& frame, const device LightFilter& f,
                        float3 p, float t, Random rng)
{
    float3 v = mix(rowsTimes(f.toFilter, p, 1.f), rowsTimes(f.toScreen, p, 1.f), t);
    if (f.radius > 0.f) {
        const float2 u = rng.pair();
        const float w = rng.pair().x;
        if (f.edge == 0.f) v += f.radius * float3(cookieWarp(u.x), cookieWarp(u.y), cookieWarp(w));
        else {
            const float z = 2.f*u.x - 1.f, r = sqrt(max(0.f, 1.f-z*z)), phi = 6.28318530718f*u.y;
            v += f.radius * pow(w, 1.f/3.f) * float3(r*cos(phi), r*sin(phi), z);
        }
    }
    float d = f.motion < 0 ? 1.f : sparseSample(frame.curves + f.motion, v, f.mode);
    if (f.flags & LIGHTFILTER_INVERT) d = 1.f - d;
    return mix(float3(f.color), float3(1.f), max(0.f, densityRamp(frame.curves + f.curve, d)));
}

inline float3 cookieRGB(const device float* c) { return float3(c[0], c[1], c[2]); }

inline float3 cookieValue(const device Frame& frame, const device Tile* tiles,
                          const device LightFilter& f, const device float* c, float3 p, float t, Random rng)
{
    const float3 v = p - mix(cookieRGB(c), cookieRGB(c + 6), t);
    const float3 axis = mix(cookieRGB(c + 3), cookieRGB(c + 9), t);
    const bool sphere = f.mode == 2;
    const float outside = c[19] == 1.f ? 1.f : 0.f;
    if (!sphere && dot(v, axis) < 0.f) return outside;
    const float d = length(v);
    float radius = c[15];
    if (d > c[12]) {
        const int i = d <= c[13] ? 0 : 1;
        const float span = c[13 + i] - c[12 + i];
        radius = span > 0.f ? mix(c[15 + i], c[16 + i], saturate((d - c[12 + i]) / span)) : c[16 + i];
    }
    float2 offset = 0.f;
    if (radius != 0.f) {
        const float2 u = rng.pair();
        offset = radius * (c[18] == 0.f ? float2(cookieWarp(u.x), cookieWarp(u.y)) : toDisk(u));
    }
    const float3 a = rowsTimes(f.toFilter, p, 1.f), b = rowsTimes(f.toScreen, p, 1.f);
    float2 st;
    if (sphere) {
        float3 dir = mix(a, b, t);
        dir = dot(dir, dir) > 0.f ? normalize(dir) : float3(0.f, 0.f, -1.f);
        dir = normalize(basisAround(dir).toGlobal(float3(offset, 1.f)));
        st = float2(fract(atan2(dir.z, dir.x) * (.5f * kInvPi)), 1.f - atan2(length(dir.xz), dir.y) * kInvPi);
    } else {
        st = mix(a.xy / a.z, b.xy / b.z, t) + .5f + offset;
        if (!all(isfinite(st))) return outside;
        if ((f.mode != 3 || c[19] != 2.f) && (any(st < 0.f) || any(st > 1.f))) return outside;
    }
    if (f.mode == 3) {
        GraphContext ctx = {};
        ctx.st = st;
        float3 value(f.color);
        if (kMapPrograms && f.cookieTexture < -1) value *= evaluateMap(frame, tiles, -2 - f.cookieTexture, ctx);
        else if (f.cookieTexture >= 0) value *= sampleTexture(frame, tiles, f.cookieTexture, st, float2(0.f));
        value = mix(float3(1.f), value, f.density);
        return f.flags & LIGHTFILTER_INVERT ? 1.f - value : value;
    }
    st = clamp(st, float2(sphere ? 0.f : .0005f, .0005f), float2(.9995f));
    float3 value = float3(f.color);
    const int w = int(c[20]), h = int(c[21]);
    if (w && h) {
        const float2 pos = clamp(st * float2(w, h) - .5f, 0.f, float2(w - 1, h - 1));
        const int2 lo = int2(pos), hi = min(lo + 1, int2(w - 1, h - 1));
        const device float* row0 = c + 22 + 3 * lo.y * w;
        const device float* row1 = c + 22 + 3 * hi.y * w;
        value = mix(mix(cookieRGB(row0 + 3 * lo.x), cookieRGB(row0 + 3 * hi.x), fract(pos.x)),
                    mix(cookieRGB(row1 + 3 * lo.x), cookieRGB(row1 + 3 * hi.x), fract(pos.x)), fract(pos.y));
    }
    value = mix(float3(1.f), value, f.density);
    return f.flags & LIGHTFILTER_INVERT ? 1.f - value : value;
}

inline float3 filterValue(const device Frame& frame, const device LightFilter& f, float3 p, thread const LightSample& s,
                          const device Light& light, float t)
{
    const device float* curve = frame.curves + max(f.curve, 0);
    const bool invert = f.flags & LIGHTFILTER_INVERT;
    switch (f.type) {
    case LIGHTFILTER_CONSTANT: return float3(f.color);
    case LIGHTFILTER_DECAY: {
        const float d = s.distance;
        const float scale = d < f.nearDistance ? square(d / f.nearDistance) : 1.f;
        const bool close = f.flags & LIGHTFILTER_NEAR, away = f.flags & LIGHTFILTER_FAR;
        if ((close && d < f.range[0]) || (away && d > f.range[3])) return 0.f;
        if (close && d < f.range[1]) return scale * (d - f.range[0]) / (f.range[1] - f.range[0]);
        if (away && d > f.range[2]) return scale * (f.range[3] - d) / (f.range[3] - f.range[2]);
        return scale;
    }
    case LIGHTFILTER_ROD: {
        const float3 q = abs(filterLocal(frame, f, light, p, 1.f, t)) - float3(f.corner[0], f.corner[1], f.corner[2]);
        const float r = length(max(q, 0.f)) + min(maxOf(q), 0.f) - f.radius;
        float scale = r <= 0.f ? 0.f : r < f.edge ? curveAt(curve, r / f.edge).x : 1.f;
        if (invert) scale = 1.f - scale;
        return mix(float3(f.color), float3(1.f), mix(1.f, scale, f.density));
    }
    case LIGHTFILTER_BARN_DOOR: {
        float3 at = filterLocal(frame, f, light, p, 1.f, t);
        if (at.z < f.front && f.mode != 2) return f.mode == 0 ? 0.f : 1.f;
        if (f.flags & LIGHTFILTER_PHYSICAL) {
            const float3 wi = filterLocal(frame, f, light, s.direction, 0.f, t);
            at += (f.focalDistance - at.z) / wi.z * wi;
        }
        const float3 screen = rowsTimes(f.toScreen, at, 1.f);
        const float2 xy = screen.xy / screen.z;
        const float2 off = xy - clamp(xy, float2(f.corner[0], f.corner[1]), float2(f.corner[2], f.corner[3]));
        const float2 scaled = off * float2(f.edges[off.x < 0.f ? 0 : 2], f.edges[off.y < 0.f ? 1 : 3]);
        const float r = length(off), end = r / length(scaled);
        float scale = r <= f.radius ? 1.f : r < end ? curveAt(curve, (r - f.radius) / (end - f.radius)).x : 0.f;
        if (invert) scale = 1.f - scale;
        return mix(float3(1.f), float3(f.color) * scale, f.density);
    }
    case LIGHTFILTER_RAMP: {
        float d = s.distance;
        if (!(f.flags & LIGHTFILTER_TO_LIGHT)) {
            const float3 local = rowsTimes(f.toFilter, p, 1.f);
            d = f.flags & LIGHTFILTER_RADIAL ? length(local) : f.flags & LIGHTFILTER_MIRROR ? abs(local.z)
                                                                                            : max(local.z, 0.f);
        }
        return mix(float3(1.f), curveAt(curve, (d - f.range[0]) * f.range[1]) * float3(f.color), f.density);
    }
    default: return 1.f;
    }
}

inline float3 filterLight(const device Frame& frame, const device Tile* tiles, uint first, float3 p, thread const LightSample& s,
                          uint diffuse, uint specular, const device Light& light, float t, Random rng)
{
    if (!kLightExtras) return 1.f;
    // Preorder links let first-child chains share the same register.
    // Preserve authored order for subtraction and stochastic cookies.
    float3 stack[kFilterRegisters];
    uint depth = 0;
    float3 total = 1.f;
    for (uint i = first; frame.filters[i].type != LIGHTFILTER_END; ++i) {
        const device LightFilter& f = frame.filters[i];
        float3 next;
        if (f.type == LIGHTFILTER_COMBINE) {
            next = f.mode == 2 || f.mode == 3 ? 0.f : 1.f;
            if (f.children) continue;
        } else {
            // LightFilter.hh pairs each indirect selection with its first-bounce mode.
            if (f.type == LIGHTFILTER_CONSTANT && f.mode) {
                const uint count = f.mode <= 2 ? diffuse + specular : f.mode <= 4 ? diffuse : specular;
                const bool active = (f.mode & 1u) ? count > 0 : count == 1;
                next = active ? float3(f.color) : float3(1.f);
            } else if ((kFeatures & FEATURE_SPARSE_GRID) && f.type == LIGHTFILTER_VDB) {
                next = vdbFilter(frame, f, p, t, rng);
                if (f.radius > 0.f) rng.dimension += 2;
            } else if (f.type == LIGHTFILTER_COOKIE) {
                rng.dimension += 1;
                next = cookieValue(frame, tiles, f, frame.curves + f.curve, p, t, rng);
            } else {
                next = filterValue(frame, f, p, s, light, t);
            }
        }
        uint node = i;
        while (frame.filters[node].parent) {
            const uint flags = frame.filters[node].flags;
            node = frame.filters[node].parent - 1;
            const uint mode = frame.filters[node].mode;
            const bool initial = flags & LIGHTFILTER_FIRST;
            const float3 prior = initial ? float3(mode == 2 || mode == 3 ? 0.f : 1.f) : stack[--depth];
            switch (mode) {
            case 0: next = prior * next; break;
            case 1: next = min(prior, next); break;
            case 2: next = max(prior, next); break;
            case 3: next = prior + next; break;
            default: if (!initial) next = prior - next; break;
            }
            if (!(flags & LIGHTFILTER_LAST)) {
                stack[depth++] = next;
                break;
            }
            if (mode == 3) next = min(next, 1.f);
            if (mode == 4) next = max(next, 0.f);
        }
        if (!depth) total *= next;
    }
    return total;
}

} // namespace native
} // namespace moonray
