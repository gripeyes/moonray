// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

// Lights of the native Metal renderer.

#pragma once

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

// The unshadowed light arriving at p from direction, if the ray meets the light
inline LightSample lightAlong(const device Frame& frame, const device Tile* tiles, const device Light& light,
                              float3 p, float3 direction, float limit)
{
    LightSample s = {direction, kLightDistance, float3(light.radiance), 0.f};
    const float3 x(light.x), y(light.y), z(light.z);
    switch (light.type) {
    case LIGHT_RECT:
    case LIGHT_DISK: {
        const float cosine = -dot(direction, z);
        if (abs(cosine) < kLightEpsilon) return s;
        if (!(light.flags & LIGHT_TWO_SIDED) && (cosine < 0.f) != bool(light.flags & LIGHT_REVERSE)) return s;
        const float3 toLight = float3(light.position) - p;
        const float t = -dot(toLight, z) / cosine;
        if (t <= 0.f || t > limit) return s;
        const float3 local = direction * t - toLight;
        const float2 q(dot(local, x), dot(local, y));
        if (light.type == LIGHT_RECT ? abs(q.x) > light.halfWidth || abs(q.y) > light.halfHeight
                                     : dot(q, q) > light.halfHeight * light.halfHeight) return s;
        s.distance = t;
        s.pdf = t * t / (light.area * abs(cosine));
        if (light.image >= 0) {
            const float2 st = .5f - .5f * float2(q.x / light.halfWidth, q.y / light.halfHeight);
            s.radiance *= lightImage(tiles, light, st);
            s.pdf *= imageDensity(frame.distributions + light.distribution, light.imageWidth, light.imageHeight, st);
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
        const float t = inside ? along + sqrt(half2) : along - sqrt(half2);
        if (t <= 0.f || t > limit) return s;
        s.distance = t;
        s.pdf = inside ? .25f * kInvPi : .5f * kInvPi / max(1.f - sqrt(1.f - r2 / d2), 1e-7f);
        return s;
    }
    case LIGHT_DISTANT:
        if (limit < kLightDistance || -dot(direction, z) < light.cosAngle) return s;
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

inline LightSample sampleLight(const device Frame& frame, const device Tile* tiles, const device Light& light,
                               float3 p, float2 u)
{
    const float3 x(light.x), y(light.y), z(light.z);
    float3 direction;
    float limit = kInfinity;
    switch (light.type) {
    case LIGHT_RECT:
    case LIGHT_DISK: {
        float2 q;
        if (light.type == LIGHT_DISK) {
            q = toDisk(u) * light.halfHeight;
        } else {
            float density;
            const float2 st = light.image < 0 ? u : sampleImage(frame.distributions + light.distribution,
                                                                light.imageWidth, light.imageHeight, u, density);
            q = (1.f - 2.f * st) * float2(light.halfWidth, light.halfHeight) * .999999f;
        }
        direction = float3(light.position) + q.x * x + q.y * y - p;
        break;
    }
    case LIGHT_SPHERE: {
        const float3 toLight = float3(light.position) - p;
        const float d2 = dot(toLight, toLight), r2 = square(light.halfHeight);
        const bool inside = d2 < r2;
        const float lowest = inside ? 2.f : 1.f - sqrt(1.f - r2 / d2);
        const float c = 1.f - u.x * lowest * .99999f;
        const float s = sqrt(max(0.f, 1.f - c * c)), phi = 2.f * kPi * u.y;
        direction = basisAround(normalize(toLight)).toGlobal(float3(s * cos(phi), s * sin(phi), c));
        break;
    }
    case LIGHT_DISTANT: {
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
    return lightAlong(frame, tiles, light, p, normalize(direction), limit);
}

} // namespace native
} // namespace moonray
