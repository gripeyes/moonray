// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// DWA glitter uses Worley v2 sphere/footprint overlap, before constructing
// the macroflake, stochastic microflake and dense microfacet BSDF lobes.
// Included inside moonray::native after NativeMath.h.

constant constexpr float kGlitterEpsilon = 1.e-6f;

struct GlitterDeformation
{
    float3 x, y, z;
    float2 scale;
    float shear;
    bool enabled;
};

inline GlitterDeformation glitterDeformation(float3 currentS, float3 currentT,
                                             float3 referenceS, float3 referenceT)
{
    GlitterDeformation result{};
    const float3 currentCross = cross(currentS, currentT);
    const float3 referenceCross = cross(referenceS, referenceT);
    if (length(currentCross) < kGlitterEpsilon || length(referenceCross) < kGlitterEpsilon) {
        return result;
    }

    const float3 currentX = normalize(currentS);
    const float3 currentY = normalize(cross(normalize(currentCross), currentX));
    result.z = normalize(referenceCross);
    result.x = normalize(referenceS);
    result.y = normalize(cross(result.z, result.x));
    result.scale = abs(float2(dot(currentS, currentX), dot(currentT, currentY)) /
                       float2(dot(referenceS, result.x), dot(referenceT, result.y)));
    result.shear = dot(normalize(referenceT), result.x) - dot(normalize(currentT), currentX);
    result.enabled = true;
    return result;
}

struct GlitterWorleyTables
{
    const device float* permutation;
    const device packed_float3* centers;
    const device packed_float3* normals;
    const device float* pointProbabilityHigh;
    const device float* styleRandoms;
};

inline GlitterWorleyTables glitterTables(const device float* data)
{
    const device float* centers = data + kGlitterTableSize;
    const device float* normals = centers + 3u * kGlitterTableSize;
    const device float* probabilities = normals + 3u * kGlitterTableSize;
    return {data, reinterpret_cast<const device packed_float3*>(centers),
            reinterpret_cast<const device packed_float3*>(normals),
            probabilities, probabilities + kGlitterProbabilityCount};
}

struct GlitterFootprint
{
    float3 position;
    float3 normal;
    float area;
    float radius;
    float searchRadius;
    float microfacetBlend;
    GlitterDeformation deformation;
};

inline GlitterFootprint makeGlitterFootprint(float3 position, float3 normal, float3 dPds, float3 dPdt,
                                             float2 dx, float2 dy, float density,
                                             float searchRadiusFactor, float lodQuality)
{
    dPds *= density;
    dPdt *= density;
    GlitterFootprint footprint{};
    footprint.position = position * density;
    footprint.normal = normalize(normal);
    footprint.area = length(cross(dPds * dx.x + dPdt * dx.y, dPds * dy.x + dPdt * dy.y));
    footprint.radius = sqrt(footprint.area / M_PI_F);
    footprint.searchRadius = footprint.radius * searchRadiusFactor;
    const int blendStart = int(100.f + 800.f * saturate(lodQuality));
    const int blendEnd = min(4 * blendStart, int(kGlitterMaxFlakes));
    const float estimatedFeatures = floor(3.f * footprint.area + 1.f);
    footprint.microfacetBlend = saturate((estimatedFeatures - float(blendStart)) /
                                         float(blendEnd - blendStart));
    return footprint;
}

struct GlitterFlake
{
    float weight;
    ushort id;
    ushort style;
    float2 uv;
};

inline int glitterPerm(const thread GlitterWorleyTables& table, int index)
{
    return int(table.permutation[uint(index) & (kGlitterTableSize - 1)]);
}

inline float glitterOverlap(const thread GlitterFootprint& hit, float3 offset, float radius,
                            thread float2& uv)
{
    const float height = dot(offset, hit.normal);
    const float diskRadiusSquared = radius * radius - height * height;
    if (diskRadiusSquared < kGlitterEpsilon) return 0.f;
    float diskRadius = sqrt(diskRadiusSquared);
    float3 diskOffset = offset - height * hit.normal;
    if (hit.deformation.enabled) {
        const thread GlitterDeformation& deformation = hit.deformation;
        diskRadius *= min(1.f, min(deformation.scale.x, deformation.scale.y));
        diskOffset.x -= deformation.shear * diskOffset.y;
        diskOffset = dot(diskOffset, deformation.x) * deformation.scale.x * deformation.x +
                     dot(diskOffset, deformation.y) * deformation.scale.y * deformation.y +
                     dot(diskOffset, deformation.z) * deformation.z;
    }
    const float distance = length(diskOffset);
    const float overlap = clamp(diskRadius + hit.radius - distance,
                                0.f, 2.f * min(diskRadius, hit.radius));
    const Basis disk = basisAround(hit.normal);
    uv = float2(dot(disk.x, diskOffset), -dot(disk.y, diskOffset)) / diskRadius;
    const float area = M_PI_F * overlap * overlap;
    return area > hit.area ? 1.f : area / hit.area;
}

inline void gatherGlitterCell(const thread GlitterWorleyTables& table,
                              const thread GlitterFootprint& hit, int3 cell,
                              int seed, float jitter, float2 radii, float2 styleCdf,
                              thread GlitterFlake* flakes, thread uint& count)
{
    const uint id = uint(glitterPerm(table, cell.x + glitterPerm(table, cell.y + glitterPerm(table, cell.z))));
    uint hash = (id + uint(seed)) & (kGlitterTableSize - 1);
    const float probability = table.centers[glitterPerm(table, int(hash + 5))].x;
    uint pointCount = 1;
    while (pointCount < 9 && probability >= table.pointProbabilityHigh[pointCount]) ++pointCount;
    for (uint i = 0; i < pointCount && count < kGlitterMaxFlakes; ++i) {
        const float3 center = float3(cell) + 0.5f + (float3(table.centers[hash]) - 0.5f) * jitter;
        const float styleValue = table.styleRandoms[(7u * hash) & (kGlitterStyleTableSize - 1)];
        const uint style = uint(styleValue > styleCdf.x);
        if (styleValue <= styleCdf.y) {
            float2 uv;
            const float weight = glitterOverlap(hit, hit.position - center, radii[style], uv);
            if (weight > kGlitterEpsilon) flakes[count++] = {weight, ushort(hash), ushort(style), uv};
        }
        hash = (hash + 1) & (kGlitterTableSize - 1);
    }
}

inline uint gatherGlitter(const thread GlitterWorleyTables& table, const thread GlitterFootprint& hit,
                          int seed, float jitter, float2 radii, float2 styleFrequency,
                          thread GlitterFlake* flakes)
{
    const float2 styleCdf = float2(styleFrequency.x, styleFrequency.x + styleFrequency.y) /
                            max(1.f, styleFrequency.x + styleFrequency.y);
    const float radius = max(radii.x, radii.y) + hit.searchRadius;
    const int3 center = int3(floor(hit.position));
    uint count = 0;
    gatherGlitterCell(table, hit, center, seed, jitter, radii, styleCdf, flakes, count);
    if (any(floor(hit.position - radius) != floor(hit.position + radius))) {
        const int maxShell = int(floor(radius)) + 1;
        const float distance = 0.86603f + radius;
        for (int shell = 1; shell <= maxShell && count < kGlitterMaxFlakes; ++shell) {
            for (int x = -shell; x <= shell; ++x) {
                for (int y = -shell; y <= shell; ++y) {
                    for (int z = -shell; z <= shell; ++z) {
                        if (max(abs(x), max(abs(y), abs(z))) != shell) continue;
                        const int3 cell = center + int3(x, y, z);
                        const float3 offset = hit.position - (float3(cell) + 0.5f);
                        if (dot(offset, offset) < distance * distance) {
                            gatherGlitterCell(table, hit, cell, seed, jitter, radii, styleCdf, flakes, count);
                        }
                    }
                }
            }
        }
    }
    // ID order gives persistent flake identities as the footprint changes.
    for (uint gap = count / 2; gap != 0; gap /= 2) {
        for (uint i = gap; i < count; ++i) {
            const GlitterFlake current = flakes[i];
            uint j = i;
            while (j >= gap && flakes[j - gap].id > current.id) {
                flakes[j] = flakes[j - gap];
                j -= gap;
            }
            flakes[j] = current;
        }
    }
    return count;
}
