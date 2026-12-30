// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// DWA glitter uses Worley v2 sphere/footprint overlap, before constructing
// the macroflake, stochastic microflake and dense microfacet BSDF lobes.
#include <metal_stdlib>

namespace moonray::native {

constexpr uint kGlitterTableSize = 16384;
constexpr uint kGlitterStyleTableSize = 10000;
constexpr uint kGlitterMaxFlakes = 1500;

struct GlitterWorleyTables
{
    const device int* permutation;
    const device packed_float3* centers;
    const device packed_float3* normals;
    const device float* pointProbabilityHigh;
    const device float* styleRandoms;
};

struct GlitterFootprint
{
    float3 position;
    float3 normal;
    float area;
    float radius;
    float searchRadius;
};

struct GlitterFlake
{
    float3 normal;
    float weight;
    uint id;
    uint style;
};

inline int glitterPerm(const thread GlitterWorleyTables& table, int index)
{
    return table.permutation[uint(index) & (kGlitterTableSize - 1)];
}

inline float glitterOverlap(const thread GlitterFootprint& hit, float3 offset, float radius)
{
    // Worley v2 uses the square of the overlap diameter relative to the
    // footprint area. Preserve the CPU heuristic, including its containment cap.
    const float height = dot(offset, hit.normal);
    const float diskRadiusSquared = radius * radius - height * height;
    if (diskRadiusSquared < 1.e-6f || hit.area <= 0.f) return 0.f;
    const float diskRadius = sqrt(diskRadiusSquared);
    const float distance = length(offset - height * hit.normal);
    const float overlap = clamp(diskRadius + hit.radius - distance,
                                0.f, 2.f * min(diskRadius, hit.radius));
    return min(1.f, M_PI_F * overlap * overlap / hit.area);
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
            const float weight = glitterOverlap(hit, hit.position - center, radii[style]);
            if (weight > 1.e-5f) flakes[count++] = {float3(table.normals[hash]), weight, hash, style};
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
    return count; // The BSDF builder still needs to order these by ID.
}

} // namespace moonray::native
