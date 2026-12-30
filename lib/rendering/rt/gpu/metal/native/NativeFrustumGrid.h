// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Compensated float pairs retain the residue needed to identify which
// side of a half-voxel a sample occupies. The explicit FP contraction
// rules preserve the error terms when the library uses fast math.
inline float2 frustumAdd(float2 a, float2 b)
{
#pragma clang fp reassociate(off) contract(off)
    const float sum = a.x + b.x;
    const float shift = sum - a.x;
    const float error = ((a.x - (sum - shift)) + (b.x - shift)) + (a.y + b.y);
    const float high = sum + error;
    return float2(high, (sum - high) + error);
}

inline float2 frustumMultiply(float2 a, float2 b)
{
#pragma clang fp reassociate(off) contract(off)
    const float high = a.x * b.x;
    return float2(high, fma(a.x, b.x, -high) + (a.x * b.y + a.y * b.x));
}

inline float2 frustumDivide(float2 a, float2 b)
{
#pragma clang fp reassociate(off) contract(off)
    const float high = precise::divide(a.x, b.x);
    const float residual = fma(-high, b.x, a.x) + (a.y - high * b.y);
    return float2(high, precise::divide(residual, b.x));
}

inline float2 frustumCoefficient(const device float* grid, uint i)
{
    return float2(grid[i], grid[20 + i]);
}

inline float2 frustumRow(const device float* grid, float3 p, uint row)
{
    float2 result = frustumCoefficient(grid, row + 3);
    for (uint i = 0; i < 3; ++i) {
        result = frustumAdd(result, frustumMultiply(frustumCoefficient(grid, row + i), float2(p[i], 0.f)));
    }
    return result;
}

inline float sparseFrustumFallback(const device float* grid, float3 p, uint mode)
{
    float3 index = rowsTimes(grid, p, 1.f);
    index.xy *= -grid[12] / (grid[13] * index.z + 1.f);
    index.z *= grid[14];
    index += float3(grid[15], grid[16], grid[17]);
    return sparseIndexSample(grid, index, mode, 38u);
}

inline float sparseFrustumSample(const device float* grid, float3 p, uint mode)
{
    if (!all(isfinite(p))) return grid[18];
    if (any(abs(p) > 0x1p20f)) return sparseFrustumFallback(grid, p, mode);
    const float2 z = frustumRow(grid, p, 8);
    const float2 denom = frustumAdd(frustumMultiply(frustumCoefficient(grid, 13), z), float2(1.f, 0.f));
    if (!isfinite(denom.x) || abs(denom.x) < 1e-4f) return sparseFrustumFallback(grid, p, mode);
    const float2 scale = frustumDivide(float2(-grid[12], grid[32]), denom);
    float3 index, low;
    for (uint i = 0; i < 3; ++i) {
        const float2 mapped = i == 2 ? frustumMultiply(z, frustumCoefficient(grid, 14))
            : frustumMultiply(frustumRow(grid, p, i * 4), scale);
        const float2 coordinate = frustumAdd(mapped, frustumCoefficient(grid, 15 + i));
        index[i] = coordinate.x;
        // Match ties within the measured error envelope for qualified
        // transforms. The bound scales with both terms being added.
        const float error = 0x1p-44f * (abs(mapped.x) + abs(grid[15 + i]));
        low[i] = abs(coordinate.y) <= error ? 0.f : coordinate.y;
    }
    if (!all(isfinite(index)) || any(abs(index) > 0x1p20f)) return sparseFrustumFallback(grid, p, mode);
    float3 base = floor(index);
    if (mode == 0) {
        const bool3 splitTie = ((index - base) == .5f) & (low != 0.f);
        const float3 rounded = select(round(index), base + select(float3(0.f), float3(1.f), low > 0.f), splitTie);
        return sparseVoxel(grid, int3(rounded), 38u);
    }
    base -= select(float3(0.f), float3(1.f), (base == index) & (low < 0.f));
    return sparseFilteredSample(grid, int3(base), (index - base) + low, mode, 38u);
}
