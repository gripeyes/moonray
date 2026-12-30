// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

struct BakePoint
{
    float3 position;
    float3 normal;
    bool valid;
};

inline BakePoint bakePoint(const device float* table, uint index, bool normals)
{
    const device float* p = table + index * (normals ? 7 : 4);
    return {float3(p[0], p[1], p[2]), normals ? float3(p[4], p[5], p[6]) : float3(0.f), p[3] != 0.f};
}

inline BakePoint bakeLerp(BakePoint lower, BakePoint upper, float t)
{
    if (lower.valid && upper.valid) {
        return {mix(lower.position, upper.position, t), mix(lower.normal, upper.normal, t), true};
    }
    return t < .5f ? lower : upper;
}

inline BakePoint bakeLookup(const device Frame& frame, float2 uv)
{
    const uint2 dimensions(frame.apertureWidth, frame.apertureHeight);
    const float2 texel = saturate(uv) * float2(dimensions - 1);
    const uint2 lo(uint(texel.x), uint(texel.y));
    const uint2 hi = min(lo + 1, dimensions - 1);
    const float2 t = texel - float2(lo);
    const bool normals = frame.cameraProjectionFlags & CAMERA_BAKE_HAS_NORMALS;
    const device float* table = frame.curves + frame.apertureOffset;
    const device float* points = table + 12;
    const BakePoint left = bakeLerp(bakePoint(points, lo.y * dimensions.x + lo.x, normals),
                                   bakePoint(points, hi.y * dimensions.x + lo.x, normals), t.y);
    const BakePoint right = bakeLerp(bakePoint(points, lo.y * dimensions.x + hi.x, normals),
                                    bakePoint(points, hi.y * dimensions.x + hi.x, normals), t.y);
    BakePoint point = bakeLerp(left, right, t.x);
    if (!point.valid) return point;
    const float4 x(table[0], table[1], table[2], table[3]);
    const float4 y(table[4], table[5], table[6], table[7]);
    const float4 z(table[8], table[9], table[10], table[11]);
    const float4 p(point.position, 1.f);
    point.position = float3(dot(x, p), dot(y, p), dot(z, p));
    if (normals) {
        const float3 n = normalize(point.normal);
        point.normal = float3(dot(x.xyz, n), dot(y.xyz, n), dot(z.xyz, n));
    }
    return point;
}

struct BakeRay
{
    float3 origin;
    float3 direction;
};

inline BakeRay bakeRay(BakePoint point, uint mode, float3 eye, float bias)
{
    switch (mode) {
    case 0: {
        const float3 direction = normalize(point.position - eye);
        return {point.position - bias * direction, direction};
    }
    case 1: {
        const float3 direction = normalize(point.normal);
        return {point.position + bias * direction, direction};
    }
    case 2: {
        const float3 direction = reflect(normalize(point.position - eye), point.normal);
        return {point.position + bias * direction, direction};
    }
    default: {
        const float3 direction = -normalize(point.normal);
        return {point.position - bias * direction, direction};
    }
    }
}

struct BakeSample
{
    BakeRay ray, dx, dy;
    float nearPlane;
    bool valid;
};

inline BakeSample bakeSample(const device Frame& frame, float2 raster, float t)
{
    const float2 size(frame.cameraParameters[0], frame.cameraParameters[1]);
    const float2 uv = (raster + float3(frame.closeThrough).xy) / size;
    const BakePoint p = bakeLookup(frame, uv);
    if (!p.valid) return {};
    BakePoint px = bakeLookup(frame, float2(min(uv.x + 1.f / size.x, 1.f), uv.y));
    BakePoint py = bakeLookup(frame, float2(uv.x, min(uv.y + 1.f / size.y, 1.f)));
    if (!px.valid) px = p;
    if (!py.valid) py = p;

    float bias = frame.cameraParameters[2];
    if (frame.cameraProjectionFlags & CAMERA_BAKE_RELATIVE_BIAS) {
        const float3 magnitude = abs(p.position);
        bias *= max(1.f, max(magnitude.x, max(magnitude.y, magnitude.z)));
    }
    const uint mode = frame.cameraProjectionFlags & CAMERA_BAKE_MODE_MASK;
    const float3 eye = float3(frame.cameraCenter) + cameraRender(frame, t * float3(frame.cameraShift));
    const float nearPlane = (mode == 0 || mode == 3) && bias > 0.f ? .5f * bias : frame.nearPlane;
    return {bakeRay(p, mode, eye, bias), bakeRay(px, mode, eye, bias), bakeRay(py, mode, eye, bias), nearPlane, true};
}

inline void initializeBakeCamera(const device Frame& frame, float2 raster, float t, device Path& path,
                                 thread float3& origin, thread float3& direction)
{
    const BakeSample sample = bakeSample(frame, raster, t);
    if (!sample.valid) {
        path.flags |= PATH_INVALID_CAMERA;
        return;
    }
    origin = sample.ray.origin;
    direction = sample.ray.direction;
    path.tMin = sample.nearPlane;
    path.width = frame.closePixelAngle * max(length(sample.dx.origin - origin), length(sample.dy.origin - origin));
    path.spread = frame.closePixelAngle * max(length(sample.dx.direction - direction),
                                              length(sample.dy.direction - direction));
}

inline void bakePrimaryAux(const device Frame& frame, float2 raster, float time, bool vertical, float3 d,
                           thread float3& delta, thread float3& aux)
{
    const BakeSample sample = bakeSample(frame, raster, time);
    if (!sample.valid) return;
    const BakeRay ray = vertical ? sample.dy : sample.dx;
    delta = (ray.origin - sample.ray.origin) * frame.primaryDifferential;
    aux = normalize(mix(d, ray.direction, frame.primaryDifferential));
}
