// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Ray-facing intersections using Embree's line and ribbon conventions.
// The backface-culled ribbon quad test follows the existing OptiX curve path.
inline bool intersectFlatLinear(float4 p0, float4 p1, float3 origin, float3 dir,
                                float tNear, thread float& tFar, thread float2& uv)
{
    const float dir2 = dot(dir, dir);
    const float3 a = p0.xyz - origin;
    const float3 d = p1.xyz - p0.xyz;
    const float3 aProjected = a - dir * (dot(a, dir) / dir2);
    const float3 dProjected = d - dir * (dot(d, dir) / dir2);
    const float u = clamp(-dot(aProjected, dProjected) / dot(dProjected, dProjected), 0.f, 1.f);
    const float3 projected = aProjected + u * dProjected;
    const float t = dot(a + u * d, dir) / dir2;
    const float r = mix(p0.w, p1.w, u);
    if (!(dot(projected, projected) <= r*r && t >= tNear && t <= tFar && t > 2.f*r*rsqrt(dir2))) {
        return false;
    }
    tFar = t;
    uv = float2(u, 0.f);
    return true;
}

inline bool intersectCurveRibbon(thread const float3* quad, float3 dir, float tNear, float tFar,
                                 thread float& t, thread float2& uv)
{
    const bool first = dot(cross(quad[3], quad[1]), dir) <= 0.f;
    const float3 a = first ? quad[0] : quad[2];
    const float3 b = first ? quad[1] : quad[3];
    const float3 c = first ? quad[3] : quad[1];
    const float3 e0 = c - a;
    const float3 e1 = a - b;
    const float u = dot(cross(a, e0), dir);
    const float v = dot(cross(b, e1), dir);
    const float3 normal = cross(e1, e0);
    const float det = dot(normal, dir);
    if (u > 0.f || v > 0.f || det == 0.f) return false;
    t = dot(a, normal) / det;
    uv = float2(u, v) / det;
    if (!first) uv = 1.f - uv;
    return t >= tNear && t <= tFar;
}

inline float maxAbsCurveComponent(float3 v)
{
    return max(abs(v.x), max(abs(v.y), abs(v.z)));
}

inline float3 ribbonSide(float3 direction, float3 tangent, float radius)
{
    const float3 side = cross(tangent, direction);
    const float side2 = dot(side, side);
    return side2 > 0.f ? side * (radius * rsqrt(side2)) : float3(0.f);
}

inline bool intersectFlatCubic(thread float4* points, uint basis, uint rate,
                               float3 origin, float3 direction, float nearT,
                               thread float& farT, thread float2& uv)
{
    const float invDir = rsqrt(dot(direction, direction));
    const float3 unitDir = direction * invDir;
    float epsilon = 0.f;
    for (uint j = 0; j < 4; ++j) {
        points[j].xyz -= origin;
        epsilon = max(epsilon, length(points[j].xyz));
    }
    epsilon *= 4.f * FLT_EPSILON;
    const float step = 1.f / float(rate);
    float4 b = evaluateCurve(points, curveWeights(basis, 0.f));
    float3 tangent = evaluateCurve(points, curveDerivativeWeights(basis, 0.f)).xyz;
    if (maxAbsCurveComponent(tangent) < epsilon) {
        tangent = evaluateCurve(points, curveWeights(basis, step)).xyz - b.xyz;
    }
    float3 right = ribbonSide(unitDir, tangent, b.w);
    bool hit = false;
    for (uint i = 0; i < rate; ++i) {
        const float u0 = float(i) * step;
        const float u1 = float(i + 1) * step;
        const float4 a = b;
        const float3 left = right;
        b = evaluateCurve(points, curveWeights(basis, u1));
        tangent = evaluateCurve(points, curveDerivativeWeights(basis, u1)).xyz;
        if (maxAbsCurveComponent(tangent) < epsilon) tangent = b.xyz - a.xyz;
        right = ribbonSide(unitDir, tangent, b.w);
        const float3 quad[4] = {a.xyz + left, b.xyz + right, b.xyz - right, a.xyz - left};
        float t;
        float2 local;
        if (intersectCurveRibbon(quad, direction, nearT, farT, t, local) &&
            t > 2.f * mix(a.w, b.w, local.x) * invDir) {
            hit = true;
            farT = t;
            uv = float2(u0 + local.x * step, 2.f * local.y - 1.f);
        }
    }
    return hit;
}
