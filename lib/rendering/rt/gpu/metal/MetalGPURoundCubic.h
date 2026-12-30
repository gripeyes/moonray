// Copyright 2026 DreamWorks Animation LLC
// Copyright 2009–2024 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Scalar Embree swept-cubic intersector, following EmbreeCurveIntersectorSweep.h.
// Convert each active interval to a Bezier hull for cylinder and cap bounds.
namespace roundcubic {

struct CylinderHit
{
    float2 interval;
    float2 u;
    float2 incidence;
};

inline CylinderHit cylinder(float3 a, float3 axis, float chord2, float radius, float3 dir)
{
    const float3 unit = axis * rsqrt(chord2);
    const float3 org = -a;
    const float dir2 = dot(dir, dir);
    const float dirZ = dot(dir, unit);
    const float orgZ = dot(org, unit);
    const float A = dir2 - dirZ*dirZ;
    const float B = 2.f * (dot(dir, org) - dirZ*orgZ);
    const float C = dot(org, org) - orgZ*orgZ - radius*radius;
    const float inf = INFINITY;
    const float D = B*B - 4.f*A*C;
    if (D < 0.f) return {float2(inf, -inf), 0.f, 0.f};
    if (abs(A) < 16.f*FLT_EPSILON*max(dir2, dirZ*dirZ)) {
        return {C <= 0.f ? float2(-inf, inf) : float2(inf, -inf), 0.f, 0.f};
    }
    const float root = sqrt(D);
    const float2 t = (float2(-B) + float2(-root, root)) / (2.f*A);
    const float2 u = (t*dirZ + orgZ) * rsqrt(chord2);
    const float3 nearNormal = t.x*dir - (a + u.x*axis);
    const float3 farNormal = t.y*dir - (a + u.y*axis);
    return {t, u, float2(dot(dir, nearNormal), dot(dir, farNormal))};
}

inline void clipCap(float3 p, float3 inward, float3 dir, thread float2& interval)
{
    const float projected = dot(dir, inward);
    if (abs(projected) < 1.e-18f) return;
    const float t = dot(p, inward) / projected;
    if (projected > 0.f) interval.x = max(interval.x, t);
    else interval.y = min(interval.y, t);
}

inline float4 secondDerivativeWeights(uint basis, float u)
{
    const float v = 1.f - u;
    if (basis == CURVE_BEZIER) return 6.f * float4(v, u - 2.f*v, v - 2.f*u, u);
    return float4(v, 3.f*u - 2.f, 3.f*v - 2.f, u);
}

inline bool refine(thread const float4* points, uint basis, float3 dir, float offset,
                   float pError, float radiusError, float u, float t,
                   thread roundline::EmbreeRayHit& hit)
{
    for (uint iteration = 0; iteration < 5; ++iteration) {
        const float4 p = evaluateCurve(points, curveWeights(basis, u));
        const float4 dp = evaluateCurve(points, curveDerivativeWeights(basis, u));
        const float3 ddp = evaluateCurve(points, secondDerivativeWeights(basis, u)).xyz;
        const float reciprocalSpeed = rsqrt(dot(dp.xyz, dp.xyz));
        const float3 tangent = dp.xyz * reciprocalSpeed;
        const float3 dTdu = (ddp - tangent * dot(tangent, ddp)) * reciprocalSpeed;
        const float3 r = dir*t - p.xyz;
        const float rLength = length(r);
        const float f = dot(r, tangent);
        const float radial = sqrt(max(dot(r, r) - f*f, 0.f));
        const float g = radial - p.w;
        const float dfdu = -dot(dp.xyz, tangent) + dot(r, dTdu);
        const float dfdt = dot(dir, tangent);
        const float dgdu = (-dot(r, dp.xyz) - f*dfdu) / radial - dp.w;
        const float dgdt = (dot(r, dir) - f*dfdt) / radial;
        const float det = dfdu*dgdt - dfdt*dgdu;
        const float rError = max(16.f*FLT_EPSILON*length(dir)*t, pError);
        const float fError = rLength*pError + rError + pError*reciprocalSpeed*(1.f + rLength);
        const float gError = rError + fError + radiusError;
        u -= (dgdt*f - dfdt*g) / det;
        t -= (dfdu*g - dgdu*f) / det;
        if (abs(f) < fError && abs(g) < gError) {
            const float distance = t + offset;
            if (!(distance >= hit.tnear && distance <= hit.tfar && u >= 0.f && u <= 1.f)) return false;
            const float3 radialDir = r / rLength;
            hit.Ng = cross(cross(dp.xyz, radialDir), dp.xyz + dp.w*radialDir);
            hit.tfar = distance;
            hit.u = u;
            hit.v = 0.f;
            return true;
        }
    }
    return false;
}

inline bool intersect(thread float4* points, uint basis, thread roundline::EmbreeRayHit& hit)
{
    const float3 dir = hit.dir;
    const float3 center = 0.25f * (points[0] + points[1] + points[2] + points[3]).xyz;
    const float offset = dot(center - hit.org, dir) / dot(dir, dir);
    const float3 reference = hit.org + offset*dir;
    float pError = 0.f;
    float radiusError = 0.f;
    for (uint i = 0; i < 4; ++i) {
        points[i].xyz -= reference;
        pError = max(pError, maxAbsCurveComponent(points[i].xyz));
        radiusError = max(radiusError, points[i].w);
    }
    pError *= 16.f*FLT_EPSILON;
    radiusError *= 16.f*FLT_EPSILON;

    // Dyadic traversal at depth seven. Each interval accounts for its entire
    // subtree when it is accepted or discarded.
    uint begin = 0;
    uint size = 128;
    bool found = false;
    while (begin < 128) {
        const float u0 = float(begin) / 128.f;
        const float u1 = float(begin + size) / 128.f;
        const float4 p0 = evaluateCurve(points, curveWeights(basis, u0));
        const float4 p3 = evaluateCurve(points, curveWeights(basis, u1));
        const float4 d0 = evaluateCurve(points, curveDerivativeWeights(basis, u0)) * (u1 - u0);
        const float4 d1 = evaluateCurve(points, curveDerivativeWeights(basis, u1)) * (u1 - u0);
        const float4 p1 = p0 + d0 / 3.f;
        const float4 p2 = p3 - d1 / 3.f;
        const float3 chord = p3.xyz - p0.xyz;
        const float chord2 = dot(chord, chord);
        const float deviation = max(maxAbsCurveComponent(d0.xyz - chord),
                                max(maxAbsCurveComponent(3.f*(p2.xyz - p1.xyz) - chord),
                                    maxAbsCurveComponent(d1.xyz - chord)));
        if (size > 1 && deviation >= 0.2f*sqrt(chord2)) {
            size /= 2;
            continue;
        }
        if (chord2 > 0.f) {
            const float3 c0 = cross(d0.xyz, chord);
            const float3 c1 = cross(d1.xyz, chord);
            const float extent = sqrt(max(dot(c0, c0), dot(c1, c1)) / chord2);
            const float rOuter = (1.f + 2.f*FLT_EPSILON) *
                (max(max(p0.w, p1.w), max(p2.w, p3.w)) + extent);
            const CylinderHit outer = cylinder(p0.xyz, chord, chord2, rOuter, dir);
            float2 interval = float2(max(hit.tnear - offset, outer.interval.x),
                                     min(hit.tfar - offset, outer.interval.y));
            clipCap(p0.xyz, d0.xyz, dir, interval);
            clipCap(p3.xyz, -d1.xyz, dir, interval);
            if (interval.x <= interval.y) {
                const float rInner = max(0.f, (1.f - 2.f*FLT_EPSILON) *
                    (min(min(p0.w, p1.w), min(p2.w, p3.w)) - extent));
                const CylinderHit inner = cylinder(p0.xyz, chord, chord2, rInner, dir);
                const float nearEnd = min(interval.y, inner.interval.x);
                const float farStart = max(interval.x, inner.interval.y);
                const bool validNear = interval.x <= nearEnd;
                const bool validFar = farStart <= interval.y;
                const bool unstableNear = validNear && abs(inner.incidence.x) < 0.3f;
                const bool unstableFar = validFar && abs(inner.incidence.y) < 0.3f;
                if (size > 1 && (unstableNear || unstableFar)) {
                    size /= 2;
                    continue;
                }
                if (validNear) {
                    const float u = mix(u0, u1, clamp(outer.u.x, 0.f, 1.f));
                    found |= refine(points, basis, dir, offset, pError, radiusError, u, interval.x, hit);
                }
                if (validFar && farStart + offset <= hit.tfar) {
                    const float u = mix(u0, u1, clamp(outer.u.y, 0.f, 1.f));
                    found |= refine(points, basis, dir, offset, pError, radiusError, u, interval.y, hit);
                }
            }
        }
        begin += size;
        if (begin != 0) size = begin & (~begin + 1);
    }
    return found;
}

} // namespace roundcubic
