// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Included after NativeSurface.h. Origins are relative to the main ray
// origin to retain precision when the scene is far from the render origin.
struct DifferentialHit
{
    float3 px, py;
    float3 dx, dy;
    float2 stx, sty;
    bool valid;
};

inline float2 solveSignedST(thread const Hit& hit, float3 dp)
{
    const float3 s = hit.dpds, t = hit.dpdt;
    constexpr float epsilon = 1.e-5f;
    if (abs(dot(s, t)) < epsilon) {
        const float2 squared(dot(s, s), dot(t, t));
        if (min(squared.x, squared.y) <= epsilon) return 0.f;
        return float2(dot(dp, s), dot(dp, t)) / squared;
    }
    const float3 ng = abs(hit.ng);
    const uint axis = ng.x > ng.y && ng.x > ng.z ? 0u : ng.y > ng.z ? 1u : 2u;
    const float det = cross(s, t)[axis];
    if (abs(det) < epsilon) return 0.f;
    return float2(cross(dp, t)[axis], cross(s, dp)[axis]) / det;
}

inline DifferentialHit transferDifferentials(thread const Hit& hit, thread const SignedRayDifferentials& ray,
                                              float textureScale)
{
    DifferentialHit result{};
    result.dx = ray.dx;
    result.dy = ray.dy;
    const float2 denom = float2(dot(hit.ng, result.dx), dot(hit.ng, result.dy));
    result.valid = ray.valid && all(denom != 0.f);
    if (!result.valid) {
        result.stx = float2(1024.f * textureScale, 0.f);
        result.sty = float2(0.f, 1024.f * textureScale);
        return result;
    }
    const float3 travel = -hit.wo * hit.distance;
    const float3 px = float3(ray.px) - travel;
    const float3 py = float3(ray.py) - travel;
    result.px = px - result.dx * (dot(px, hit.ng) / denom.x);
    result.py = py - result.dy * (dot(py, hit.ng) / denom.y);
    result.stx = solveSignedST(hit, result.px) * textureScale;
    result.sty = solveSignedST(hit, result.py) * textureScale;
    return result;
}

inline float3 reflectionDifferential(float3 wo, float3 h, float3 dn, float3 dd)
{
    return dd - 2.f * (-dot(wo, h) * dn + (dot(dd, h) - dot(wo, dn)) * h);
}

inline float3 refractionDifferential(float3 wo, float3 wi, float3 h, float eta, float3 dn, float3 dd)
{
    const float hwo = dot(h, wo);
    const float3 hf = hwo > 0.f ? h : -h;
    const float hwi = min(dot(hf, wi), -1.e-6f);
    const float mu = -eta * abs(hwo) - hwi;
    const float dmu = (eta + eta * eta * abs(hwo) / hwi) * (dot(dd, hf) - dot(wo, dn));
    return eta * dd - (mu * dn + dmu * hf);
}

inline void cosineDifferentials(float3 n, float3 wi, thread float3& dx, thread float3& dy)
{
    const Basis basis = basisAround(n);
    const float3 local = basis.toLocal(wi);
    // Recover the CPU's polar sample coordinates from the sampled direction.
    // The native proposal uses a concentric disk for the same distribution.
    constexpr float minR = .007596123f;
    const float r = clamp(local.z * local.z, minR, 1.f - minR);
    const float c = sqrt(r), s = sqrt(1.f - r);
    const float2 azimuth = length_squared(local.xy) > 0.f ? normalize(local.xy) : float2(1.f, 0.f);
    const float3 a = float3(-azimuth.x / s, -azimuth.y / s, 1.f / c) / 16.f;
    const float3 b = float3(-azimuth.y, azimuth.x, 0.f) * (2.f * kPi * s / 8.f);
    const float side = sqrt(length(a) * length(b));
    dx = basis.toGlobal(normalize(a) * side);
    dy = basis.toGlobal(normalize(b) * side);
}

inline void scatterDifferentials(const device Frame& frame, thread const Hit& hit, thread const Lobe& lobe,
                                 float3 wi, thread const DifferentialHit& at, device SignedRayDifferentials& out)
{
    out.valid = 0;
    if (!at.valid) return;

    float scale = 1.f;
    float3 dx = at.dx + hit.wo, dy = at.dy + hit.wo;
    if (lobe.kind == LOBE_LAMBERT || lobe.kind == LOBE_OREN || lobe.kind == LOBE_TOON_DIFFUSE) {
        cosineDifferentials(lobe.normal, wi, dx, dy);
        scale = frame.primaryDifferential;
    } else {
        const float sign = hit.entering ? 1.f : -1.f;
        const float3 n = hit.n * sign;
        const float3 dnX = normalize(n + hit.dnds * at.stx.x + hit.dndt * at.stx.y) * sign - hit.n;
        const float3 dnY = normalize(n + hit.dnds * at.sty.x + hit.dndt * at.sty.y) * sign - hit.n;
        if (lobe.kind == LOBE_CONDUCTOR || lobe.kind == LOBE_DIELECTRIC ||
            lobe.kind == LOBE_POLISHED_MIRROR || lobe.kind == LOBE_GLITTER_MACRO || lobe.kind == LOBE_GLITTER_MICRO) {
            float3 h = hit.wo + wi;
            h = lobe.kind != LOBE_POLISHED_MIRROR && length_squared(h) > 1.e-6f ? normalize(h) : lobe.normal;
            const float factor = lobe.kind == LOBE_GLITTER_MICRO ? 1.f : 1.f + 7.f * lobe.roughness;
            dx = reflectionDifferential(hit.wo, h, dnX, dx) * factor;
            dy = reflectionDifferential(hit.wo, h, dnY, dy) * factor;
        } else if (lobe.kind == LOBE_CLEAR || lobe.kind == LOBE_GLASS) {
            if (coatedGlass(lobe)) return;
            float3 h = -(lobe.ratio * hit.wo + wi);
            h = lobe.kind == LOBE_GLASS && length_squared(h) > 1.e-6f ? normalize(h) : lobe.normal;
            const float factor = 1.f + 7.f * lobe.roughness;
            dx = refractionDifferential(hit.wo, wi, h, lobe.ratio, dnX, dx) * factor;
            dy = refractionDifferential(hit.wo, wi, h, lobe.ratio, dnY, dy) * factor;
        } else {
            // Other CPU lobe policies must be added before enabling their trials.
            return;
        }
    }
    out.px = at.px * scale;
    out.py = at.py * scale;
    out.dx = normalize(wi + dx * scale);
    out.dy = normalize(wi + dy * scale);
    out.valid = 1;
}
