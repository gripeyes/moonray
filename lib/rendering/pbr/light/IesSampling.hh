// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "IesLookup.hh"
#ifdef ISPC
#define IES_DIST const uniform Distribution2D * uniform
#else
namespace moonray { namespace pbr {
using scene_rdl2::math::Vec2f;
using scene_rdl2::math::Vec3f;
#define IES_DIST const Distribution2D *
#endif

// Geometry retains at least half the probability, even for peaks narrower
// than the proposal grid. Distant fixtures mostly use geometry.
static inline float
iesProbability(float density, float area, float distanceSquared)
{
    if (density <= 0.f) return 0.f;
    float w = density * area;
    return w / (2.f*w + distanceSquared);
}

// Invert an equal-solid-angle CDF. Local Y is flipped by the fixture rotation.
static inline bool
iesSample(IES_DIST dist, float probability, Vec3f &r, Vec3f &direction)
{
    if (r.x >= probability) {
        r.x = (r.x - probability) / (1.f - probability);
        return false;
    }
    Vec2f uv;
#ifdef ISPC
    Distribution2D_sampleNearest(dist, r.x / probability, r.y, &uv, nullptr);
#else
    dist->sampleNearest(r.x / probability, r.y, &uv, nullptr);
#endif
    float z = 1.f - 2.f*uv.y;
    float phi = 6.28318530718f * uv.x;
    float radius = sqrt(1.f-z*z);
    direction.x = radius * cos(phi);
    direction.y = -radius * sin(phi);
    direction.z = z;
    return true;
}

static inline float
iesPdf(IES_DIST dist, float probability, const Vec3f &d, float geometry)
{
    if (probability <= 0.f) return geometry;
    float u = d.x == 0.f && d.y == 0.f ? 0.f : atan2(-d.y,d.x) / 6.28318530718f;
    if (u < 0.f) u += 1.f;
    float v = .5f * (1.f-d.z);
    if (v < 0.f) v = 0.f;
    if (v >= 1.f) v = .99999994f;
    if (u >= 1.f) u = 0.f;
#ifdef ISPC
    float q = Distribution2D_pdfNearest(dist,u,v);
#else
    float q = dist->pdfNearest(u,v);
#endif
    return (1.f-probability)*geometry + probability*q / 12.56637061436f;
}
#undef IES_DIST
#ifndef ISPC
}}
#endif
