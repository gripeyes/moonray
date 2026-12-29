// SPDX-License-Identifier: Apache-2.0

#pragma once

// Schuessler, Heitz, Hanika and Dachsbacher, "Microfacet-based Normal Mapping
// for Robust Monte Carlo Path Tracing" (SIGGRAPH Asia 2017). A bumped point is
// a tiny groove. One side faces the bump normal p, the other side t stands
// upright on the surface and mirrors. This is their default model with one and
// two bounces, equation 23. Light still in the groove after two bounces leaves
// around the bent normal MoonRay uses without this option.

#if defined(__METAL_VERSION__)
namespace moonray {
namespace shading {
#elif !defined(ISPC)
#include <scene_rdl2/common/math/Math.h>
#include <scene_rdl2/common/math/Vec3.h>
namespace moonray {
namespace shading {
#endif

struct NormalFacets
{
#if defined(__METAL_VERSION__)
    using Vec3f = metal::float3;
#elif !defined(ISPC)
    using Vec3f = scene_rdl2::math::Vec3f;
#endif
    Vec3f mBump;     // p
    Vec3f mUpright;  // t
    Vec3f mSurface;  // normal of the surface without the bump
    float mCos, mSin;
};

#if defined(__METAL_VERSION__)
#define FACET_ARG const thread NormalFacets&
#define FACET_DIR metal::float3
#define FACET_RESULT metal::float3
#elif defined(ISPC)
#define FACET_ARG const varying NormalFacets&
#define FACET_DIR const varying Vec3f&
#define FACET_RESULT varying Vec3f
#else
#define FACET_ARG const NormalFacets&
#define FACET_DIR const scene_rdl2::math::Vec3f&
#define FACET_RESULT scene_rdl2::math::Vec3f
#endif

// False when there is no usable bump, and today's lobe is kept.
static inline bool
initNormalFacets(FACET_DIR bump, FACET_DIR surface, FACET_DIR wo,
#if defined(__METAL_VERSION__)
                 thread NormalFacets& f)
#elif defined(ISPC)
                 varying NormalFacets& f)
#else
                 NormalFacets& f)
#endif
{
#if defined(__METAL_VERSION__)
    using metal::sqrt;
#elif !defined(ISPC)
    using std::sqrt;
#endif
    const float c = dot(bump, surface);
    const float s = sqrt(1.f - c * c);
    f.mBump = bump;
    f.mSurface = surface;
    f.mCos = c;
    f.mSin = s;
    // Written so that a NaN also fails
    const bool usable = c > 0.01f && s > 0.001f && dot(wo, surface) > 0.001f;
    f.mUpright = (surface * c - bump) * (usable ? 1.f / s : 0.f);
    return usable;
}

// Share of the bumped side in what is seen from w
static inline float
bumpVisible(FACET_ARG f, FACET_DIR w)
{
    const float p = dot(w, f.mBump);
    const float t = dot(w, f.mUpright) * f.mSin;
    return p <= 0.f ? 0.f : t <= 0.f ? 1.f : p / (p + t);
}

// Chance to leave the groove in direction w from the bumped side
static inline float
bumpEscape(FACET_ARG f, FACET_DIR w)
{
    const float z = dot(w, f.mSurface) * f.mCos;
    const float p = dot(w, f.mBump);
    const float t = dot(w, f.mUpright) * f.mSin;
    if (z <= 0.f || p <= 0.f) return 0.f;
    const float area = p + (t > 0.f ? t : 0.f);
    return z < area ? z / area : 1.f;
}

// The same from the upright side
static inline float
uprightEscape(FACET_ARG f, FACET_DIR w)
{
    const float z = dot(w, f.mSurface) * f.mCos;
    const float p = dot(w, f.mBump);
    const float t = dot(w, f.mUpright) * f.mSin;
    if (z <= 0.f || t <= 0.f) return 0.f;
    const float area = t + (p > 0.f ? p : 0.f);
    return z < area ? z / area : 1.f;
}

// w after a bounce off the upright side
static inline FACET_RESULT
mirrorUpright(FACET_ARG f, FACET_DIR w)
{
    return w - f.mUpright * (2.f * dot(w, f.mUpright));
}

#undef FACET_ARG
#undef FACET_DIR
#undef FACET_RESULT

#ifndef ISPC
} // namespace shading
} // namespace moonray
#endif
