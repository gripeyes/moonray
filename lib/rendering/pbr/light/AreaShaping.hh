// SPDX-License-Identifier: Apache-2.0
#pragma once

#if defined(__METAL_VERSION__)
#define MOONRAY_SHAPING_OUT thread
#else
#define MOONRAY_SHAPING_OUT
#endif

#ifndef ISPC
#ifndef __METAL_VERSION__
#include <cmath>
#endif
namespace moonray {
namespace pbr {
#endif

// A clipped circle falls back to the existing conservative overlap box.
// Use the same decision for direct draws and reverse light hits.
static inline bool
areaDiskFits(float x, float y, float radius, float halfWidth, float halfHeight)
{
#if !defined(ISPC) && !defined(__METAL_VERSION__)
    using std::abs;
#endif
    return radius > 0.f && abs(x)+radius <= halfWidth && abs(y)+radius <= halfHeight;
}

// Local unit direction. Sidedness has already been tested by the light.
// The sampling proposal may include points where this weight is zero.
static inline float
areaEmissionWeight(float x, float y, float z, float focus, float angle, float softness,
                   MOONRAY_SHAPING_OUT float& tintWeight, bool fullSphere = false)
{
#if !defined(ISPC) && !defined(__METAL_VERSION__)
    using std::abs;
    using std::atan2;
    using std::pow;
    using std::sqrt;
#endif
    const float cosine = abs(z) > 1.0f ? 1.0f : abs(z);
    const float weight = focus > 0.0f ? pow(cosine, focus) : 1.0f;
    // UsdLux interpolates from focus tint to white. Both terms share the cone.
    tintWeight = 1.0f - weight;
    if (angle <= 0.0f) { tintWeight = 0.0f; return 0.0f; }
    if (!fullSphere && angle >= 1.57079632679f && softness == 0.0f) return weight;
    const float theta = atan2(sqrt(x*x + y*y), fullSphere ? z : cosine);
    if (theta > angle) { tintWeight = 0.0f; return 0.0f; }
    const float width = angle * softness;
    if (width <= 0.0f || theta <= angle - width) return weight;
    const float t = (angle - theta) / width;
    tintWeight = tintWeight * t * t * (3.0f - 2.0f * t);
    return weight * t * t * (3.0f - 2.0f * t);
}

#ifndef ISPC
} // namespace pbr
} // namespace moonray
#endif

#undef MOONRAY_SHAPING_OUT
