// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifndef ISPC
#include <cmath>
namespace moonray {
namespace pbr {
#endif

// Local unit direction. Sidedness has already been tested by the light.
// Full-area proposals retain their original density, even in the dark rim.
static inline float
areaEmissionWeight(float x, float y, float z, float focus, float angle, float softness)
{
#ifndef ISPC
    using std::abs;
    using std::atan2;
    using std::pow;
    using std::sqrt;
#endif
    const float cosine = abs(z) > 1.0f ? 1.0f : abs(z);
    const float weight = focus > 0.0f ? pow(cosine, focus) : 1.0f;
    if (angle <= 0.0f) return 0.0f;
    if (angle >= 1.57079632679f && softness == 0.0f) return weight;
    const float theta = atan2(sqrt(x*x + y*y), cosine);
    if (theta > angle) return 0.0f;
    const float width = angle * softness;
    if (width <= 0.0f || theta <= angle - width) return weight;
    const float t = (angle - theta) / width;
    return weight * t * t * (3.0f - 2.0f * t);
}

#ifndef ISPC
} // namespace pbr
} // namespace moonray
#endif
