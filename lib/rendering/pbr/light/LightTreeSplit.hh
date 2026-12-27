// SPDX-License-Identifier: Apache-2.0

#pragma once

#ifdef ISPC
#define LIGHT_TREE_LANE varying
#define LIGHT_TREE_UNIFORM uniform
#define LIGHT_TREE_SQRT sqrt
#else
#include <cmath>
#define LIGHT_TREE_LANE
#define LIGHT_TREE_UNIFORM
#define LIGHT_TREE_SQRT std::sqrt

namespace moonray {
namespace pbr {
#endif

inline LIGHT_TREE_LANE float
lightTreeAsin(LIGHT_TREE_LANE float ratio)
{
#ifdef ISPC
    // ISPC's default asin subtracts nearly equal values at small angles.
    // Use the degree-seven Taylor series there to preserve relative accuracy.
    if (ratio < 0.125f) {
        const varying float x2 = ratio * ratio;
        return ratio * (1.f + x2 * (1.f / 6.f + x2 * (3.f / 40.f + x2 * (5.f / 112.f))));
    }
    return asin(ratio);
#else
    return std::asin(ratio);
#endif
}

inline LIGHT_TREE_LANE float
lightTreeSplitScore(LIGHT_TREE_LANE float distance, LIGHT_TREE_UNIFORM float radius)
{
    if (distance <= radius) {
        return 0.f;
    }
    const LIGHT_TREE_LANE float angle = lightTreeAsin(radius / distance);
    const LIGHT_TREE_LANE float spread = angle * (2.f / 3.14159265358979323846f);
    const LIGHT_TREE_LANE float value = LIGHT_TREE_SQRT(spread < 1.f ? spread : 1.f);
    return 1.f - value;
}

#ifndef ISPC
} // namespace pbr
} // namespace moonray
#endif

#undef LIGHT_TREE_LANE
#undef LIGHT_TREE_UNIFORM
#undef LIGHT_TREE_SQRT
