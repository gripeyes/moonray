// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <moonray/rendering/rt/gpu/metal/native/NativeTypes.h>
#include <scene_rdl2/common/math/Vec3.h>
#include <cmath>

namespace moonray::rndr {

inline bool rigidLightAxes(scene_rdl2::math::Vec3f u, scene_rdl2::math::Vec3f v, scene_rdl2::math::Vec3f w)
{
    return std::abs(dot(u, u) - 1.f) < 1e-5f && std::abs(dot(v, v) - 1.f) < 1e-5f &&
           std::abs(dot(w, w) - 1.f) < 1e-5f && std::abs(dot(u, v)) < 1e-5f &&
           std::abs(dot(u, w)) < 1e-5f && std::abs(dot(v, w)) < 1e-5f && dot(cross(u, v), w) > 0.f;
}

inline float uniformLightMotionScale(const native::Light& light, float sx, float sy, float sz,
                                     scene_rdl2::math::Vec3f x, scene_rdl2::math::Vec3f y, scene_rdl2::math::Vec3f z,
                                     scene_rdl2::math::Vec3f a, scene_rdl2::math::Vec3f b, scene_rdl2::math::Vec3f c,
                                     bool ies)
{
    // Match LocalParamLight's uniform scale interpolation. Portal and IES
    // emitters use additional distance-dependent proposals.
    if (!(light.type == native::LIGHT_RECT || light.type == native::LIGHT_DISK) ||
        (light.flags & native::LIGHT_PORTAL) || ies) return 0.f;
    if (std::abs(sy / sx - 1.f) >= 1e-5f || std::abs(sz / sx - 1.f) >= 1e-5f ||
        !rigidLightAxes(x, y, z)) return 0.f;
    const float scale = length(a);
    if (!std::isfinite(scale) || scale <= scene_rdl2::math::sEpsilon ||
        !rigidLightAxes(a / scale, b / scale, c / scale)) return 0.f;
    return scale;
}

} // namespace moonray::rndr
