// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <moonray/rendering/geom/prim/MotionTransform.h>
#include <moonray/rendering/shading/AttributeKey.h>

#include <cmath>
#include <cstdlib>

namespace moonray::native {

#if defined(MOONRAY_NATIVE_PHASE2_TRIALS)
inline bool nativeGeometryTrial(const char* name)
{
    const char* value = std::getenv(name);
    return value && value[0] == '1' && value[1] == '\0';
}

inline bool positiveDiagonalTransform(const scene_rdl2::math::Xform3f& transform)
{
    for (int r = 0; r < 3; ++r) {
        if (!std::isfinite(transform.p[r])) return false;
        for (int c = 0; c < 3; ++c) {
            const float m = transform.l[r][c];
            if (r == c ? !(std::isfinite(m) && m > 0.f) : m != 0.f) return false;
        }
    }
    return true;
}
#endif

inline bool qualifyInstanceObjectKey(shading::AttributeKey key)
{
#if defined(MOONRAY_NATIVE_PHASE2_TRIALS)
    return key.getIndex() == shading::StandardAttributes::sInstanceObjectTransform.getIndex() &&
           nativeGeometryTrial("MOONRAY_NATIVE_TRIAL_INSTANCE_OBJECT");
#else
    (void)key;
    return false;
#endif
}

inline bool qualifyInstanceScale(const geom::internal::MotionTransform& motion,
                                 const scene_rdl2::math::Xform3f& start,
                                 const scene_rdl2::math::Xform3f& end)
{
#if defined(MOONRAY_NATIVE_PHASE2_TRIALS)
    // With no rotation, slerp reduces to affine interpolation of translation
    // and scale. Positive diagonal endpoints keep the whole shutter invertible.
    return nativeGeometryTrial("MOONRAY_NATIVE_TRIAL_INSTANCE_SCALE") &&
           motion.hasIdentityMotionRotation() &&
           positiveDiagonalTransform(start) && positiveDiagonalTransform(end);
#else
    (void)motion;
    (void)start;
    (void)end;
    return false;
#endif
}

} // namespace moonray::native
