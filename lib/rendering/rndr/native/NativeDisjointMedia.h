// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <moonray/rendering/rt/gpu/metal/native/NativeTypes.h>
#include <moonray/rendering/rt/gpu/metal/native/NativeVolumeGridLayout.h>
#include <scene_rdl2/common/math/Mat4.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace moonray::rndr {

// The renderer can integrate a heterogeneous medium independently only
// when no other medium can be active along any part of its interval.
inline bool disjointMediumBounds(const native::Medium& left, const native::Medium& right,
                                 const std::vector<float>& atlas)
{
    using namespace scene_rdl2::math;
    const auto getBounds = [&atlas](const native::Medium& medium, Vec3d& lower, Vec3d& upper) {
        if (medium.planeCount) return false;
        const auto* m = medium.toLocal;
        const Mat4d toLocal(m[0], m[4], m[8], 0,
                            m[1], m[5], m[9], 0,
                            m[2], m[6], m[10], 0,
                            m[3], m[7], m[11], 1);
        const Mat4d toRender = toLocal.inverse();
        const Vec3d center = transformPoint(toRender, Vec3d(0.0));
        const auto extent = medium.halfSize;
        Vec3d motion(0.0);
        if (medium.grid >= 0) {
            const auto* grid = atlas.data() + medium.grid;
            motion = Vec3d(grid[native::kVolumeMotionX], grid[native::kVolumeMotionY], grid[native::kVolumeMotionZ]);
        }
        for (int axis = 0; axis < 3; ++axis) {
            const double radius = std::abs(toRender.vx[axis]) * extent.x +
                                  std::abs(toRender.vy[axis]) * extent.y +
                                  std::abs(toRender.vz[axis]) * extent.z;
            // Keep a float-rounding margin around the two shader slabs.
            const double margin = 1e-5 * (1.0 + std::abs(center[axis]) + radius + std::abs(motion[axis]));
            lower[axis] = center[axis] - radius - margin + std::min(0.0, motion[axis]);
            upper[axis] = center[axis] + radius + margin + std::max(0.0, motion[axis]);
            if (!std::isfinite(lower[axis]) || !std::isfinite(upper[axis])) return false;
        }
        return true;
    };

    Vec3d leftLower, leftUpper, rightLower, rightUpper;
    if (!getBounds(left, leftLower, leftUpper) || !getBounds(right, rightLower, rightUpper)) return false;
    for (int axis = 0; axis < 3; ++axis) {
        if (leftUpper[axis] < rightLower[axis] || rightUpper[axis] < leftLower[axis]) return true;
    }
    return false;
}

} // namespace moonray::rndr
