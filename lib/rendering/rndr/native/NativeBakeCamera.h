// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <moonray/rendering/pbr/camera/BakeCamera.h>

#include <limits>
#include <vector>

namespace moonray::rndr {

inline const char* packNativeBakeCamera(const pbr::BakeCamera& camera, native::Frame& frame, std::vector<float>& curves)
{
    using namespace scene_rdl2::math;
    const Vec3fa* positions;
    const Vec3f* normals;
    unsigned width, height;
    Mat4d toRender;
    float bias;
    bool relative;
    int mode;
    if (!camera.getProjectionMap(positions, normals, width, height, toRender, bias, relative, mode)) {
        return "unavailable bake UV map, mapped bake normals or animated bake geometry transform";
    }

    const size_t count = size_t(width) * height;
    const size_t stride = normals ? 7 : 4;
    if (count > 4194304 || curves.size() > std::numeric_limits<unsigned>::max() - 12 - count * stride) {
        return "more than 4M bake UV map texels or too much scene data";
    }
    frame.cameraProjection = native::CAMERA_BAKE;
    frame.cameraProjectionFlags = unsigned(mode) | (relative ? native::CAMERA_BAKE_RELATIVE_BIAS : 0) |
                                  (normals ? native::CAMERA_BAKE_HAS_NORMALS : 0);
    frame.cameraParameters[0] = camera.getApertureWindowWidth();
    frame.cameraParameters[1] = camera.getApertureWindowHeight();
    frame.cameraParameters[2] = bias;
    // Bake cameras have no lens distribution. The same storage points at the
    // affine transform and CPU-generated UV positions and normals.
    frame.apertureOffset = curves.size();
    frame.apertureWidth = width;
    frame.apertureHeight = height;
    curves.reserve(curves.size() + 12 + count * stride);
    for (unsigned row = 0; row < 3; ++row) {
        for (unsigned column = 0; column < 4; ++column) curves.push_back(float(toRender[column][row]));
    }
    for (size_t i = 0; i < count; ++i) {
        const auto& p = positions[i];
        if (p.w != 0.f) {
            curves.insert(curves.end(), {p.x, p.y, p.z, 1.f});
            if (normals) curves.insert(curves.end(), {normals[i].x, normals[i].y, normals[i].z});
        } else {
            curves.insert(curves.end(), stride, 0.f);
        }
    }
    return nullptr;
}

} // namespace moonray::rndr
