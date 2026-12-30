// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "NativeSparseGrid.h"

#include <moonray/rendering/geom/prim/VdbVolume.h>
#include <moonray/rendering/rt/gpu/metal/native/NativeTypes.h>
#include <scene_rdl2/scene/rdl2/SceneVariables.h>

#include <algorithm>
#include <cmath>

namespace moonray {
namespace rndr {

inline const char*
packNativeDensity(const geom::internal::VdbVolume& volume, const scene_rdl2::rdl2::SceneVariables& vars,
                  native::Medium& medium, std::vector<float>& data)
{
    using namespace scene_rdl2::math;
    using scene_rdl2::rdl2::SceneVariables;
    const auto* grid = volume.getStaticDensityGrid();
    if (!grid || volume.hasEmissionField()) return "a VDB other than static affine density";
    if (grid->background() != 0.f) return "a VDB with nonzero background density";

    const auto& bounds = volume.getDensityIndexBounds();
    for (int i = 0; i != 3; ++i) {
        constexpr int coordinateLimit = 1 << 20;
        if (bounds.min()[i] < -coordinateLimit || bounds.max()[i] > coordinateLimit) {
            return "a VDB with large index coordinates";
        }
    }
    const Vec3f lo(bounds.min().x(), bounds.min().y(), bounds.min().z());
    const Vec3f hi(bounds.max().x(), bounds.max().y(), bounds.max().z());
    const Vec3f center = (lo + hi) * .5f;
    const Vec3f halfSize = (hi - lo) * .5f;
    const Mat4f& toIndex = volume.getDensityRenderToIndex();
    const Mat4f toRender = toIndex.inverse();
    const Vec3f translation = transformPoint(toIndex, Vec3f(0.f)) - center;
    const auto xyz = [](const Vec4f& v) { return Vec3f(v.x, v.y, v.z); };
    const Vec3f rows[] = {xyz(toIndex.vx), xyz(toIndex.vy), xyz(toIndex.vz), translation};
    for (int row = 0; row != 3; ++row) {
        for (int col = 0; col != 4; ++col) {
            const float coefficient = rows[col][row];
            if (!std::isfinite(coefficient)) return "a nonfinite VDB transform";
            medium.toLocal[row * 4 + col] = coefficient;
        }
    }
    const float maxLength = 2.f * (length(xyz(toRender.vx)) * halfSize.x +
                                  length(xyz(toRender.vy)) * halfSize.y +
                                  length(xyz(toRender.vz)) * halfSize.z);
    const float feature = volume.getFeatureSize();
    const float step = feature / vars.get(SceneVariables::sVolumeQuality);
    const float shadowStep = feature / vars.get(SceneVariables::sVolumeShadowQuality);
    if (!std::isfinite(maxLength) || !std::isfinite(step) || !std::isfinite(shadowStep) ||
        step <= 0.f || shadowStep <= 0.f || maxLength > 1024.f * std::min(step, shadowStep)) {
        return "a VDB exceeding the native march step budget";
    }

    // Reject data that would contribute outside the CPU's active topology.
    for (auto v = grid->cbeginValueAll(); v; ++v) {
        const float density = *v;
        if (!std::isfinite(density) || density < 0.f || (!v.isValueOn() && density != 0.f)) {
            return "a VDB with unsupported density values";
        }
    }

    medium.grid = int(data.size());
    if (!sparse::pack(*grid, data)) return "a VDB exceeding the native sparse grid budget";
    medium.gridInterpolation = uint32_t(volume.getDensityInterpolation());
    medium.gridCenter = {center.x, center.y, center.z};
    medium.halfSize = {halfSize.x, halfSize.y, halfSize.z};
    medium.step = step;
    medium.shadowStep = shadowStep;
    return nullptr;
}

} // namespace rndr
} // namespace moonray
