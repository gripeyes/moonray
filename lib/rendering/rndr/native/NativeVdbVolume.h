// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "NativeVdbField.h"

#include <moonray/rendering/geom/prim/VdbVolume.h>
#include <moonray/rendering/rt/gpu/metal/native/NativeTypes.h>
#include <moonray/rendering/rt/gpu/metal/native/NativeVolumeGridLayout.h>
#include <scene_rdl2/scene/rdl2/SceneVariables.h>
#include <scene_rdl2/scene/rdl2/VisibilityFlags.h>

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
    Vec3f motion;
    const auto* grid = volume.getNativeDensityGrid(motion);
    if (!grid) return "a VDB with unsupported density transform or velocity";
    for (int i = 0; i < 3; ++i) {
        if (!std::isfinite(motion[i]) || std::abs(motion[i]) > 0x1p20f) return "a VDB with unbounded translation";
    }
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
    const Vec3f dimensions = hi - lo;
    const Vec3f halfSize = dimensions * .5f;
    if (dimensions.x + dimensions.y + dimensions.z > (1024 - 3) * 8.f) {
        return "a VDB exceeding the native topology step budget";
    }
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

    if (int(volume.getDensityInterpolation()) == 2 &&
        std::max({medium.albedo.x, medium.albedo.y, medium.albedo.z}) > 0.f) {
        return "a scattering VDB with quadratic density interpolation";
    }

    // Reject data that would contribute outside the CPU's active topology.
    for (auto v = grid->cbeginValueAll(); v; ++v) {
        const float density = *v;
        if (!std::isfinite(density) || density < 0.f || (!v.isValueOn() && density != 0.f)) {
            return "a VDB with unsupported density values";
        }
    }

    const size_t start = data.size();
    if (!sparse::pack(*grid, data)) return "a VDB exceeding the native sparse grid budget";

    // Match OpenVDB VolumeHDDA: every allocated leaf is an interval at
    // dimension eight, and active upper-level tiles also participate.
    auto topology = openvdb::FloatGrid::create();
    const auto& topologyTree = volume.getDensityTopology();
    auto active = topologyTree.cbeginValueOn();
    active.setMaxDepth(2);
    for (; active; ++active) {
        topology->tree().addTile(active.getLevel(), active.getCoord(), 1.f, true);
    }
    for (auto leaf = topologyTree.cbeginLeaf(); leaf; ++leaf) {
        topology->tree().addTile(1, leaf->origin(), 1.f, true);
    }
    const size_t topologyStart = data.size();
    if (!sparse::pack(*topology, data)) {
        data.resize(start);
        return "a VDB exceeding the native sparse topology budget";
    }
    // The CPU's BVH proxy (VdbVolume::initialize) spans the outermost active voxels. A ray that
    // misses it never sees the interpolated falloff outside.
    const auto activeBounds = volume.getActiveVoxelBounds();
    for (int i = 0; i != 3; ++i) {
        data[topologyStart + native::kTopologyLower + i] = float(activeBounds.min()[i]);
        data[topologyStart + native::kTopologyUpper + i] = float(activeBounds.max()[i]);
    }
    data[start + native::kVolumeTopology] = sparse::bits(uint32_t(topologyStart - start));
    data[start + native::kVolumeMotionX] = motion.x;
    data[start + native::kVolumeMotionY] = motion.y;
    data[start + native::kVolumeMotionZ] = motion.z;
    medium.grid = int(start);
    medium.gridInterpolation = uint32_t(volume.getDensityInterpolation());
    medium.gridCenter = {center.x, center.y, center.z};
    medium.halfSize = {halfSize.x, halfSize.y, halfSize.z};
    medium.step = step;
    medium.shadowStep = shadowStep;
    if (const auto* baked = volume.getBakedExtinctionGrid()) {
        const int offset = int(data.size());
        if (!packNativeVdbField(*baked, volume.getTransform().inverse(), data)) {
            data.resize(start);
            return "a VDB with unsupported baked extinction values, transform or storage";
        }
        medium.extinctionGrid = offset;
    }
    const auto* temperature = volume.getEmissionGrid();
    if (temperature && (medium.emission.x > 0.f || medium.emission.y > 0.f || medium.emission.z > 0.f)) {
        using namespace scene_rdl2::rdl2;
        constexpr uint32_t cameraMedium = CAMERA | SHADOW | CONTAINS_CAMERA;
        if ((medium.visibility & ~cameraMedium) ||
            medium.albedo.x > 0.f || medium.albedo.y > 0.f || medium.albedo.z > 0.f) {
            data.resize(start);
            return "a VDB emission field used for scattering or bounce illumination";
        }
        const int offset = int(data.size());
        if (!packNativeVdbField(*temperature, volume.getTransform().inverse(), data)) {
            data.resize(start);
            return "a VDB with unsupported temperature values, transform or storage";
        }
        medium.temperatureGrid = offset;
    }
    return nullptr;
}

} // namespace rndr
} // namespace moonray
