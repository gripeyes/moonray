// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "MetalGPUPrimitive.h"
#include "NativeVolumeBox.h"

#include <scene_rdl2/common/math/Vec3.h>
#include <scene_rdl2/scene/rdl2/VisibilityFlags.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>

namespace moonray::rt {

inline const char*
packNativeConvexVolume(const MetalGPUTriMesh& mesh, NativeVolumeBox& volume)
{
    using namespace scene_rdl2;
    using namespace scene_rdl2::math;
    if (mesh.mVisibility & rdl2::ALL_VISIBLE) return "a volume mesh with a surface assignment";
    if (mesh.mEnableMotionBlur || mesh.mIsNormalReversed) return "a moving or reversed volume mesh";
    if (mesh.mShadowLinkLights.count() || mesh.mShadowLinkReceivers.count()) return "volume shadow linking";

    const size_t count = mesh.mIndices.count() / 3;
    if (count < 4 || count > 32 || mesh.mNumVertices < 4 || mesh.mNumVertices > 96 ||
        mesh.mAssignmentIds.count() != count) return "a volume mesh outside the native plane budget";
    const auto* assignments = mesh.mAssignmentIds.cpu_ptr();
    for (size_t i = 1; i < count; ++i) {
        if (assignments[i] != assignments[0]) return "a volume mesh with mixed assignments";
    }

    const auto* verts = mesh.mVertices.cpu_ptr();
    const auto* indices = mesh.mIndices.cpu_ptr();
    std::array<Vec3d, 96> positions;
    Vec3d center(0.0);
    for (size_t i = 0; i < mesh.mNumVertices; ++i) {
        const auto xyz = verts[i];
        if (!std::isfinite(xyz.x) || !std::isfinite(xyz.y) || !std::isfinite(xyz.z)) {
            return "a volume mesh with nonfinite vertices";
        }
        positions[i] = Vec3d(xyz.x, xyz.y, xyz.z);
        center += positions[i];
    }
    center /= double(mesh.mNumVertices);
    const Vec3f centerF(center);
    center = Vec3d(centerF);
    double radius = 0.0;
    for (size_t i = 0; i < mesh.mNumVertices; ++i) {
        positions[i] -= center;
        radius = std::max(radius, length(positions[i]));
    }
    if (!std::isfinite(radius) || radius <= 0.0) return "a degenerate volume mesh";

    std::map<std::pair<unsigned, unsigned>, unsigned> edges;
    volume.planes.reserve(4 * count);
    for (size_t i = 0; i < count; ++i) {
        const unsigned* triangle = indices + 3 * i;
        for (int j = 0; j < 3; ++j) {
            if (triangle[j] >= mesh.mNumVertices) return "a volume mesh with invalid vertex indices";
            if (++edges[{triangle[j], triangle[(j + 1) % 3]}] != 1) {
                return "a volume mesh with nonmanifold edges";
            }
        }
        const Vec3d& a = positions[triangle[0]];
        const Vec3d raw = cross(positions[triangle[1]] - a, positions[triangle[2]] - a);
        const double magnitude = length(raw);
        if (magnitude <= 1e-12 * radius * radius) return "a degenerate volume mesh";
        const Vec3d normal = raw / magnitude;
        const double offset = dot(normal, a);
        if (offset <= 1e-7 * radius) return "a volume mesh without an outward convex shell";
        for (size_t v = 0; v < mesh.mNumVertices; ++v) {
            if (dot(normal, positions[v]) > offset + 1e-7 * radius) {
                return "a volume mesh without an outward convex shell";
            }
        }
        volume.planes.insert(volume.planes.end(),
            {float(normal.x), float(normal.y), float(normal.z), float(offset)});
    }
    for (const auto& entry : edges) {
        const auto [a, b] = entry.first;
        if (!edges.count({b, a})) return "a volume mesh with boundary edges";
    }

    volume.assignment = assignments[0];
    volume.visibility = mesh.mVisibility >> rdl2::sNumVisibilityTypes;
    volume.toLocal[3] = -centerF.x;
    volume.toLocal[7] = -centerF.y;
    volume.toLocal[11] = -centerF.z;
    return nullptr;
}

} // namespace moonray::rt
