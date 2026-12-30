// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "NativeFrustumGrid.h"

#include <openvdb/openvdb.h>
#include <cstring>
#include <vector>

namespace moonray {
namespace rndr {
namespace sparse {

// Scalar channel of a Tree4 grid. A single hash table indexes 8^3 leaves
// and constant 8, 128 and 4096 tiles. Inactive stored values matter to
// OpenVDB interpolation, including the halo outside the active topology.
inline float bits(uint32_t value)
{
    float f;
    std::memcpy(&f, &value, sizeof(f));
    return f;
}

inline float red(float f) { return f; }
inline float red(const openvdb::Vec3f& v) { return v.x(); }

template<class Grid, class Project>
bool pack(const Grid& grid, std::vector<float>& data, Project project, bool preciseFrustum = false)
{
    constexpr size_t limit = 67108864; // existing 256 MiB native filter buffer budget
    const auto& tree = grid.tree();
    const float background = project(tree.background());
    const size_t leaves = tree.leafCount();
    if (leaves > limit / 512) return false;
    auto tiles = [&](auto emit) {
        auto it = tree.cbeginValueAll();
        it.setMaxDepth(2);
        for (; it; ++it) {
            if (!it.isVoxelValue() && project(*it) != background)
                emit(it.getCoord(), it.getLevel(), project(*it));
        }
    };
    size_t entries = leaves;
    tiles([&](auto, auto, float) { ++entries; });
    if (entries > limit / 5) return false;
    uint32_t capacity = 1;
    while (capacity < 2 * entries) capacity *= 2;
    const size_t start = data.size();
    const auto map = grid.transform().baseMap();
    const auto* frustum = dynamic_cast<const openvdb::math::NonlinearFrustumMap*>(map.get());
    if (!map->isLinear() && !frustum) return false;
    std::array<double, 18> coefficients;
    const bool precise = preciseFrustum && frustum && compensatedFrustum(*frustum, coefficients);
    const size_t hash = start + (precise ? 38 : 20);
    const size_t end = hash + size_t(capacity) * 5 + leaves * 512;
    if (end > limit) return false;
    data.resize(end, 0.f);
    if (precise) {
        for (size_t i = 0; i < coefficients.size(); ++i) {
            const float high = float(coefficients[i]);
            data[start + i] = high;
            data[start + 20 + i] = float(coefficients[i] - double(high));
        }
        // The legacy frustum slot is positive. Its negative sign marks
        // the extended header without changing the affine record layout.
        data[start + 12] = -data[start + 12];
    } else {
        auto inverse = [&](openvdb::Vec3d p) {
            return frustum ? frustum->secondMap().applyInverseMap(p) : map->applyInverseMap(p);
        };
        const auto origin = inverse(openvdb::Vec3d(0.));
        for (int i = 0; i != 3; ++i) {
            openvdb::Vec3d e(0.);
            e[i] = 1.;
            const auto axis = inverse(e) - origin;
            for (int j = 0; j != 3; ++j) data[start + 4*j + i] = float(axis[j]);
            data[start + 4*i + 3] = float(origin[i]);
        }
        if (frustum) {
            const auto& box = frustum->getBBox();
            const auto extent = box.max() - box.min();
            data[start + 12] = float(extent.x());
            data[start + 13] = float(frustum->getGamma());
            data[start + 14] = float(extent.z() / frustum->getDepth());
            data[start + 15] = float(box.min().x() + .5 * extent.x());
            data[start + 16] = float(box.min().y() + .5 * extent.y());
            data[start + 17] = float(box.min().z());
        }
    }
    data[start + 18] = background;
    data[start + 19] = bits(capacity - 1);
    auto insert = [&](const openvdb::Coord& p, uint32_t level, float value) {
        uint32_t h = (uint32_t(p.x()) >> 3) * 73856093u ^ (uint32_t(p.y()) >> 3) * 19349663u ^
                     (uint32_t(p.z()) >> 3) * 83492791u;
        size_t slot;
        do { slot = hash + 5 * (h++ & (capacity - 1)); } while (data[slot + 3] != 0.f);
        for (int i = 0; i != 3; ++i) data[slot + i] = bits(uint32_t(p[i]));
        data[slot + 3] = float(level);
        data[slot + 4] = value;
    };
    tiles(insert);
    size_t offset = hash + 5 * capacity;
    for (auto leaf = tree.cbeginLeaf(); leaf; ++leaf) {
        insert(leaf->origin(), 4, bits(uint32_t(offset - start)));
        for (unsigned i = 0; i != 512; ++i) data[offset++] = project(leaf->getValue(i));
    }
    return true;
}
template<class Grid>
bool pack(const Grid& grid, std::vector<float>& data)
{
    return pack(grid, data, [](const auto& value) { return red(value); });
}
} // namespace sparse
} // namespace rndr
} // namespace moonray
