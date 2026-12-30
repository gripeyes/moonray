// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "NativeSparseGrid.h"

#include <scene_rdl2/common/math/Mat4.h>

#include <algorithm>
#include <cmath>

namespace moonray::rndr {

inline bool
packNativeTemperature(const openvdb::VectorGrid& grid, const scene_rdl2::math::Mat4f& renderToPrimitive,
                      std::vector<float>& data)
{
    using namespace scene_rdl2::math;
    if (!grid.transform().isLinear()) return false;
    const auto valid = [](const openvdb::Vec3f& v) {
        for (int c = 0; c < 3; ++c) {
            if (!std::isfinite(v[c]) || v[c] < 0.f) return false;
        }
        return true;
    };
    if (!valid(grid.background())) return false;
    for (auto v = grid.cbeginValueAll(); v; ++v) {
        if (!valid(*v)) return false;
    }

    const Vec3f translation = transformPoint(renderToPrimitive, Vec3f(0.f));
    const openvdb::Vec3d position(translation.x, translation.y, translation.z);
    const auto origin = grid.transform().worldToIndex(position);
    float matrix[12];
    for (int i = 0; i < 3; ++i) {
        Vec3f axis(0.f);
        axis[i] = 1.f;
        axis = transformVector(renderToPrimitive, axis);
        const auto basis = grid.transform().worldToIndex(position + openvdb::Vec3d(axis.x, axis.y, axis.z)) - origin;
        for (int j = 0; j < 3; ++j) matrix[4*j + i] = float(basis[j]);
        matrix[4*i + 3] = float(origin[i]);
    }
    for (float coefficient : matrix) {
        if (!std::isfinite(coefficient)) return false;
    }

    const size_t start = data.size();
    data.resize(start + 3);
    for (int c = 0; c < 3; ++c) {
        const size_t channel = data.size();
        if (!sparse::pack(grid, data, [c](const openvdb::Vec3f& v) { return v[c]; })) {
            data.resize(start);
            return false;
        }
        data[start + c] = sparse::bits(uint32_t(channel - start));
        std::copy_n(matrix, 12, data.begin() + channel);
    }
    return true;
}

} // namespace moonray::rndr
