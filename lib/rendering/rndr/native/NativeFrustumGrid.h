// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <openvdb/math/Maps.h>

#include <algorithm>
#include <array>
#include <cmath>

namespace moonray::rndr::sparse {

// Keep the live filter on its current representation until the new one
// passes its device and paired renderer checks.
inline constexpr bool kNativeFrustumQualified = false;

inline bool compensatedFrustum(const openvdb::math::NonlinearFrustumMap& frustum,
                               std::array<double, 18>& coefficients)
{
    const auto& box = frustum.getBBox();
    const auto extent = box.max() - box.min();
    constexpr double limit = 0x1p20;
    for (int i = 0; i < 3; ++i) {
        if (!std::isfinite(box.min()[i]) || !std::isfinite(box.max()[i]) ||
            std::abs(box.min()[i]) > limit || std::abs(box.max()[i]) > limit || extent[i] <= 0.0) return false;
    }
    const double depth = frustum.getDepth();
    if (!std::isfinite(depth) || depth <= 0.0) return false;

    const auto forward = frustum.secondMap().getMat4();
    const auto inverse = frustum.secondMap().inverse()->getMat4();
    double forwardNorm = 0.0;
    double inverseNorm = 0.0;
    for (int j = 0; j < 3; ++j) {
        double forwardSum = 0.0;
        double inverseSum = 0.0;
        for (int i = 0; i < 3; ++i) {
            forwardSum += std::abs(forward(i, j));
            inverseSum += std::abs(inverse(i, j));
        }
        forwardNorm = std::max(forwardNorm, forwardSum);
        inverseNorm = std::max(inverseNorm, inverseSum);
        for (int i = 0; i < 4; ++i) coefficients[4 * j + i] = inverse(i, j);
    }
    if (!std::isfinite(forwardNorm * inverseNorm) || forwardNorm * inverseNorm > 1e6) return false;
    coefficients[12] = extent.x();
    coefficients[13] = frustum.getGamma();
    coefficients[14] = extent.z() / depth;
    coefficients[15] = box.min().x() + .5 * extent.x();
    coefficients[16] = box.min().y() + .5 * extent.y();
    coefficients[17] = box.min().z();
    return std::all_of(coefficients.begin(), coefficients.end(), [](double value) {
        return std::isfinite(value) && std::abs(value) <= limit;
    }) && float(coefficients[12]) > 0.f && float(coefficients[14]) > 0.f;
}

} // namespace moonray::rndr::sparse
