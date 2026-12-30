// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <moonray/rendering/pbr/core/Distribution.h>

#include <cmath>
#include <limits>
#include <vector>

namespace moonray::rndr {

inline const char* packNativeLargeAperture(const pbr::ImageDistribution& image, native::Frame& frame,
                                           std::vector<float>& curves)
{
    const int width = image.getWidth(), height = image.getHeight();
    if (width <= 0 || height <= 0 || !image.isValid()) return "invalid aperture image";
    const uint64_t size = uint64_t{uint32_t(width) + 1} * height;
    if (size > 32ull * 1024 * 1024 || curves.size() > std::numeric_limits<unsigned>::max() - size)
        return "large aperture table exceeds 128 MiB or scene address space";
    const auto& distribution = image.baseDistribution();
    const auto& marginal = distribution.marginalCdf();
    if (!(marginal.getTotalWeight() > 0) || !std::isfinite(marginal.getTotalWeight())) {
        return "invalid aperture density";
    }
    for (int y = 0; y < height; ++y) {
        const float total = distribution.conditionalCdf(y).getTotalWeight();
        if (!(total > 0) || !std::isfinite(total)) return "invalid aperture density";
    }
    frame.apertureWidth = width;
    frame.apertureHeight = height;
    frame.apertureOffset = curves.size();
    frame.cameraProjectionFlags |= native::CAMERA_LARGE_APERTURE;
    curves.reserve(curves.size() + size);
    const auto append = [&](const pbr::GuideDistribution1D& cdf) {
        const float* first = cdf.getCdf();
        curves.insert(curves.end(), first, first + cdf.getSize());
    };
    append(marginal);
    for (int y = 0; y < height; ++y) append(distribution.conditionalCdf(y));
    return nullptr;
}

} // namespace moonray::rndr
