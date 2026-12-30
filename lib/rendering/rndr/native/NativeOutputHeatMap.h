// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <moonray/rendering/mcrt_common/Clock.h>
#include <moonray/rendering/rndr/Film.h>
#include <moonray/rendering/rt/gpu/metal/native/NativeTypes.h>

#include <cmath>
#include <vector>

namespace moonray::rndr {

// As with CPU bundles, attribute an observed execution interval only to its
// ray owners. Credit each pixel in proportion to its active ray steps.
class NativeHeatMapTiming
{
public:
    NativeHeatMapTiming(const native::Frame& frame, const float* values, size_t size)
        : mFrame(frame), mValues(values), mSeconds(frame.heatMapOffset ? size : 0)
    {}

    bool charge(size_t first, size_t count, double seconds)
    {
        if (!(seconds > 0.) || !std::isfinite(seconds)) return false;
        const size_t end = first + count;
        double rays = 0.;
        for (size_t i = first; i < end; ++i) rays += rayCount(i);
        if (!(rays >= count) || !std::isfinite(rays)) return false;
        const double secondsPerRay = seconds / rays;
        for (size_t i = first; i < end; ++i) mSeconds[i] += rayCount(i) * secondsPerRay;
        return true;
    }

    void merge(Film& film, size_t i, unsigned x, unsigned y) const
    {
        util::atomicAdd(&film.getHeatMap(x, y), mcrt_common::Clock::nanoseconds(mSeconds[i]));
    }

private:
    float rayCount(size_t i) const { return mValues[i * mFrame.layerFloats + mFrame.heatMapOffset - 1]; }

    const native::Frame& mFrame;
    const float* mValues;
    std::vector<double> mSeconds;
};

} // namespace moonray::rndr
