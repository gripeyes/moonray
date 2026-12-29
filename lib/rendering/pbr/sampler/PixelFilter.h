// Copyright 2023-2024 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "SamplingConstants.h"
#include <moonray/rendering/pbr/sampler/Sampling_ispc_stubs.h>

#include <scene_rdl2/common/math/Constants.h>

#include <algorithm>
#include <array>
#include <cmath>

namespace moonray {
namespace pbr {

class PixelFilter
{
public:
    explicit PixelFilter(float footprint) : mFootprint(footprint) {}
    virtual ~PixelFilter() {}

    // This assumes a separatable filter. Call twice, once for each dimension.
    void apply(utype dataSize, float* data) const
    {
        applyFilter(dataSize, data);
        applyOffset(dataSize, data);
    }

    float getDesiredFootprint() const { return mFootprint; }

private:
    virtual void applyFilter(utype dataSize, float* data) const = 0;
    virtual void applyOffset(utype dataSize, float* data) const = 0;

    float mFootprint;
};

class BoxPixelFilter final : public PixelFilter
{
public:
    explicit BoxPixelFilter(float footprint) :
        PixelFilter(footprint)
    {
    }

private:
    void applyFilter(utype /*dataSize*/, float* /*data*/) const override
    {
        // It's box...do nothing.
    }

    void applyOffset(utype dataSize, float* data) const override
    {
        const float widthMultiplier = getDesiredFootprint();

        std::transform(data, data + dataSize, data,
                [widthMultiplier](float x) {
                    // The mean is 0.5. To scale property, we need to transform to
                    // 0, scale, and then transform back.
                    return (x - 0.5f) * widthMultiplier + 0.5f;
                });
    }
};

class CubicBSplinePixelFilter final : public PixelFilter
{
public:
    explicit CubicBSplinePixelFilter(float footprint) :
        PixelFilter(footprint)
    {
    }

private:
    void applyFilter(utype dataSize, float* data) const override
    {
        ispc::PBR_cubicBSplineWarp(dataSize, data);
    }

    void applyOffset(utype dataSize, float* data) const override
    {
        const float filterFootprint = 4.0f;
        const float widthMultiplier = getDesiredFootprint()/filterFootprint;

        // The pixel filters will move the sample so that the mean is around
        // zero. Without the pixel filters, the mean is 0.5.
        ispc::PBR_filterOffset(dataSize, data, widthMultiplier);
    }
};

class QuadraticBSplinePixelFilter final : public PixelFilter
{
public:
    explicit QuadraticBSplinePixelFilter(float footprint) :
        PixelFilter(footprint)
    {
    }

private:
    void applyFilter(utype dataSize, float* data) const override
    {
        ispc::PBR_quadraticBSplineWarp(dataSize, data);
    }

    void applyOffset(utype dataSize, float* data) const override
    {
        const float filterFootprint = 3.0f;
        const float widthMultiplier = getDesiredFootprint()/filterFootprint;

        // The pixel filters will move the sample so that the mean is around
        // zero. Without the pixel filters, the mean is 0.5.
        ispc::PBR_filterOffset(dataSize, data, widthMultiplier);
    }
};

// A filter given by its shape on [-1, 1], which must be symmetric and not negative.
// The samples are distributed by inverting the cumulative distribution of the shape.
class ShapedPixelFilter final : public PixelFilter
{
public:
    using Shape = double (*)(double);
    const auto& cumulativeWeights() const { return mCdf; }

    ShapedPixelFilter(float footprint, Shape shape) :
        PixelFilter(footprint)
    {
        double sum = 0.0;
        for (int i = 0; i < sNumBins; ++i) {
            mCdf[i] = sum;
            sum += shape((i + 0.5) * 2.0 / sNumBins - 1.0);
        }
        for (int i = 0; i < sNumBins; ++i) {
            mCdf[i] /= sum;
        }
        mCdf[sNumBins] = 1.0f;
    }

    // These match the filters of the same name in OpenImageIO
    static double triangle(double x)
    {
        return 1.0 - std::abs(x);
    }

    static double gaussian(double x)
    {
        return std::exp(-2.0 * x * x);
    }

    static double blackmanHarris(double x)
    {
        const double t = scene_rdl2::math::sPi * (x + 1.0);
        return 0.35875 - 0.48829 * std::cos(t) + 0.14128 * std::cos(2.0 * t) - 0.01168 * std::cos(3.0 * t);
    }

private:
    void applyFilter(utype dataSize, float* data) const override
    {
        std::transform(data, data + dataSize, data,
                [this](float u) {
                    const auto upper = std::upper_bound(mCdf.begin() + 1, mCdf.end() - 1, u);
                    const auto lower = upper - 1;
                    const float bin = (lower - mCdf.begin()) + (u - *lower) / (*upper - *lower);
                    return bin * 2.0f / sNumBins - 1.0f;
                });
    }

    void applyOffset(utype dataSize, float* data) const override
    {
        const float filterFootprint = 2.0f;
        const float widthMultiplier = getDesiredFootprint()/filterFootprint;

        // The pixel filters will move the sample so that the mean is around
        // zero. Without the pixel filters, the mean is 0.5.
        ispc::PBR_filterOffset(dataSize, data, widthMultiplier);
    }

    static constexpr int sNumBins = 256;
    std::array<float, sNumBins + 1> mCdf;
};

} // namespace pbr
} // namespace moonray

