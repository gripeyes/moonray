// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <moonray/rendering/rt/gpu/metal/native/NativeTypes.h>
#include <scene_rdl2/common/math/Color.h>

#include <functional>
#include <map>
#include <string>
#include <vector>

namespace moonray {
namespace pbr {
class Light;
class LightFilter;
class LightFilterList;
}
namespace rndr {

/// Copies light filters into the tables of the native Metal renderer.
class NativeFilters
{
public:
    explicit NativeFilters(class NativeScene& scene) : mScene(scene) {}
    /// Adds the filters of one light and the end mark. Returns the name of
    /// what cannot be drawn, or nothing.
    std::string add(const pbr::LightFilterList& list, const pbr::Light& light,
                           std::vector<native::LightFilter>& filters, std::vector<float>& curves);

    /// Samples a function of 0 to 1. Returns where the curve starts.
    static int addCurve(const std::function<scene_rdl2::math::Color(float)>& value, std::vector<float>& curves);

private:
    class NativeScene& mScene;
    // Per scene preparation, share the decoded image across assignments.
    std::map<const pbr::LightFilter*, int> mCookies, mGrids;

    std::string add(const pbr::LightFilter* filter, const pbr::Light& light, unsigned depth, unsigned live,
                           std::vector<native::LightFilter>& filters, std::vector<float>& curves, const char*& phaseGate);
};

} // namespace rndr
} // namespace moonray
