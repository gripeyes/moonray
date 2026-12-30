// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#include "NativeFilters.h"
#include "NativeFilterLimits.h"
#include "NativeSparseGrid.h"
#include <moonray/rendering/pbr/lightfilter/VdbLightFilter.h>
#include <moonray/rendering/shading/OpenVdbSampler.h>
#include "NativeScene.h"
#include <moonray/rendering/pbr/lightfilter/CookieLightFilter.h>
#include <moonray/rendering/pbr/lightfilter/CookieLightFilter_v2.h>

#include <moonray/rendering/pbr/light/Light.h>
#include <moonray/rendering/pbr/lightfilter/BarnDoorLightFilter.h>
#include <moonray/rendering/pbr/lightfilter/ColorRampLightFilter.h>
#include <moonray/rendering/pbr/lightfilter/CombineLightFilter.h>
#include <moonray/rendering/pbr/lightfilter/DecayLightFilter.h>
#include <moonray/rendering/pbr/lightfilter/IntensityLightFilter.h>
#include <moonray/rendering/pbr/lightfilter/RodLightFilter.h>
#include <scene_rdl2/scene/rdl2/rdl2.h>

#include <cmath>

namespace moonray {
namespace rndr {

using namespace scene_rdl2::math;
namespace rdl2 = scene_rdl2::rdl2;

namespace {

NativeVec3
toNative(const Color& c) { return {c.r, c.g, c.b}; }

// Rows for x, y and z, or for x, y and w
void
setRows(const Mat4f& m, float* rows, bool projective = false)
{
    const Vec4f* columns[4] = {&m.vx, &m.vy, &m.vz, &m.vw};
    for (int i = 0; i < 4; ++i) {
        rows[i] = columns[i]->x;
        rows[4 + i] = columns[i]->y;
        rows[8 + i] = projective ? columns[i]->w : columns[i]->z;
    }
}

} // namespace

int
NativeFilters::addCurve(const std::function<Color(float)>& value, std::vector<float>& curves)
{
    const int first = curves.size();
    for (int i = 0; i <= native::kCurveSteps; ++i) {
        const Color c = value(float(i) / native::kCurveSteps);
        curves.insert(curves.end(), {c.r, c.g, c.b});
    }
    return first;
}

std::string
NativeFilters::add(const pbr::LightFilterList& list, const pbr::Light& light,
                   std::vector<native::LightFilter>& filters, std::vector<float>& curves)
{
    const char* phaseGate = nullptr;
    for (int i = 0; i < list.getLightFilterCount(); ++i) {
        const std::string problem = add(list.getLightFilter(i), light, 0, 0, filters, curves, phaseGate);
        if (!problem.empty()) return problem;
    }
    filters.push_back({});
    return phaseGate ? phaseGate : "";
}

std::string
NativeFilters::add(const pbr::LightFilter* filter, const pbr::Light& light, unsigned depth, unsigned live,
                   std::vector<native::LightFilter>& filters, std::vector<float>& curves, const char*& phaseGate)
{
    native::LightFilter f = {};
    f.curve = -1;
    f.motion = -1;
    // Keep motion records out of the hot static filter array. The CPU already
    // decomposed the transforms and aligned the quaternion hemispheres.
    auto motion = [&](const auto* source) {
        f.motion = int(curves.size());
        for (int i = 0; i < 2; ++i) {
            const auto& p = source->mPosition[i];
            const auto& q = source->mOrientation[i];
            const auto& a = source->mLocal2RenderScale[i];
            curves.insert(curves.end(), {p.x, p.y, p.z, q.i, q.j, q.k, q.r,
                          a.vx.x, a.vx.y, a.vx.z, a.vy.x, a.vy.y, a.vy.z, a.vz.x, a.vz.y, a.vz.z});
        }
    };
    f.density = 1.f;
    f.color = {1.f, 1.f, 1.f};

    auto projection = [&](const auto* cookie) {
        f.type = native::LIGHTFILTER_COOKIE;
        f.density = cookie->mDensity;
        if (cookie->mInvert) f.flags |= native::LIGHTFILTER_INVERT;
        setRows(cookie->mProjectorR2S[0], f.toFilter, f.mode != SPHERICAL_LATLONG);
        setRows(cookie->mProjectorR2S[1], f.toScreen, f.mode != SPHERICAL_LATLONG);
        f.curve = int(curves.size());
        for (int i = 0; i < 2; ++i) {
            const auto& p = cookie->mProjectorPos[i];
            const auto& d = cookie->mProjectorDir[i];
            curves.insert(curves.end(), {p.x, p.y, p.z, d.x, d.y, d.z});
        }
        curves.insert(curves.end(), {cookie->mBlurNearDistance, cookie->mBlurMidpoint, cookie->mBlurFarDistance,
                      cookie->mBlurNearValue, cookie->mBlurMidValue, cookie->mBlurFarValue,
                      float(cookie->mBlurType), float(cookie->mOutsideProjection)});
    };
    if (const auto* intensity = dynamic_cast<const pbr::IntensityLightFilter*>(filter)) {
        if (intensity->mLightPathSelection < LIGHTPATHSELECTION_ALL_PATHS ||
            intensity->mLightPathSelection > LIGHTPATHSELECTION_INDIRECT_SPECULAR_FIRST_BOUNCE) {
            return "an invalid intensity filter path selection";
        }
        f.type = native::LIGHTFILTER_CONSTANT;
        f.mode = intensity->mLightPathSelection;
        f.color = toNative(intensity->mRadianceMod);

    } else if (const auto* vdb = dynamic_cast<const pbr::VdbLightFilter*>(filter)) {
        f.type = native::LIGHTFILTER_VDB;
        setRows(vdb->mVdbR2V[0], f.toFilter);
        setRows(vdb->mVdbR2V[1], f.toScreen);
        f.mode = vdb->mVdbInterpolation;
        f.radius = vdb->mBlurValue;
        f.edge = float(vdb->mBlurType);
        f.color = toNative(vdb->mColorTint);
        if (vdb->mInvertDensity) f.flags |= native::LIGHTFILTER_INVERT;
        const auto* ramp = vdb->mDensityRamp.asIspc();
        f.curve = int(curves.size());
        curves.push_back(float(ramp->mNumEntries));
        for (int i = 0; i < ramp->mNumEntries; ++i) {
            curves.insert(curves.end(), {ramp->mInputs[i], ramp->mOutputs[i],
                          float(ramp->mInterpolators[i]), ramp->mSlopes[i]});
        }
        // A missing grid has constant density one in VdbLightFilter::sampleVdb.
        f.cookieTexture = -1;
        if (!std::equal(f.toFilter, f.toFilter + 12, f.toScreen)) f.motion = -2;
        const auto saved = mGrids.find(filter);
        if (saved != mGrids.end()) {
            f.cookieTexture = saved->second;
        } else if (vdb->mDensitySampler) {
            const auto& grid = vdb->mDensitySampler->grid();
            f.cookieTexture = int(curves.size());
            const auto project = [](const auto& value) { return sparse::red(value); };
            bool ok;
            if (grid.isType<openvdb::FloatGrid>())
                ok = sparse::pack(static_cast<const openvdb::FloatGrid&>(grid), curves, project, sparse::kNativeFrustumQualified);
            else if (grid.isType<openvdb::VectorGrid>())
                ok = sparse::pack(static_cast<const openvdb::VectorGrid&>(grid), curves, project, sparse::kNativeFrustumQualified);
            else return "unsupported VDB filter value type";
            if (!ok) return "VDB filter storage limit or unsupported grid transform";
            mGrids.emplace(filter, f.cookieTexture);
        }
    } else if (const auto* decay = dynamic_cast<const pbr::DecayLightFilter*>(filter)) {
        f.type = native::LIGHTFILTER_DECAY;
        f.flags = (decay->mFalloffNear ? native::LIGHTFILTER_NEAR : 0) |
                  (decay->mFalloffFar ? native::LIGHTFILTER_FAR : 0);
        f.range[0] = decay->mNearStart;
        f.range[1] = decay->mNearEnd;
        f.range[2] = decay->mFarStart;
        f.range[3] = decay->mFarEnd;
        f.nearDistance = decay->mIntensityNearDistance;

    } else if (const auto* rod = dynamic_cast<const pbr::RodLightFilter*>(filter)) {
        if (rod->isMb()) motion(rod);
        f.type = native::LIGHTFILTER_ROD;
        f.flags = rod->mInvert ? native::LIGHTFILTER_INVERT : 0;
        f.density = rod->mDensity;
        f.color = toNative(rod->mColor);
        setRows(Mat4f(rod->mRender2Local0), f.toFilter);
        f.corner[0] = rod->mBoxCorner.x;
        f.corner[1] = rod->mBoxCorner.y;
        f.corner[2] = rod->mBoxCorner.z;
        f.radius = rod->mRadius;
        f.edge = rod->mEdge;
        f.curve = addCurve([&](float t) { return Color(rod->mRamp.eval1D(t)); }, curves);

    } else if (const auto* doors = dynamic_cast<const pbr::BarnDoorLightFilter*>(filter)) {
        if (!doors->mUseLightXform && doors->isMb()) motion(doors);
        const auto* flat = dynamic_cast<const pbr::LocalParamLight*>(&light);
        if (doors->mUseLightXform && light.isMb()) f.motion = -2;
        if (doors->mUseLightXform && !flat) f.motion = -3; // orientation only for distant and dome lights
        f.type = native::LIGHTFILTER_BARN_DOOR;
        f.flags = (doors->mInvert ? native::LIGHTFILTER_INVERT : 0) |
                  (doors->mMode == PHYSICAL ? native::LIGHTFILTER_PHYSICAL : 0);
        f.mode = doors->mPreBarnMode;
        f.front = doors->mPreBarnDist;
        f.density = doors->mDensity;
        f.color = toNative(doors->mColor);
        f.focalDistance = doors->mFocalDist;
        f.radius = doors->mRadius;
        if (f.motion != -3)
            setRows(Mat4f(doors->mUseLightXform ? flat->getXformRender2Local(0.f) : doors->mRender2Local0), f.toFilter);
        setRows(doors->mProjector2Screen, f.toScreen, true);
        f.corner[0] = doors->mMinCorner.x;
        f.corner[1] = doors->mMinCorner.y;
        f.corner[2] = doors->mMaxCorner.x;
        f.corner[3] = doors->mMaxCorner.y;
        f.edges[0] = doors->mReciprocalEdgeScales[BARNDOOR_EDGE_LEFT];
        f.edges[1] = doors->mReciprocalEdgeScales[BARNDOOR_EDGE_BOTTOM];
        f.edges[2] = doors->mReciprocalEdgeScales[BARNDOOR_EDGE_RIGHT];
        f.edges[3] = doors->mReciprocalEdgeScales[BARNDOOR_EDGE_TOP];
        // The blur of BarnDoorLightFilter: a normal distribution cut off at 1
        const auto integral = [](float x) { return .5f * (1.f + std::erf(x / std::sqrt(.2f))); };
        const float missing = integral(-1.f);
        f.curve = addCurve([&](float t) {
            return Color(integral(1.f - 2.f * t) * (1.f + 2.f * missing) - missing);
        }, curves);

    } else if (const auto* ramp = dynamic_cast<const pbr::ColorRampLightFilter*>(filter)) {
        f.type = native::LIGHTFILTER_RAMP;
        f.density = ramp->mDensity;
        f.color = toNative(Color(ramp->mIntensity));
        const bool radial = ramp->mMode == RADIAL;
        if (radial) f.flags |= ramp->mUseXform ? native::LIGHTFILTER_RADIAL : native::LIGHTFILTER_TO_LIGHT;
        else if (!ramp->mUseXform || ramp->mWrapMode == MIRROR) f.flags |= native::LIGHTFILTER_MIRROR;
        if (ramp->mUseXform) {
            setRows(ramp->mXform[0], f.toFilter);
            for (int i = 8; i < 12; ++i) f.toFilter[i] = -f.toFilter[i];
        } else {
            const Vec3f direction = light.getDirection(0.f);
            f.toFilter[8] = direction.x;
            f.toFilter[9] = direction.y;
            f.toFilter[10] = direction.z;
            f.toFilter[11] = -dot(direction, light.getPosition(0.f));
        }
        const rdl2::LightFilter* object = ramp->mRdlLightFilter;
        float begin = object->get<rdl2::Float>("begin_distance"), end = object->get<rdl2::Float>("end_distance");
        if (begin >= end) {
            begin = 0.f;
            end = 1.f;
        }
        const auto& stops = object->get<rdl2::FloatVector>("distances");
        float low = 0.f, high = 1.f;
        for (float stop : stops) {
            low = min(low, stop);
            high = max(high, stop);
        }
        const float first = begin + low * (end - begin), size = (high - low) * (end - begin);
        f.range[0] = first;
        f.range[1] = 1.f / size;
        f.curve = addCurve([&](float t) { return ramp->mColorRamp.eval1D(first + t * size); }, curves);

    } else if (const auto* cookie = dynamic_cast<const pbr::CookieLightFilter*>(filter)) {
        if (!cookie->mMapShader) {
            f.type = native::LIGHTFILTER_CONSTANT;
        } else {
            const auto* map = reinterpret_cast<const rdl2::Map*>(cookie->mMapShader);
            const auto slot = mScene.mapSlot(map, sWhite);
            f.mode = 3;  // map projection retains coordinates outside the unit square in DEFAULT mode
            f.color = slot.value;
            f.cookieTexture = slot.texture;
            projection(cookie);
        }
    } else if (const auto* cookie = dynamic_cast<const pbr::CookieLightFilter_v2*>(filter)) {
        auto cached = mCookies.find(filter);
        if (cached != mCookies.end()) {
            auto copy = filters[cached->second];
            copy.parent = 0;
            copy.flags &= ~(native::LIGHTFILTER_FIRST | native::LIGHTFILTER_LAST);
            filters.push_back(copy);
            return "";
        }
        mCookies.emplace(filter, int(filters.size()));
        f.mode = cookie->mProjectorType;
        f.color = toNative(cookie->mTextureFallbackColor);
        projection(cookie);
        const auto* image = cookie->mDistribution;
        const int w = image ? image->getWidth() : 0, h = image ? image->getHeight() : 0;
        if (image && (w <= 0 || h <= 0 || int64_t(w) * h > 16777216 ||
                      curves.size() + 10 + size_t(w) * h * 3 > 67108864)) return "cookie image storage budget";
        curves.insert(curves.end(), {float(w), float(h)});
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const auto c = image->eval((x + .5f) / w, (y + .5f) / h, 0.f, pbr::TEXTURE_FILTER_NEAREST);
                curves.insert(curves.end(), {c.r, c.g, c.b});
            }
        }
    } else if (const auto* group = dynamic_cast<const pbr::CombineLightFilter*>(filter)) {
        f.type = native::LIGHTFILTER_COMBINE;
        f.mode = group->mMode;
        f.children = group->mLightFiltersVec.size();
        // The first child can use the parent's accumulator. Only subsequent
        // children must preserve an earlier result while running a subtree.
        if (const char* problem = nativeFilterLimits(depth, live, f, phaseGate)) return problem;
        const size_t parent = filters.size();
        filters.push_back(f);
        unsigned i = 0;
        for (const pbr::LightFilter* child : group->mLightFiltersVec) {
            const size_t start = filters.size();
            const std::string problem = add(child, light, depth + 1, live + (i != 0), filters, curves, phaseGate);
            if (!problem.empty()) return problem;
            filters[start].parent = parent + 1;
            if (i == 0) filters[start].flags |= native::LIGHTFILTER_FIRST;
            if (++i == f.children) filters[start].flags |= native::LIGHTFILTER_LAST;
        }
        return "";

    } else {
        return filter->getRdlLightFilter()->getSceneClass().getName();
    }
    filters.push_back(f);
    return "";
}

} // namespace rndr
} // namespace moonray
