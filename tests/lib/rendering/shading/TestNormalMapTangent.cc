// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#include "TestNormalMapTangent.h"

#include <moonray/rendering/shading/AttributeTable.h>
#include <moonray/rendering/shading/Intersection.h>
#include <moonray/rendering/shading/State.h>
#include <scene_rdl2/common/math/ReferenceFrame.h>
#include <scene_rdl2/render/util/Arena.h>

CPPUNIT_TEST_SUITE_REGISTRATION(moonray::shading::TestNormalMapTangent);

namespace moonray {
namespace shading {

using namespace scene_rdl2::math;

namespace {

// Normal of a bump with slopes along s and t, as the shaders read it from a map
Vec3f
bump(const Intersection& isect, float slopeS, float slopeT)
{
    const State state(&isect);
    float side;
    const Vec3f tangent = state.getNormalMapTangent(side);
    const ReferenceFrame frame(state.getN(), tangent);
    return normalize(frame.localToGlobal(Vec3f(-slopeS, -slopeT * side, 1.f)));
}

void
check(const Vec3f& expected, const Vec3f& result)
{
    CPPUNIT_ASSERT(length(expected - result) < 1.e-5f);
}

} // anonymous namespace

void
TestNormalMapTangent::testTextureSides()
{
    const Vec3f N(0.f, 0.f, 1.f);
    // The texture runs along either direction of x and y, on a surface facing up or down
    for (const float s : {1.f, -1.f}) for (const float t : {1.f, -1.f}) for (const float n : {1.f, -1.f}) {
        Intersection isect;
        isect.setDifferentialGeometry(n * N, n * N, Vec2f(0.f, 0.f), Vec3f(2.f * s, 0.f, 0.f),
                                      Vec3f(0.f, 3.f * t, 0.f), true);
        isect.setIsEntering(true);
        check(normalize(Vec3f(-.3f * s, -.2f * t, n)), bump(isect, .3f, .2f));

        // The back side keeps the tangent and turns the bitangent
        isect.setN(-n * N);
        isect.setIsEntering(false);
        check(normalize(Vec3f(-.3f * s, .2f * t, -n)), bump(isect, .3f, .2f));
    }
}

void
TestNormalMapTangent::testAuthored()
{
    StandardAttributes::init();
    AttributeKeySet optional;
    optional.insert(StandardAttributes::sTangents);
    optional.insert(StandardAttributes::sBinormals);
    const AttributeTable table(AttributeKeySet(), optional);
    scene_rdl2::util::Ref<scene_rdl2::alloc::ArenaBlockPool> pool =
        scene_rdl2::util::alignedMallocCtorArgs<scene_rdl2::alloc::ArenaBlockPool>(CACHE_LINE_SIZE);
    scene_rdl2::alloc::Arena arena;
    arena.init(pool.get());

    const Vec3f N(0.f, 0.f, 1.f), dPds(1.f, 0.f, 0.f), dPdt(0.f, 1.f, 0.f), turned(.6f, .8f, .5f);
    const auto make = [&](const Vec3f& t) {
        Intersection isect;
        isect.setTable(&arena, &table);
        isect.setDifferentialGeometry(N, N, Vec2f(0.f, 0.f), dPds, t, true);
        isect.setIsEntering(true);
        return isect;
    };

    // The authored tangent is made perpendicular to the normal
    Intersection isect = make(dPdt);
    isect.setAttribute(StandardAttributes::sTangents, turned);
    check(normalize(Vec3f(-.3f * .6f + .2f * .8f, -.3f * .8f - .2f * .6f, 1.f)), bump(isect, .3f, .2f));

    // The texture coordinates give the side, unless there is a binormal
    isect = make(-dPdt);
    isect.setAttribute(StandardAttributes::sTangents, dPds);
    check(normalize(Vec3f(-.3f, .2f, 1.f)), bump(isect, .3f, .2f));
    isect.setAttribute(StandardAttributes::sBinormals, dPdt);
    check(normalize(Vec3f(-.3f, -.2f, 1.f)), bump(isect, .3f, .2f));

    // Unusable tangents fall back to the texture coordinates
    for (const Vec3f& bad : {Vec3f(0.f), N}) {
        isect = make(dPdt);
        isect.setAttribute(StandardAttributes::sTangents, bad);
        check(normalize(Vec3f(-.3f, -.2f, 1.f)), bump(isect, .3f, .2f));
    }

    arena.cleanUp();
}

} // namespace shading
} // namespace moonray
