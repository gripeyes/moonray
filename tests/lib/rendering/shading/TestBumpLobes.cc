// SPDX-License-Identifier: Apache-2.0

#include "TestBumpLobes.h"

#include <moonray/rendering/shading/bsdf/BsdfNormalFacets.h>
#include <moonray/rendering/shading/bsdf/BsdfSlice.h>
#include <moonray/rendering/shading/bsdf/cook_torrance/BsdfCookTorrance.h>

CPPUNIT_TEST_SUITE_REGISTRATION(moonray::shading::TestBumpLobes);

namespace moonray {
namespace shading {

using namespace scene_rdl2::math;

namespace {

const Vec3f sUp(0.f, 0.f, 1.f);

Vec3f
direction(float theta, float phi)
{
    return Vec3f(std::sin(theta) * std::cos(phi), std::sin(theta) * std::sin(phi), std::cos(theta));
}

DirectionalRoughness
filtered(const Vec3f& variance, float alpha)
{
    DirectionalRoughness roughness;
    filterRoughness(variance, Vec3f(1.f, 0.f, 0.f), Vec3f(0.f, 1.f, 0.f), sUp,
                    Vec3f(1.f, 0.f, 0.f), Vec3f(0.f, 1.f, 0.f), sUp, alpha, alpha, roughness);
    return roughness;
}

// Samples carry the energy that evaluation finds, with matching densities
void
checkSampling(const BsdfLobe& lobe, const Vec3f& wo)
{
    const BsdfSlice slice(sUp, wo, true, true, ispc::SHADOW_TERMINATOR_FIX_OFF);
    const int rows = 512;
    double energy = 0.0, density = 0.0;
    for (int i = 0; i < rows; ++i) for (int j = 0; j < 2 * rows; ++j) {
        const float z = -1.f + 2.f * (i + .5f) / rows;
        const Vec3f wi = direction(std::acos(z), sPi * (j + .5f) / rows);
        float pdf = 0.f;
        const Color f = lobe.eval(slice, wi, &pdf);
        CPPUNIT_ASSERT(std::isfinite(f.r) && f.r >= 0.f && std::isfinite(pdf) && pdf >= 0.f);
        energy += f.r;
        density += pdf;
    }
    energy *= 2.0 * sPi / (rows * rows);
    density *= 2.0 * sPi / (rows * rows);

    const int side = 400;
    double sampled = 0.0, valid = 0.0;
    for (int i = 0; i < side; ++i) for (int j = 0; j < side; ++j) {
        Vec3f wi;
        float pdf = 0.f, check = 0.f;
        const Color f = lobe.sample(slice, (i + .5f) / side, (j + .5f) / side, wi, pdf);
        if (pdf <= 0.f) continue;
        lobe.eval(slice, wi, &check);
        CPPUNIT_ASSERT_DOUBLES_EQUAL(1.0, check / pdf, 1.e-2);
        sampled += f.r / pdf;
        valid += 1.0;
    }
    CPPUNIT_ASSERT_DOUBLES_EQUAL(energy, sampled / (side * side), 1.e-2);
    CPPUNIT_ASSERT_DOUBLES_EQUAL(density, valid / (side * side), 1.e-2);
    CPPUNIT_ASSERT(energy <= 1.01);
}

} // anonymous namespace

void
TestBumpLobes::testNormalFacets()
{
    for (const float tilt : {.3f, .9f}) for (const float view : {0.f, .7f, 1.3f}) {
        const Vec3f bump = direction(tilt, 2.f), wo = direction(view, .4f);
        const BsdfSlice slice(sUp, wo, true, true, ispc::SHADOW_TERMINATOR_FIX_OFF);
        const GGXCookTorranceBsdfLobe upright(sUp, .5f), bumped(bump, .5f);
        NormalFacets facets;
        CPPUNIT_ASSERT(initNormalFacets(bump, sUp, wo, facets));
        checkSampling(NormalFacetsBsdfLobe(&upright, &bumped, facets, slice), wo);
    }
}

void
TestBumpLobes::testDirectional()
{
    const DirectionalRoughness brushed = filtered(Vec3f(.09f, .01f, 0.f), .25f);
    CPPUNIT_ASSERT_DOUBLES_EQUAL(std::sqrt(.25 * .25 + 2.0 * .09), max(brushed.mAlphaU, brushed.mAlphaV), 1.e-5);
    CPPUNIT_ASSERT_DOUBLES_EQUAL(std::sqrt(.25 * .25 + 2.0 * .01), min(brushed.mAlphaU, brushed.mAlphaV), 1.e-5);

    for (const auto model : {ispc::MICROFACET_DISTRIBUTION_BECKMANN, ispc::MICROFACET_DISTRIBUTION_GGX}) {
        for (const float view : {0.f, .7f, 1.2f}) {
            checkSampling(DirectionalCookTorranceBsdfLobe(model, sUp, brushed), direction(view, .4f));
        }
    }

    // Without bumps it is the round lobe
    const DirectionalCookTorranceBsdfLobe still(ispc::MICROFACET_DISTRIBUTION_GGX, sUp, filtered(Vec3f(0.f), .25f));
    const GGXCookTorranceBsdfLobe round(sUp, .5f);
    const BsdfSlice slice(sUp, direction(.7f, .4f), true, true, ispc::SHADOW_TERMINATOR_FIX_OFF);
    for (const float theta : {.2f, .7f, 1.2f}) for (const float phi : {.4f, 2.f, 3.5f}) {
        const Vec3f wi = direction(theta, phi);
        const float expected = round.eval(slice, wi).r;
        CPPUNIT_ASSERT_DOUBLES_EQUAL(expected, still.eval(slice, wi).r, 1.e-3 * (1.0 + expected));
    }
}

} // namespace shading
} // namespace moonray
