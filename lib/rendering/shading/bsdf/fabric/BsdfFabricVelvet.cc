// Copyright 2023-2024 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

///
/// @file FabricVelvetBsdfLobe.cc
/// $Id$
///

#include <moonray/rendering/shading/bsdf/LtcSheen.h>
#include "BsdfFabric.h"
#include "VelvetAlbedo.h"

#include <moonray/rendering/shading/ispc/bsdf/fabric/BsdfFabricVelvet_ispc_stubs.h>

namespace moonray {
namespace shading {

using namespace scene_rdl2::math;

//----------------------------------------------------------------------------
// Constructor / Destructor
FabricVelvetBsdfLobe::FabricVelvetBsdfLobe(const Vec3f &N,
                                           const float roughness,
                                           const Color& color) :
                                               BsdfLobe(Type(REFLECTION | GLOSSY),
                                                        DifferentialFlags(IGNORES_INCOMING_DIFFERENTIALS),
                                                        /* isSpherical = */ false,
                                                        PROPERTY_COLOR | PROPERTY_PBR_VALIDITY |
                                                        PROPERTY_NORMAL | PROPERTY_ROUGHNESS),
                                                        mFrame(N),
                                               mColor(color)
{

    mRoughness = clamp(roughness, 0.05f, 1.0f);

    mSpecularExponent = 1.0f / mRoughness;
    const float* nTable = reinterpret_cast<const float*>(ispc::BsdfFabricVelvet_normalizationTable());
    const int index = static_cast<int>(scene_rdl2::math::floor(mRoughness*ispc::VELVET_NORMALIZATION_TABLE_SIZE - 1));
    mNormalizationFactor = 1.0f / nTable[index];

    // Derive a directional differential scale that varies according to width
    mdDFactor = sdDFactorMin + mRoughness * sdDFactorSlope;
}

Color
FabricVelvetBsdfLobe::setMicroflake(bool threads, float roughness, float density,
                                    const Vec3f& tangent, const Vec3f& wo)
{
    const Vec3f n = mFrame.getN();
    const Vec3f t = tangent - n * dot(tangent, n);
    const float length2 = dot(t, t);
    if (length2 > 1.e-12f && length2 < 1.e12f) {
        mFrame = ReferenceFrame(n, normalize(t));
    }
    mUseMicroflake = true;
    mRoughness = clamp(roughness, 0.f, 1.f);
    microflakeInit(mFlake, threads, threads ? 1.f : 0.f, 0.f, threads ? 0.f : 1.f, mRoughness, density);

    Vec3f o = mFrame.globalToLocal(wo);
    o.z = max(o.z, 0.01f);
    o = normalize(o);
    mResponse = microflakeResponse(mFlake, threads, mRoughness, o.x, o.y, o.z);
    // One direction stands for the whole hemisphere on the way in.
    const MicroflakeResponse average = microflakeResponse(mFlake, threads, mRoughness, 0.5774f, 0.5774f, 0.5774f);

    const float white = max(mColor.r, max(mColor.g, mColor.b));
    const float total = microflakeReflectance(mResponse, white);
    mPick = total > 0.f ? clamp(white * mResponse.single / total, 0.1f, 1.f) : 1.f;
    return Color(microflakeBelow(mResponse, average, mColor.r),
                 microflakeBelow(mResponse, average, mColor.g),
                 microflakeBelow(mResponse, average, mColor.b));
}

Color
FabricVelvetBsdfLobe::eval(const BsdfSlice &slice,
                           const Vec3f &wi,
                           float *pdf) const
{
    if (pdf != NULL) {
        *pdf = 0.0f;
    }

    const Vec3f N = mFrame.getN();

    const float cosThetaWi = scene_rdl2::math::dot(N, wi);
    if (cosThetaWi <= scene_rdl2::math::sEpsilon) return scene_rdl2::math::sBlack;

    const float cosThetaWo = scene_rdl2::math::dot(N, slice.getWo());
    if (cosThetaWo <= sEpsilon) return scene_rdl2::math::sBlack;

    if (mUseMicroflake) {
        const Vec3f o = mFrame.globalToLocal(slice.getWo());
        const Vec3f i = mFrame.globalToLocal(wi);
        float density;
        const float f = microflakeEval(mFlake, o.x, o.y, o.z, i.x, i.y, i.z, density);
        if (pdf) *pdf = mPick * density + (1.f - mPick) * cosThetaWi * sOneOverPi;
        const Color multiple(microflakeMultiple(mResponse, mColor.r),
                             microflakeMultiple(mResponse, mColor.g),
                             microflakeMultiple(mResponse, mColor.b));
        return computeScaleAndFresnel(cosThetaWo) * (mColor * f + multiple * sOneOverPi) *
               (slice.getIncludeCosineTerm() ? cosThetaWi : 1.f);
    }

    if (mUseLtc) {
        const Vec3f t = cross(N, slice.getWo());
        const Vec3f x = dot(t, t) > 1.e-12f ? normalize(cross(t, N)) : mFrame.getX();
        float density;
        const float f = ltcEval(cosThetaWo, cosThetaWi, dot(x, wi), mRoughness, density);
        if (pdf) *pdf = density;
        return computeScaleAndFresnel(cosThetaWo) * mColor * f *
               (slice.getIncludeCosineTerm() ? cosThetaWi : 1.f);
    }

    Vec3f H;
    if (!computeNormalizedHalfVector(slice.getWo(), wi, H)) {
        return sBlack;
    }

    // This is the Velvet BRDF for grazing angle highlights
    // BRDF = sin(N, H)^exponent
    const float cosNDotH = clamp(scene_rdl2::math::dot(N, H), -.99f, .99f);
    const float sinSquared = (1.0f - cosNDotH*cosNDotH);
    const float sinNDotH   = scene_rdl2::math::sqrt(sinSquared);

    float velvetFactor = mNormalizationFactor * scene_rdl2::math::pow(sinNDotH, mSpecularExponent);

    // MOONSHINE-921
    // Add an extra cosineThetaWi term to soften the shadow terminator
    // Note - this breaks bidirectionality but artists prefer this look.
    velvetFactor *= cosThetaWi;

    if (pdf != NULL) {
        *pdf = cosThetaWi * scene_rdl2::math::sOneOverPi;
    }

    const Color f = computeScaleAndFresnel(cosThetaWo) *
                    velvetFactor * mColor *
                    (slice.getIncludeCosineTerm() ? cosThetaWi : 1.0f);

    return f;
}

Color
FabricVelvetBsdfLobe::sample(const BsdfSlice &slice,
                       float r1, float r2,
                       Vec3f &wi,
                       float &pdf) const
{
    if (mUseMicroflake) {
        if (r1 < mPick) {
            const Vec3f o = mFrame.globalToLocal(slice.getWo());
            Vec3f i;
            microflakeSample(mFlake, o.x, o.y, o.z, r1 / mPick, r2, i.x, i.y, i.z);
            wi = mFrame.localToGlobal(i);
        } else {
            wi = mFrame.localToGlobal(sampleLocalHemisphereCosine((r1 - mPick) / (1.f - mPick), r2));
        }
        return eval(slice, wi, &pdf);
    }

    // cosine-weighted hemisphere sampling
    if (mUseLtc) {
        const Vec3f& n = mFrame.getN();
        const float mu = dot(n, slice.getWo());
        const Vec3f t = cross(n, slice.getWo());
        const Vec3f x = dot(t, t) > 1.e-12f ? normalize(cross(t, n)) : mFrame.getX();
        float u, v, w;
        ltcSample(mu, mRoughness, r1, r2, u, v, w);
        wi = u * x + v * cross(n, x) + w * n;
        return eval(slice, wi, &pdf);
    }
    wi = mFrame.localToGlobal(sampleLocalHemisphereCosine(r1, r2));
    return eval(slice, wi, &pdf);
}

//----------------------------------------------------------------------------
Color
FabricVelvetBsdfLobe::albedo(const BsdfSlice &slice) const
{
    float cosThetaWo = scene_rdl2::math::max(dot(mFrame.getN(), slice.getWo()), 0.0f);
    if (mUseMicroflake) {
        return computeScaleAndFresnel(cosThetaWo) * Color(microflakeReflectance(mResponse, mColor.r),
                                                          microflakeReflectance(mResponse, mColor.g),
                                                          microflakeReflectance(mResponse, mColor.b));
    }
    return (computeScaleAndFresnel(cosThetaWo) * mColor *
            (mUseLtc ? ltcAlbedo(cosThetaWo, mRoughness) : VelvetAlbedo::at(cosThetaWo, mRoughness)));
}

// no surface curvature required (similar to the hair lobe derivatives)
void
FabricVelvetBsdfLobe::differentials(const Vec3f &wo, const Vec3f &wi,
                                    float r1, float r2,
                                    const Vec3f &dNdx, const Vec3f &dNdy,
                                    Vec3f &dDdx, Vec3f &dDdy) const
{
    // It's complex to capture the full derivative. Instead we use the
    // derivative of a mirror reflection about the H vector, and scale the
    // length of the directional derivative proportionally with roughness.
    Vec3f H;
    if (!computeNormalizedHalfVector(wo, wi, H)) {
        H = mFrame.getN();
    }
    computeReflectionDirectionDifferentialNoCurvature(wo, wi, H, dDdx, dDdy);

    dDdx *= mdDFactor;
    dDdy *= mdDFactor;
}


} // namespace shading
} // namespace moonray

