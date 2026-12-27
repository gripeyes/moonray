// Copyright 2023-2024 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

/// @file BsdfUnderClearcoat.ispc

#include "BsdfUnderClearcoat.isph"
#include <moonray/rendering/shading/bsdf/CoatEscape.h>
#include <moonray/rendering/shading/ispc/bsdf/BsdfSlice.isph>
#include <moonray/rendering/shading/ispc/Util.isph>

#include <scene_rdl2/common/platform/IspcUtil.isph>

// The functions below follow the C++ versions line by line.

// Light at a grazing angle is trapped, so the returns leave the coat steeper
static const uniform float sReturnCosine = 0.35f;

inline void
UnderClearcoatBsdfLobe_returnSlice(const varying UnderClearcoatBsdfLobe * uniform me,
                                   const varying BsdfSlice &slice,
                                   varying BsdfSlice &result)
{
    Vec3f wo = slice.mWo;
    const float cosine = dot(me->mN, wo);
    if (cosine < sReturnCosine) {
        const Vec3f along = wo - me->mN * cosine;
        wo = normalize(me->mN * sReturnCosine +
                       along * sqrt((1.0f - sReturnCosine * sReturnCosine) / dot(along, along)));
    }
    BsdfSlice_init(&result, slice.mNg, wo, slice.mFlags, slice.mIncludeCosineTerm,
                   slice.mEntering, BsdfSlice_getShadowTerminatorFix(&slice));
}

inline varying Color
UnderClearcoatBsdfLobe_returned(const varying UnderClearcoatBsdfLobe * uniform me,
                                const varying BsdfSlice &underSlice,
                                const float cosThetaWo,
                                varying float &probability)
{
    const CoatEscape escape = coatEscape(cosThetaWo, me->mUnderRoughness, 1.0f / me->mNeta);
    const Color albedo = BsdfLobe_albedo(me->mUnder, underSlice);
    // Each return crosses the coat twice, at 45 degrees on average.
    const Color again = albedo * computeTransmission(me->mThickness, me->mAttenuationColor,
                                                     me->mAttenuationWeight, 0.7071f, 0.7071f);
    const Color light = albedo * again * ((1.0f - escape.mFirst) * escape.mLater) /
                        max(sWhite - again * (1.0f - escape.mLater), Color_ctor(0.01f));
    const float late = luminance(light);
    const float all = late + luminance(albedo) * escape.mFirst;
    probability = all > 0.0f ? late / all : 0.0f;
    return light;
}

static varying Color
UnderClearcoatBsdfLobe_evalReturns(const varying UnderClearcoatBsdfLobe * uniform me,
                                   const varying BsdfSlice &slice,
                                   const Vec3f &wi,
                                   varying float * uniform pdf)
{
    Vec3f woPrime, wiPrime;
    float cosThetaWo, cosThetaWoPrime, cosThetaWi, cosThetaWiPrime;
    if (dot(me->mN, slice.mWo) <= sEpsilon || dot(me->mN, wi) <= sEpsilon) return sBlack;
    if (!computeRefractionDirection(me->mN, slice.mWo, me->mNeta, woPrime, cosThetaWo, cosThetaWoPrime)) return sBlack;
    if (!computeRefractionDirection(me->mN, wi, me->mNeta, wiPrime, cosThetaWi, cosThetaWiPrime)) return sBlack;
    BsdfSlice underSlice;
    BsdfSlice_init(&underSlice, slice.mNg, neg(woPrime), slice.mFlags, slice.mIncludeCosineTerm,
                   slice.mEntering, BsdfSlice_getShadowTerminatorFix(&slice));

    float probability;
    const Color late = UnderClearcoatBsdfLobe_returned(me, underSlice, cosThetaWo, probability);

    BsdfSlice lateSlice;
    UnderClearcoatBsdfLobe_returnSlice(me, slice, lateSlice);

    float underPdf = 0.0f, latePdf = 0.0f;
    const Color exit = sWhite - Fresnel_eval(me->mExitingFresnel, cosThetaWiPrime);
    const float jacobian = cosThetaWi / max(cosThetaWiPrime, 0.01f) * me->mNeta * me->mNeta;
    const Color result = BsdfLobe_eval(me->mUnder, underSlice, neg(wiPrime), &underPdf) * exit * jacobian +
                         BsdfLobe_eval(me->mReturns, lateSlice, wi, &latePdf) * late;
    if (pdf != nullptr) *pdf = lerp(underPdf * jacobian, latePdf, probability);
    return result * BsdfLobe_computeScaleAndFresnel((const varying BsdfLobe * uniform) me, cosThetaWo) *
           computeTransmission(me->mThickness, me->mAttenuationColor, me->mAttenuationWeight,
                               cosThetaWoPrime, cosThetaWiPrime);
}

static varying Color
UnderClearcoatBsdfLobe_sampleReturns(const varying UnderClearcoatBsdfLobe * uniform me,
                                     const varying BsdfSlice &slice,
                                     varying float r1, varying float r2,
                                     varying Vec3f &wi,
                                     varying float &pdf)
{
    pdf = 0.0f;
    Vec3f woPrime;
    float cosThetaWo, cosThetaWoPrime;
    if (dot(me->mN, slice.mWo) <= sEpsilon) return sBlack;
    if (!computeRefractionDirection(me->mN, slice.mWo, me->mNeta, woPrime, cosThetaWo, cosThetaWoPrime)) return sBlack;
    BsdfSlice underSlice;
    BsdfSlice_init(&underSlice, slice.mNg, neg(woPrime), slice.mFlags, slice.mIncludeCosineTerm,
                   slice.mEntering, BsdfSlice_getShadowTerminatorFix(&slice));

    float probability;
    UnderClearcoatBsdfLobe_returned(me, underSlice, cosThetaWo, probability);

    float drawn = 0.0f;
    if (r1 < probability) {
        BsdfSlice lateSlice;
        UnderClearcoatBsdfLobe_returnSlice(me, slice, lateSlice);
        BsdfLobe_sample(me->mReturns, lateSlice, r1 / probability, r2, wi, drawn);
        if (drawn <= 0.0f) return sBlack;
    } else {
        Vec3f wiPrime;
        float cosThetaWi, cosThetaWiPrime;
        BsdfLobe_sample(me->mUnder, underSlice, (r1 - probability) / (1.0f - probability), r2, wiPrime, drawn);
        // Light beyond the critical angle belongs to the returns.
        if (drawn <= 0.0f || dot(me->mN, wiPrime) <= sEpsilon) return sBlack;
        if (!computeRefractionDirection(me->mN, wiPrime, 1.0f / me->mNeta, wi, cosThetaWiPrime, cosThetaWi)) return sBlack;
        wi = normalize(neg(wi));
    }
    return UnderClearcoatBsdfLobe_evalReturns(me, slice, wi, &pdf);
}

/// @brief calls UnderBsdfLobe_eval and attenuates the result using transmission color
varying Color
UnderClearcoatBsdfLobe_eval(const varying BsdfLobe * uniform lobe,
                            const varying BsdfSlice &slice,
                            const Vec3f &wi,
                            varying float * uniform pdf)
{
    const varying UnderClearcoatBsdfLobe * uniform under =
        (const varying UnderClearcoatBsdfLobe * uniform) lobe;

    // Early Exit
    if (pdf != nullptr)
        *pdf = 0.0f;

    // We only want to apply the effects of the UnderBsdfLobe for
    // the lanes where isLaneActive(under->mUnderLobeMask) == true.
    // For the inactive lanes, many of the members (thickness, attenuationColor, etc)
    // are likely uninitialized.
    if (!isActive(under->mFresnel) ||
        !isLaneActive(under->mUnderLobeMask)) {
        // just evaluate under lobe
        return BsdfLobe_eval(under->mUnder, slice, wi, pdf);
    }

    if (isLaneActive(under->mReturnsMask)) {
        return UnderClearcoatBsdfLobe_evalReturns(under, slice, wi, pdf);
    }

    Vec3f woPrime;
    float cosThetaWo, cosThetaWoPrime;
    if (!computeRefractionDirection(under->mN,
                                    slice.mWo,
                                    under->mNeta,
                                    woPrime,
                                    cosThetaWo,
                                    cosThetaWoPrime))
    {
        // Total Outward Reflection
        return sBlack;
    }
    // Reverse refraction direction
    woPrime = neg(woPrime);
    BsdfSlice underSlice;
    BsdfSlice_init(&underSlice,
                   slice.mNg,
                   woPrime,
                   slice.mFlags,
                   slice.mIncludeCosineTerm,
                   slice.mEntering,
                   BsdfSlice_getShadowTerminatorFix(&slice));

    float cosThetaWi, cosThetaWiPrime;
    Vec3f wiPrime;
    if (!computeRefractionDirection(under->mN,
                                    wi,
                                    under->mNeta,
                                    wiPrime,
                                    cosThetaWi,
                                    cosThetaWiPrime))
    {
        // Total Outward Reflection
        return sBlack;
    }
    wiPrime = neg(wiPrime);

    float pdfPrime;
    // evaluate under lobe
    Color result = BsdfLobe_eval(under->mUnder,
                                 underSlice,
                                 wiPrime,
                                 &pdfPrime);

    // portion of light transmitted through air->clearcoat interface approximated using cosThetaWo
    result = result * BsdfLobe_computeScaleAndFresnel(lobe,
                                                      cosThetaWo);

    // Clearcoat Absorption
    const Color ct = computeTransmission(under->mThickness,
                                         under->mAttenuationColor,
                                         under->mAttenuationWeight,
                                         cosThetaWoPrime,
                                         cosThetaWiPrime);

    // At each bounce some portion of light escapes into the 'air', while the rest is reflected
    // inward. The portion that is reflected inward is attenuated by clearcoat absorption, and
    // then again reflected off the under lobe, and this process repeats. We use a geometric
    // series to approximate the result.
    // The series looks like:
    // Ti*UnderBSDF*ct*To + Ti*UnderBSDF*ct^2*Ro*AvgReflectanceUnderLobe*To + Ti*UnderBSDF*ct^3*Ro^2*AvgReflectanceUnderLobe^2*To + ...(so on)
    // This is equivalent to the following sum:
    // Ti*UnderBSDF*ct*To * 1/(1 - ct*Ro*AveReflectanceUnderLobe)
    const Color Fr = Fresnel_eval(under->mExitingFresnel, cosThetaWoPrime);
    const Color Ft = sWhite - Fr;
    const Color albedo = BsdfLobe_albedo(under->mUnder,
                                         underSlice);
    result = (result * ct * Ft) / max(sWhite - (ct * Fr * albedo), Color_ctor(0.01f));

    // Now we account for the change in variables because of bending rays.
    // For the derivation, please look in:
    // /work/gshad/moonshine/papers/ClearcoatChangeOfVariables.pdf
    float jacobian = abs(cosThetaWi) / max(abs(cosThetaWiPrime),0.01f);
    if (BsdfLobe_matchesFlag(under->mUnder,
                             BSDF_LOBE_TYPE_GLOSSY)) {
        jacobian *= under->mNeta*under->mNeta;
    }
    if (pdf != nullptr)
        *pdf = pdfPrime * jacobian;

    result = result * jacobian;

    return result;
}

/// @brief calls UnderBsdfLobe_sample and attenuates the result using transmission color
varying Color
UnderClearcoatBsdfLobe_sample(const varying BsdfLobe * uniform lobe,
                              const varying BsdfSlice &slice,
                              varying float r1, varying float r2,
                              varying Vec3f &wi,
                              varying float &pdf)
{
    const varying UnderClearcoatBsdfLobe * uniform under =
        (const varying UnderClearcoatBsdfLobe * uniform) lobe;

    pdf = 0.0f;

    // We only want to apply the effects of the UnderBsdfLobe for
    // the lanes where isLaneActive(under->mUnderLobeMask) == true.
    // For the inactive lanes, many of the members (thickness, attenuationColor, etc)
    // are likely uninitialized.
    if (!isActive(under->mFresnel) ||
        !isLaneActive(under->mUnderLobeMask)) {
        // just sample under lobe
        return BsdfLobe_sample(under->mUnder, slice, r1, r2, wi, pdf);
    }

    if (isLaneActive(under->mReturnsMask)) {
        return UnderClearcoatBsdfLobe_sampleReturns(under, slice, r1, r2, wi, pdf);
    }

    Vec3f woPrime;
    float cosThetaWo, cosThetaWoPrime;
    if (!computeRefractionDirection(under->mN,
                                    slice.mWo,
                                    under->mNeta,
                                    woPrime,
                                    cosThetaWo,
                                    cosThetaWoPrime))
    {
        // Total Outward Reflection
        return sBlack;
    }
    // Reverse refraction direction
    woPrime = neg(woPrime);
    BsdfSlice underSlice;
    BsdfSlice_init(&underSlice,
                   slice.mNg,
                   woPrime,
                   slice.mFlags,
                   slice.mIncludeCosineTerm,
                   slice.mEntering,
                   BsdfSlice_getShadowTerminatorFix(&slice));

    // sample the under lobe
    Vec3f wiPrime;
    float pdfPrime;
    Color result =  BsdfLobe_sample(under->mUnder,
                                    underSlice,
                                    r1, r2,
                                    wiPrime,
                                    pdfPrime);

    if (isZero(pdfPrime)) {
        return sBlack;
    }

    float cosThetaWi, cosThetaWiPrime;
    if (!computeRefractionDirection(under->mN,
                                    wiPrime,
                                    1.0f / under->mNeta,
                                    wi,
                                    cosThetaWiPrime,
                                    cosThetaWi))
    {
        // Total Internal Reflection
        if (under->mPassThroughTIRWhenSampling) {
            // Assume this ray bounces around inside the clearcoat interface
            // and eventually gets back out  in the same direction.
            // Pass the ray through
            wi = wiPrime;
            cosThetaWi = cosThetaWiPrime;
        }
        else {
            // Discard this sample
            return sBlack;
        }
    }
    else {
        // Reverse the refracted vector to point outward
        wi = neg(wi);
    }

    // portion of light transmitted through air->clearcoat interface approximated using cosThetaWo
    result = result * BsdfLobe_computeScaleAndFresnel(lobe,
                                                      cosThetaWo);

    // Clearcoat Absorption
    const Color ct = computeTransmission(under->mThickness,
                                         under->mAttenuationColor,
                                         under->mAttenuationWeight,
                                         cosThetaWoPrime,
                                         cosThetaWiPrime);

    // At each bounce some portion of light escapes into the 'air', while the rest is reflected
    // inward. The portion that is reflected inward is attenuated by clearcoat absorption, and
    // then again reflected off the under lobe, and this process repeats. We use a geometric
    // series to approximate the result.
    // The series looks like:
    // Ti*UnderBSDF*ct*To + Ti*UnderBSDF*ct^2*Ro*AvgReflectanceUnderLobe*To + Ti*UnderBSDF*ct^3*Ro^2*AvgReflectanceUnderLobe^2*To + ...(so on)
    // This is equivalent to the following sum:
    // Ti*UnderBSDF*ct*To * 1/(1 - ct*Ro*AveReflectanceUnderLobe)
    const Color Fr = Fresnel_eval(under->mExitingFresnel, cosThetaWoPrime);
    const Color Ft = sWhite - Fr;
    const Color albedo = BsdfLobe_albedo(under->mUnder,
                                         underSlice);
    result = (result * ct * Ft) / max(sWhite - (ct * Fr * albedo), Color_ctor(0.01f));

    // Now we account for the change in variables because of bending rays.
    // For the derivation, please look in:
    // /work/gshad/moonshine/papers/ClearcoatChangeOfVariables.pdf
    float jacobian = abs(cosThetaWi) / max(abs(cosThetaWiPrime),0.01f);
    if (BsdfLobe_matchesFlag(under->mUnder,
                             BSDF_LOBE_TYPE_GLOSSY)) {
        jacobian *= under->mNeta*under->mNeta;
    }
    pdf = pdfPrime * jacobian;

    result = result * jacobian;

    return result;
}

/// @brief albedo function
varying Color
UnderClearcoatBsdfLobe_albedo(const varying BsdfLobe * uniform lobe,
                     const varying BsdfSlice &slice)
{
    const varying UnderClearcoatBsdfLobe * uniform under =
        (const varying UnderClearcoatBsdfLobe * uniform) lobe;

    // We only want to apply the effects of the UnderBsdfLobe for
    // the lanes where isLaneActive(under->mUnderLobeMask) == true.
    // For the inactive lanes, many of the members (thickness, attenuationColor, etc)
    // are likely uninitialized.
    if (!isActive(under->mFresnel) ||
        !isLaneActive(under->mUnderLobeMask)) {
        // just forward call to the lobe we are wrapping
        return BsdfLobe_albedo(under->mUnder, slice);
    }

    // See eval() for info
    float cosThetaWo = (!BsdfLobe_getFresnel((varying BsdfLobe * uniform) lobe)  ?  1.0f  :
                        max(dot(under->mN, slice.mWo), 0.0f));

    // Forward to the under lobe and apply fresnel
    return BsdfLobe_computeScaleAndFresnel(lobe, cosThetaWo) *
           BsdfLobe_albedo(under->mUnder, slice);
}

/// @brief differentials function
void
UnderClearcoatBsdfLobe_differentials(const varying BsdfLobe * uniform lobe,
                            const varying Vec3f &wo,
                            const varying Vec3f &wi,
                            varying float r1, varying float r2,
                            const varying Vec3f &dNdx,
                            const varying Vec3f &dNdy,
                            varying Vec3f &dDdx, varying Vec3f &dDdy)
{
    const varying UnderClearcoatBsdfLobe * uniform under =
        (const varying UnderClearcoatBsdfLobe * uniform) lobe;

    // Forward to the under lobe
    BsdfLobe_differentials(under->mUnder, wo, wi, r1, r2, dNdx, dNdy, dDdx, dDdy);
}

/// @brief getAttribute function
uniform bool
UnderClearcoatBsdfLobe_getProperty(const varying BsdfLobe * uniform lobe,
                          uniform BsdfLobeProperty property,
                          varying float * uniform dest)
{
    const varying UnderClearcoatBsdfLobe * uniform under =
        (const varying UnderClearcoatBsdfLobe * uniform) lobe;

    // THINK: interesting question, handle PROPERTY_NORMAL ourselves?
    return BsdfLobe_getProperty(under->mUnder, property, dest);
}

#pragma ignore warning(all)
ISPC_UTIL_EXPORT_STRUCT_TO_HEADER(UnderClearcoatBsdfLobe);

