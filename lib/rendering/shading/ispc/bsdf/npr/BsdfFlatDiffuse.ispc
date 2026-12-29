// Copyright 2023-2024 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

/// @file BsdfFlatDiffuse.ispc

#include <moonray/rendering/shading/bsdf/Eon.h>
#include <moonray/rendering/shading/ispc/bsdf/BsdfOrenNayar.isph>
#include "BsdfFlatDiffuse.isph"
#include <moonray/rendering/shading/ispc/bsdf/BsdfSlice.isph>
#include <moonray/rendering/shading/ispc/Util.isph>

#include <scene_rdl2/common/platform/IspcUtil.isph>

varying float
getOrenNayarFalloffIntensity(const varying Vec3f& n,
                             const varying Vec3f& v,
                             const varying Vec3f& l,
                             const varying float a,
                             const varying float b,
                             const varying float terminatorShift)
{
    // We are using the Fujii implementation or Oren-Nayar.
    // The PBRT implementation was also tested but resulted
    // in more energy loss.
    // https://mimosa-pudica.net/improved-oren-nayar.html
    // Note: For the flat diffuse lobe type we introduce an 
    // additional terminatorShift control that reshapes the n dot l
    // response
    const float nl = max(0.0f, cos(min(sHalfPi, dw_acos(clamp(dot(n, l), -1.0f, 1.0f)) * terminatorShift)));
    const float nv = max(dot(n, v), 0.0f);
    const float s = dot(l, v) - nl * nv;

    float t = 1.0f;
    if (s > 0.0f) {
        t = max(nl, nv) + sEpsilon;
    }

    return nl * (a + b * s/t);
}

// LayeredTransport.cc
extern "C" void layeredTransportEval(const uniform float * uniform table, uniform float io[]);
extern "C" void layeredTransportSample(const uniform float * uniform table, uniform float io[]);

static inline Vec3f
layerLocal(const varying FlatDiffuseBsdfLobe * uniform flat, const Vec3f& v)
{
    const ReferenceFrame& frame = flat->mOrenNayar.mFrame;
    return Vec3f_ctor(dot(frame.mX, v), dot(frame.mY, v), dot(getN(frame), v));
}

static inline Color
pigmentColor(const varying FlatDiffuseBsdfLobe * uniform flat, float mu, float z, bool integrated)
{
    const PigmentCoat& coat = flat->mCoat;
    const Color a = flat->mOrenNayar.mAlbedo;
    const CoatRay v = coatRay(coat.eta, mu), l = coatRay(coat.eta, z);
    return Color_ctor(pigmentResponse(coat.red, a.r, coat.coverage, v, l, integrated),
                      pigmentResponse(coat.green, a.g, coat.coverage, v, l, integrated),
                      pigmentResponse(coat.blue, a.b, coat.coverage, v, l, integrated));
}

void
FlatDiffuseBsdfLobe_setPorous(varying FlatDiffuseBsdfLobe * uniform lobe)
{
    lobe->mUseEon = false;
    lobe->mUsePorous = true;
    vmfInit(lobe->mPorous, lobe->mOrenNayar.mRoughness);
    lobe->mPorousR = vmfColor(lobe->mPorous, lobe->mOrenNayar.mAlbedo.r);
    lobe->mPorousG = vmfColor(lobe->mPorous, lobe->mOrenNayar.mAlbedo.g);
    lobe->mPorousB = vmfColor(lobe->mPorous, lobe->mOrenNayar.mAlbedo.b);
}

varying Color
FlatDiffuseBsdfLobe_eval(const varying BsdfLobe * uniform lobe,
                         const varying BsdfSlice &slice,
                         const Vec3f &wi,
                         varying float * uniform pdf)
{
    const varying FlatDiffuseBsdfLobe * uniform flatDiffuse =
        (const varying FlatDiffuseBsdfLobe * uniform) lobe;

    if (flatDiffuse->mLayerResponse != 0) {
        const Vec3f o = layerLocal(flatDiffuse, slice.mWo);
        const Vec3f d = layerLocal(flatDiffuse, wi);
        Color f = sBlack;
        float density = 0.f;
        if (o.z > 0.f && d.z > 0.f) {
            foreach_active (lane) {
                uniform float io[10];
                io[0] = extract(o.x, lane);
                io[1] = extract(o.y, lane);
                io[2] = extract(o.z, lane);
                io[3] = extract(d.x, lane);
                io[4] = extract(d.y, lane);
                io[5] = extract(d.z, lane);
                layeredTransportEval((const uniform float * uniform)extract(flatDiffuse->mLayerResponse, lane), io);
                f.r = insert(f.r, lane, io[6]);
                f.g = insert(f.g, lane, io[7]);
                f.b = insert(f.b, lane, io[8]);
                density = insert(density, lane, io[9]);
            }
        }
        if (pdf != NULL) *pdf = density;
        if (density <= 0.f) return sBlack;
        return f * lobe->mScale *
               BsdfSlice_computeShadowTerminatorFix(&slice, getN(flatDiffuse->mOrenNayar.mFrame), wi) *
               (slice.mIncludeCosineTerm ? 1.f : 1.f / d.z);
    }
    if (flatDiffuse->mCoat.eta > 0.f) {
        const Vec3f n = getN(flatDiffuse->mOrenNayar.mFrame);
        const float mu = dot(n, slice.mWo), z = dot(n, wi);
        if (pdf != NULL) *pdf = max(z, 0.f) * sOneOverPi;
        if (mu <= 0.f || z <= 0.f) return sBlack;
        return pigmentColor(flatDiffuse, mu, z, false) * BsdfLobe_computeScaleAndFresnel(lobe, mu) *
               BsdfSlice_computeShadowTerminatorFix(&slice, n, wi) * (slice.mIncludeCosineTerm ? z : 1.f) * sOneOverPi;
    }
    if (flatDiffuse->mUsePorous) {
        const Vec3f n = getN(flatDiffuse->mOrenNayar.mFrame);
        const float mu = dot(n, slice.mWo), z = dot(n, wi);
        if (pdf != NULL) *pdf = vmfPdf(flatDiffuse->mPorous, z);
        if (mu <= 0.f || z <= 0.f) return sBlack;
        const VmfValue v = vmfEval(flatDiffuse->mPorous, vmfSide(flatDiffuse->mPorous, mu),
                                   vmfSide(flatDiffuse->mPorous, z), dot(slice.mWo - mu * n, wi - z * n));
        const Color f = Color_ctor(vmfTint(v, flatDiffuse->mPorousR), vmfTint(v, flatDiffuse->mPorousG),
                                   vmfTint(v, flatDiffuse->mPorousB));
        return f * BsdfLobe_computeScaleAndFresnel(lobe, mu) *
               BsdfSlice_computeShadowTerminatorFix(&slice, n, wi) * (slice.mIncludeCosineTerm ? z : 1.f);
    }
    if (flatDiffuse->mUseEon) {
        const Vec3f n = getN(flatDiffuse->mOrenNayar.mFrame);
        const float mu = dot(n, slice.mWo), z = dot(n, wi);
        const float t = dot(slice.mWo - mu * n, wi - z * n);
        const float r = flatDiffuse->mOrenNayar.mRoughness;
        const Color a = flatDiffuse->mOrenNayar.mAlbedo;
        if (pdf != NULL) {
            const Vec3f side = cross(n, slice.mWo);
            const Vec3f x = dot(side, side) > 1.e-12f ? normalize(cross(side, n)) : flatDiffuse->mOrenNayar.mFrame.mX;
            *pdf = eonPdf(mu, z, dot(wi, x), r);
        }
        if (mu <= 0.f || z <= 0.f) return sBlack;
        const EonResponse response = eonEval(mu, z, t, r);
        const Color f = Color_ctor(eonTint(response, a.r), eonTint(response, a.g), eonTint(response, a.b));
        return f * BsdfLobe_computeScaleAndFresnel(lobe, mu) *
               BsdfSlice_computeShadowTerminatorFix(&slice, n, wi) * (slice.mIncludeCosineTerm ? z : 1.f);
    }

    // When flatness approaches 1.0 it tends to produce an extremely harsh terminator,
    // which can lead to polygonal artifacts where self-shadowing occurs.  This remapping
    // attempts to apply a targeted softening effect at the terminator - similar to the
    // "shadow terminator fix" that we used to soften bump mapping

    // Calculate the flatness falloff off by remapping
    // the angle between the light and the normal.
    // Desmos expression:
    // https://www.desmos.com/calculator/z1iufecqmf
    const float terminatorShift = flatDiffuse->mTerminatorShift + 1.0f;
    const float theta = min(sHalfPi, terminatorShift *
                        dw_acos(clamp(dot(getN(flatDiffuse->mOrenNayar.mFrame), wi), -1.0f, 1.0f)));
    const float a = 1.0f - flatDiffuse->mFlatnessFalloff;
    // The power of "a" controls the linearity of the falloff parameter.
    // Raising to the power of 4 slightly biases the control towards
    // the low end giving more control over a low falloff value.  The
    // constant 100.0 controls how sharply the falloff occurs when the
    // parameter is set to 1.0.
    const float b = 1.0f + a * a * a * a * 100.0f;
    const float c = sHalfPi / b;
    const float d = c - sHalfPi;
    const float t = (theta > sHalfPi - c) ? cos((theta + d) * b) : 1.0f;
    const float flatness = flatDiffuse->mFlatness * t;
    const Vec3f flatN = normalize(lerp(getN(flatDiffuse->mOrenNayar.mFrame), wi, flatness));

    const float cosThetaWi = getOrenNayarFalloffIntensity(flatN,
                                                          slice.mWo, wi,
                                                          flatDiffuse->mOrenNayar.mA,
                                                          flatDiffuse->mOrenNayar.mB,
                                                          terminatorShift);
    if (pdf != NULL) {
        *pdf = cosThetaWi * sOneOverPi;
    }

    // Note: we assume this lobe has been setup with a OneMinus*Fresnel
    // as we want to use 1 - specular_fresnel. Also notice we use
    // cosThetaWo to evaluate the fresnel term, as an approximation of what
    // hDotWi would be for the specular lobe.
    float cosThetaWo = 1.0f;
    if (isActive(BsdfLobe_getFresnel(lobe))) {
        const Vec3f N = (BsdfLobe_matchesFlag(lobe, BSDF_LOBE_TYPE_REFLECTION)) ?  flatN : neg(flatN);
        cosThetaWo = max(dot(N, slice.mWo), 0.0f);
    }

    // Soften hard shadow terminator due to shading normals
    const float Gs = (BsdfLobe_matchesFlag(lobe, BSDF_LOBE_TYPE_REFLECTION)) ?
                     BsdfSlice_computeShadowTerminatorFix(&slice, flatN, wi) :
                     1.0f;

    const Color result = flatDiffuse->mOrenNayar.mAlbedo * sOneOverPi * Gs *
           BsdfLobe_computeScaleAndFresnel(lobe, cosThetaWo) *
           (slice.mIncludeCosineTerm ? cosThetaWi : 1.0f);

    // This is an ad hoc factor that tries to minimize energy
    // loss while also minimizing the difference in brightness
    // compared with lambertian (i.e. flatnesss = 0).
    const float normalizationFactor = lerp(1.0f,
                                           0.75f,
                                           bias(flatDiffuse->mFlatness, 0.75f));

    return result * normalizationFactor;
}

varying Color
FlatDiffuseBsdfLobe_sample(const varying BsdfLobe * uniform lobe,
                           const varying BsdfSlice &slice,
                           varying float r1, varying float r2,
                           varying Vec3f &wi, varying float &pdf)
{
    const varying FlatDiffuseBsdfLobe * uniform flatDiffuse =
        (const varying FlatDiffuseBsdfLobe * uniform) lobe;

    if (flatDiffuse->mLayerResponse != 0) {
        const Vec3f o = layerLocal(flatDiffuse, slice.mWo);
        Vec3f local = Vec3f_ctor(0.f, 0.f, -1.f);
        foreach_active (lane) {
            uniform float io[8];
            io[0] = extract(o.x, lane);
            io[1] = extract(o.y, lane);
            io[2] = extract(o.z, lane);
            io[3] = extract(r1, lane);
            io[4] = extract(r2, lane);
            layeredTransportSample((const uniform float * uniform)extract(flatDiffuse->mLayerResponse, lane), io);
            local.x = insert(local.x, lane, io[5]);
            local.y = insert(local.y, lane, io[6]);
            local.z = insert(local.z, lane, io[7]);
        }
        wi = normalize(localToGlobal(flatDiffuse->mOrenNayar.mFrame, local));
    } else if (flatDiffuse->mUsePorous) {
        Vec3f local;
        vmfSample(flatDiffuse->mPorous, r1, r2, local.x, local.y, local.z);
        wi = localToGlobal(flatDiffuse->mOrenNayar.mFrame, local);
    } else if (flatDiffuse->mUseEon) {
        const Vec3f n = getN(flatDiffuse->mOrenNayar.mFrame);
        const float mu = dot(n, slice.mWo);
        const Vec3f t = cross(n, slice.mWo);
        const Vec3f x = dot(t, t) > 1.e-12f ? normalize(cross(t, n)) : flatDiffuse->mOrenNayar.mFrame.mX;
        float u, v, w;
        eonSample(mu, flatDiffuse->mOrenNayar.mRoughness, r1, r2, u, v, w);
        wi = u * x + v * cross(n, x) + w * n;
    } else {
        wi = localToGlobal(flatDiffuse->mOrenNayar.mFrame, sampleLocalHemisphereCosine(r1, r2));
    }
    return FlatDiffuseBsdfLobe_eval(lobe, slice, wi, &pdf);
}

varying Color
FlatDiffuseBsdfLobe_albedo(const varying BsdfLobe * uniform lobe,
                           const varying BsdfSlice &slice)
{
    const varying FlatDiffuseBsdfLobe * uniform flat = (const varying FlatDiffuseBsdfLobe * uniform) lobe;
    if (flat->mCoat.eta > 0.f) {
        const float mu = dot(getN(flat->mOrenNayar.mFrame), slice.mWo);
        if (mu <= 0.f) return sBlack;
        return BsdfLobe_computeScaleAndFresnel(lobe, mu) * pigmentColor(flat, mu, mu, true);
    }
    if (flat->mUsePorous) {
        const float mu = dot(getN(flat->mOrenNayar.mFrame), slice.mWo);
        if (mu <= 0.f) return sBlack;
        const VmfSide side = vmfSide(flat->mPorous, mu);
        return BsdfLobe_computeScaleAndFresnel(lobe, mu) *
               Color_ctor(vmfReflectance(side, flat->mPorousR), vmfReflectance(side, flat->mPorousG),
                          vmfReflectance(side, flat->mPorousB));
    }
    if (flat->mUseEon) {
        const float mu = dot(getN(flat->mOrenNayar.mFrame), slice.mWo);
        if (mu <= 0.f) return sBlack;
        const EonResponse response = eonDirectional(mu, flat->mOrenNayar.mRoughness);
        const Color a = flat->mOrenNayar.mAlbedo;
        return BsdfLobe_computeScaleAndFresnel(lobe, mu) *
               Color_ctor(eonTint(response, a.r), eonTint(response, a.g), eonTint(response, a.b));
    }
    return OrenNayarBsdfLobe_albedo(lobe, slice);
}

void
FlatDiffuseBsdfLobe_differentials(const varying BsdfLobe * uniform lobe,
                                  const varying Vec3f &wo,
                                  const varying Vec3f &wi,
                                  varying float r1, varying float r2,
                                  const varying Vec3f &dNdx,
                                  const varying Vec3f &dNdy,
                                  varying Vec3f &dDdx, varying Vec3f &dDdy)
{
    OrenNayarBsdfLobe_differentials(lobe, wo, wi, r1, r2, dNdx, dNdy, dDdx, dDdy);
}

uniform bool
FlatDiffuseBsdfLobe_getProperty(const varying BsdfLobe * uniform lobe,
                                uniform BsdfLobeProperty property,
                                varying float * uniform dest)
{
    return OrenNayarBsdfLobe_getProperty(lobe, property, dest);
}

#pragma ignore warning(all)
ISPC_UTIL_EXPORT_STRUCT_TO_HEADER(FlatDiffuseBsdfLobe);

