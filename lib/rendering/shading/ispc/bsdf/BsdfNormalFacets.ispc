// SPDX-License-Identifier: Apache-2.0

/// @file BsdfNormalFacets.ispc

#include "BsdfNormalFacets.isph"
#include "BsdfSlice.isph"

// The groove does its own shadowing
static inline void
innerSlice(const varying BsdfSlice &slice, const varying Vec3f &wo, varying BsdfSlice &view)
{
    BsdfSlice_init(&view, slice.mNg, wo, slice.mFlags, true, slice.mEntering, SHADOW_TERMINATOR_FIX_OFF);
}

// Share of the light off the bumped side that leaves at once, and the share
// that leaves after one bounce off the upright side
static void
escaping(const varying BsdfLobe * uniform bumped, const varying NormalFacets &facets,
         const varying BsdfSlice &view, varying float &direct, varying float &twice)
{
    float all = 0.f;
    direct = 0.f;
    twice = 0.f;
    for (uniform int i = 0; i < 8; ++i) {
        const uniform float turn = ((i & 1) << 2 | (i & 2) | (i & 4) >> 2) * 0.125f + 0.0625f;
        Vec3f wi;
        float pdf = 0.f;
        const Color f = BsdfLobe_sample(bumped, view, (i + 0.5f) * 0.125f, turn, wi, pdf);
        if (pdf > 0.f) {
            const float w = (f.r + f.g + f.b) / pdf;
            const float leave = bumpEscape(facets, wi);
            all += w;
            direct += w * leave;
            twice += w * (1.f - leave) * uprightEscape(facets, mirrorUpright(facets, wi));
        }
    }
    const float scale = all > 0.f ? 1.f / all : 0.f;
    direct *= scale;
    twice *= scale;
}

static varying Color
NormalFacetsBsdfLobe_eval(const varying BsdfLobe * uniform lobe,
                          const varying BsdfSlice &slice,
                          const Vec3f &wi,
                          varying float * uniform pdf)
{
    const varying NormalFacetsBsdfLobe * uniform me = (const varying NormalFacetsBsdfLobe * uniform) lobe;
    const NormalFacets facets = me->mFacets;

    float bentPdf = 0.f;
    const Color result = BsdfLobe_eval(me->mBent, slice, wi, &bentPdf) * me->mRest;
    float density = me->mPick[3] * bentPdf;

    // Nothing escapes below the surface, but samples may still land there
    Color grooved = Color_ctor(0.f);
    if (me->mPick[3] < 1.f) {
        const Vec3f mirrored = mirrorUpright(facets, wi);
        const float leave = bumpEscape(facets, wi);
        BsdfSlice view;
        if (me->mSeen > 0.f) {
            innerSlice(slice, slice.mWo, view);
            float p = 0.f;
            Color f = BsdfLobe_eval(me->mBumped, view, wi, &p);
            grooved = grooved + f * (me->mSeen * leave);
            density += me->mPick[0] * p;
            p = 0.f;
            f = BsdfLobe_eval(me->mBumped, view, mirrored, &p);
            grooved = grooved + f * (me->mSeen * (1.f - bumpEscape(facets, mirrored)) * uprightEscape(facets, wi));
            density += me->mPick[1] * p;
        }
        if (me->mSeen < 1.f) {
            innerSlice(slice, mirrorUpright(facets, slice.mWo), view);
            float p = 0.f;
            const Color f = BsdfLobe_eval(me->mBumped, view, wi, &p);
            grooved = grooved + f * ((1.f - me->mSeen) * leave);
            density += me->mPick[2] * p;
        }
        if (!slice.mIncludeCosineTerm) {
            grooved = grooved * (1.f / max(dot(wi, facets.mSurface), sEpsilon));
        }
    }
    if (pdf != NULL) *pdf = density;
    return (result + grooved) * lobe->mScale;
}

static varying Color
NormalFacetsBsdfLobe_sample(const varying BsdfLobe * uniform lobe,
                            const varying BsdfSlice &slice,
                            varying float r1, varying float r2,
                            varying Vec3f &wi, varying float &pdf)
{
    const varying NormalFacetsBsdfLobe * uniform me = (const varying NormalFacetsBsdfLobe * uniform) lobe;
    const NormalFacets facets = me->mFacets;

    int path = 3;
    float pick = me->mPick[3];
    bool found = false;
    for (uniform int i = 0; i < 3; ++i) {
        if (!found) {
            if (r1 < me->mPick[i]) {
                path = i;
                pick = me->mPick[i];
                found = true;
            } else {
                r1 -= me->mPick[i];
            }
        }
    }
    r1 = min(r1 / pick, sOneMinusEpsilon);
    wi = Vec3f_ctor(0.f);
    pdf = 0.f;
    float drawn = 0.f;
    if (path == 3) {
        BsdfLobe_sample(me->mBent, slice, r1, r2, wi, drawn);
    } else {
        const Vec3f wo = slice.mWo;
        Vec3f from = wo;
        if (path == 2) from = mirrorUpright(facets, wo);
        BsdfSlice view;
        innerSlice(slice, from, view);
        BsdfLobe_sample(me->mBumped, view, r1, r2, wi, drawn);
        if (path == 1) wi = mirrorUpright(facets, wi);
    }
    if (!(drawn > 0.f)) return Color_ctor(0.f);
    return NormalFacetsBsdfLobe_eval(lobe, slice, wi, &pdf);
}

static varying Color
NormalFacetsBsdfLobe_albedo(const varying BsdfLobe * uniform lobe, const varying BsdfSlice &slice)
{
    const varying NormalFacetsBsdfLobe * uniform me = (const varying NormalFacetsBsdfLobe * uniform) lobe;
    return BsdfLobe_albedo(me->mBent, slice) * lobe->mScale;
}

static void
NormalFacetsBsdfLobe_differentials(const varying BsdfLobe * uniform lobe,
                                   const varying Vec3f &wo, const varying Vec3f &wi,
                                   varying float r1, varying float r2,
                                   const varying Vec3f &dNdx, const varying Vec3f &dNdy,
                                   varying Vec3f &dDdx, varying Vec3f &dDdy)
{
    const varying NormalFacetsBsdfLobe * uniform me = (const varying NormalFacetsBsdfLobe * uniform) lobe;
    BsdfLobe_differentials(me->mBent, wo, wi, r1, r2, dNdx, dNdy, dDdx, dDdy);
}

static uniform bool
NormalFacetsBsdfLobe_getProperty(const varying BsdfLobe * uniform lobe,
                                 uniform BsdfLobeProperty property,
                                 varying float * uniform dest)
{
    const varying NormalFacetsBsdfLobe * uniform me = (const varying NormalFacetsBsdfLobe * uniform) lobe;
    return BsdfLobe_getProperty(me->mBent, property, dest);
}

static void
NormalFacetsBsdfLobe_show(const varying BsdfLobe * const uniform lobe, const uniform uint8_t ntab)
{
    const varying NormalFacetsBsdfLobe * uniform me = (const varying NormalFacetsBsdfLobe * uniform) lobe;
    BsdfUtil_indent(ntab);   print("[NormalFacetsBsdfLobe] mask: %\n", lobe->mMask);
    BsdfLobe_show(me->mBent, ntab+1);
    BsdfLobe_show(me->mBumped, ntab+1);
}

void
NormalFacetsBsdfLobe_init(varying NormalFacetsBsdfLobe * uniform lobe,
                          const varying BsdfLobe * uniform bent,
                          const varying BsdfLobe * uniform bumped,
                          const varying NormalFacets &facets,
                          const varying bool usable,
                          const varying BsdfSlice &view)
{
    BsdfLobe_init((varying BsdfLobe * uniform) lobe,
                  /* name = */ BSDF_LOBE_NORMAL_FACETS,
                  /* type = */ (uniform BsdfLobeType) bent->mType,
                  /* differentialFlags = */ (uniform BsdfLobeDifferentialFlags) bent->mDifferentialFlags,
                  /* isSpherical = */ (uniform bool) bent->mIsSpherical,
                  /* propertyFlags = */ bent->mPropertyFlags,
                  /* evalFn = */ NormalFacetsBsdfLobe_eval,
                  /* sampleFn = */ NormalFacetsBsdfLobe_sample,
                  /* albedoFn = */ NormalFacetsBsdfLobe_albedo,
                  /* differentialsFn = */ NormalFacetsBsdfLobe_differentials,
                  /* getPropertyFn = */ NormalFacetsBsdfLobe_getProperty,
                  /* showFn = */ NormalFacetsBsdfLobe_show);
    lobe->mBent = bent;
    lobe->mBumped = bumped;
    lobe->mFacets = facets;
    lobe->mSeen = 1.f;
    lobe->mRest = 1.f;
    for (uniform int i = 0; i < 3; ++i) lobe->mPick[i] = 0.f;
    lobe->mPick[3] = 1.f;

    if (usable) {
        const float seen = bumpVisible(facets, view.mWo);
        float direct = 0.f, twice = 0.f, turned = 0.f, unused = 0.f;
        BsdfSlice inside;
        if (seen > 0.f) {
            innerSlice(view, view.mWo, inside);
            escaping(bumped, facets, inside, direct, twice);
        }
        const Vec3f mirrored = mirrorUpright(facets, view.mWo);
        if (seen < 1.f && dot(mirrored, facets.mBump) > 0.f) {
            innerSlice(view, mirrored, inside);
            escaping(bumped, facets, inside, turned, unused);
        }
        const float a = seen * direct, b = seen * twice, c = (1.f - seen) * turned;
        const float rest = max(1.f - a - b - c, 0.f);

        // The shares come from a few directions, so none may be ruled out
        float pick[4];
        pick[0] = seen > 0.f ? a + 0.06f : 0.f;
        pick[1] = seen > 0.f ? b + 0.06f : 0.f;
        pick[2] = seen < 1.f ? c + 0.06f : 0.f;
        pick[3] = rest + 0.06f;
        const float total = pick[0] + pick[1] + pick[2] + pick[3];
        for (uniform int i = 0; i < 4; ++i) lobe->mPick[i] = pick[i] / total;
        lobe->mSeen = seen;
        lobe->mRest = rest;
    }
}
