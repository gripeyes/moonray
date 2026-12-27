// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "Bsdf.h"
#include "BsdfSlice.h"
#include "NormalFacets.h"

namespace moonray {
namespace shading {

/// Wraps a glossy reflection lobe so a strong bump keeps its light and its
/// shape. See NormalFacets.h. mBent is the lobe around the bent normal, mBumped
/// the same lobe around the bump normal.
class NormalFacetsBsdfLobe : public BsdfLobe
{
public:
    NormalFacetsBsdfLobe(const BsdfLobe* bent, const BsdfLobe* bumped,
                         const NormalFacets& facets, const BsdfSlice& view) :
        BsdfLobe(bent->getType(), bent->getDifferentialFlags(),
                 bent->getIsSpherical(), bent->getPropertyFlags()),
        mBent(bent), mBumped(bumped), mFacets(facets)
    {
        const scene_rdl2::math::Vec3f& wo = view.getWo();
        const float seen = bumpVisible(facets, wo);
        float direct = 0.f, twice = 0.f, unused = 0.f;
        if (seen > 0.f) escaping(inner(view, wo), direct, twice);
        float turned = 0.f;
        const scene_rdl2::math::Vec3f mirrored = mirrorUpright(facets, wo);
        if (seen < 1.f && dot(mirrored, facets.mBump) > 0.f) {
            escaping(inner(view, mirrored), turned, unused);
        }
        mSeen = seen;
        const float a = seen * direct, b = seen * twice, c = (1.f - seen) * turned;
        mRest = scene_rdl2::math::max(1.f - a - b - c, 0.f);

        // The shares come from a few directions, so none may be ruled out
        float total = 0.f;
        mPick[0] = seen > 0.f ? a + 0.06f : 0.f;
        mPick[1] = seen > 0.f ? b + 0.06f : 0.f;
        mPick[2] = seen < 1.f ? c + 0.06f : 0.f;
        mPick[3] = mRest + 0.06f;
        for (float p : mPick) total += p;
        for (float& p : mPick) p /= total;
    }

    scene_rdl2::math::Color eval(const BsdfSlice& slice, const scene_rdl2::math::Vec3f& wi,
                                 float* pdf = nullptr) const override
    {
        using namespace scene_rdl2::math;
        float bentPdf = 0.f;
        Color result = mBent->eval(slice, wi, &bentPdf) * mRest;
        float density = mPick[3] * bentPdf;

        // Nothing escapes below the surface, but samples may still land there
        Color grooved = sBlack;
        const Vec3f& wo = slice.getWo();
        const float leave = bumpEscape(mFacets, wi);
        if (mSeen > 0.f) {
            const BsdfSlice view = inner(slice, wo);
            float p = 0.f;
            Color f = mBumped->eval(view, wi, &p);
            grooved += f * (mSeen * leave);
            density += mPick[0] * p;
            const Vec3f mirrored = mirrorUpright(mFacets, wi);
            p = 0.f;
            f = mBumped->eval(view, mirrored, &p);
            grooved += f * (mSeen * (1.f - bumpEscape(mFacets, mirrored)) * uprightEscape(mFacets, wi));
            density += mPick[1] * p;
        }
        if (mSeen < 1.f) {
            float p = 0.f;
            const Color f = mBumped->eval(inner(slice, mirrorUpright(mFacets, wo)), wi, &p);
            grooved += f * ((1.f - mSeen) * leave);
            density += mPick[2] * p;
        }
        if (!slice.getIncludeCosineTerm()) {
            grooved = grooved / max(dot(wi, mFacets.mSurface), sEpsilon);
        }
        if (pdf) *pdf = density;
        return (result + grooved) * getScale();
    }

    scene_rdl2::math::Color sample(const BsdfSlice& slice, float r1, float r2,
                                   scene_rdl2::math::Vec3f& wi, float& pdf) const override
    {
        using namespace scene_rdl2::math;
        int path = 0;
        while (path < 3 && r1 >= mPick[path]) r1 -= mPick[path++];
        r1 = min(r1 / mPick[path], sOneMinusEpsilon);
        wi = Vec3f(zero);
        pdf = 0.f;
        float drawn = 0.f;
        if (path == 3) {
            mBent->sample(slice, r1, r2, wi, drawn);
        } else {
            const Vec3f& wo = slice.getWo();
            mBumped->sample(inner(slice, path == 2 ? mirrorUpright(mFacets, wo) : wo), r1, r2, wi, drawn);
            if (path == 1) wi = mirrorUpright(mFacets, wi);
        }
        if (!(drawn > 0.f)) return sBlack;
        return eval(slice, wi, &pdf);
    }

    scene_rdl2::math::Color albedo(const BsdfSlice& slice) const override
    {
        return mBent->albedo(slice) * getScale();
    }

    void differentials(const scene_rdl2::math::Vec3f& wo, const scene_rdl2::math::Vec3f& wi,
                       float r1, float r2,
                       const scene_rdl2::math::Vec3f& dNdx, const scene_rdl2::math::Vec3f& dNdy,
                       scene_rdl2::math::Vec3f& dDdx, scene_rdl2::math::Vec3f& dDdy) const override
    {
        mBent->differentials(wo, wi, r1, r2, dNdx, dNdy, dDdx, dDdy);
    }

    bool getProperty(Property property, float* dest) const override
    {
        return mBent->getProperty(property, dest);
    }

    void show(std::ostream& os, const std::string& indent) const override
    {
        os << indent << "[NormalFacetsBsdfLobe]\n";
        mBent->show(os, indent + "    ");
        mBumped->show(os, indent + "    ");
    }

private:
    // The groove does its own shadowing
    static BsdfSlice inner(const BsdfSlice& slice, const scene_rdl2::math::Vec3f& wo)
    {
        return BsdfSlice(slice.getNg(), wo, true, slice.getEntering(),
                         ispc::SHADOW_TERMINATOR_FIX_OFF, slice.getFlags());
    }

    // Share of the light off the bumped side that leaves at once, and the share
    // that leaves after one bounce off the upright side
    void escaping(const BsdfSlice& view, float& direct, float& twice) const
    {
        float all = 0.f;
        direct = twice = 0.f;
        for (int i = 0; i < 8; ++i) {
            const float turn = ((i & 1) << 2 | (i & 2) | (i & 4) >> 2) * 0.125f + 0.0625f;
            scene_rdl2::math::Vec3f wi;
            float pdf = 0.f;
            const scene_rdl2::math::Color f = mBumped->sample(view, (i + 0.5f) * 0.125f, turn, wi, pdf);
            if (!(pdf > 0.f)) continue;
            const float w = (f.r + f.g + f.b) / pdf;
            const float leave = bumpEscape(mFacets, wi);
            all += w;
            direct += w * leave;
            twice += w * (1.f - leave) * uprightEscape(mFacets, mirrorUpright(mFacets, wi));
        }
        const float scale = all > 0.f ? 1.f / all : 0.f;
        direct *= scale;
        twice *= scale;
    }

    const BsdfLobe* mBent;
    const BsdfLobe* mBumped;
    NormalFacets mFacets;
    float mSeen;       // share of the bumped side in the view
    float mRest;       // left after two bounces
    float mPick[4];    // leaves at once, leaves off the upright side, enters off it, rest
};

} // namespace shading
} // namespace moonray
