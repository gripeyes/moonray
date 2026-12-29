// Copyright 2023-2024 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0


#include "AreaShaping.hh"
#include "Light.isph"
#include "IesSampling.hh"
#include "SphericalRectangle.hh"
#include <moonray/rendering/pbr/core/RayState.isph>
#include <moonray/rendering/pbr/core/Util.isph>

#include <scene_rdl2/common/math/ispc/asA.isph>
#include <scene_rdl2/common/platform/IspcUtil.isph>


//----------------------------------------------------------------------------

ISPC_UTIL_EXPORT_UNIFORM_STRUCT_TO_HEADER(RectLight);

export uniform uint32_t
RectLight_hudValidation(uniform bool verbose)
{
    RECT_LIGHT_VALIDATION;
}


//----------------------------------------------------------------------------

static void
RectLight_computeCorners(const uniform RectLight * uniform light,
                         varying Vec3f * uniform corners, varying float time)
{
    const uniform LocalParamLight * uniform lpl = (const uniform LocalParamLight * uniform) light;

    corners[0] = LocalParamLight_xformPointLocal2Render(lpl, (varying Vec3f) Vec3f_ctor(light->mHalfWidth,  light->mHalfHeight, 0.f), time);
    corners[1] = LocalParamLight_xformPointLocal2Render(lpl, (varying Vec3f) Vec3f_ctor(light->mHalfWidth, -light->mHalfHeight, 0.f), time);
    corners[2] = LocalParamLight_xformPointLocal2Render(lpl, (varying Vec3f) Vec3f_ctor(-light->mHalfWidth, light->mHalfHeight, 0.f), time);
    corners[3] = LocalParamLight_xformPointLocal2Render(lpl, (varying Vec3f) Vec3f_ctor(-light->mHalfWidth, -light->mHalfHeight, 0.f), time);
}

//----------------------------------------------------------------------------

static varying float
planeDistance(const uniform RectLight * uniform light,
              const varying Vec3f &p, varying float time)
{
    const uniform Light * uniform li = (const uniform Light * uniform) light;
    Plane renderPlane;
    if (light->mMb) {
        Plane_init(&renderPlane, Light_getPosition(li, time), Light_getDirection(li, time));
    } else {
        renderPlane = light->mRenderPlane;
    }

    float distance = Plane_getDistance(&renderPlane, p);
    if (light->mSidedness == LIGHT_SIDEDNESS_REVERSE) {
        distance = -distance;
    } else if (light->mSidedness == LIGHT_SIDEDNESS_2_SIDED) {
        distance = abs(distance);
    }

    return distance;
}

// Get region of overlap between RectLight and square region of influence.
// The square is centered at localP and has a side length 2 * localLength. 
// We want to get the center of the rectangular bound and its width and height.
// Returns true if the region overlaps with the light.
bool
RectLight_getOverlapBounds(const uniform RectLight * uniform light, const varying Vec2f& localP, 
        varying float localLength, varying Vec2f& center, varying float& width, varying float& height)
{
    float minX = max(localP.x - localLength, -light->mHalfWidth);
    float maxX = min(localP.x + localLength, light->mHalfWidth);
    float minY = max(localP.y - localLength, -light->mHalfHeight);
    float maxY = min(localP.y + localLength, light->mHalfHeight);

    if (maxX <= minX || maxY <= minY) {
        // region does not overlap with RectLight
        return false;
    }

    center.x = 0.5f * (maxX + minX);
    center.y = 0.5f * (maxY + minY);
    width = maxX - minX;
    height = maxY - minY;

    return true;
}

// Helper function called by both RectLight and PortalLight.
// TODO: rewrite this; it isn't great. We don't need to compute 4 separate distances.
varying bool
RectLight_canIlluminateHelper(const uniform Light * uniform li,
        const varying Vec3f &p, const varying Vec3f &cullingNormal, varying float time,
        varying float radius, const uniform LightFilterList * uniform lightFilterList,
        const varying PathVertex * uniform pv)
{
    const uniform RectLight * uniform light = (const uniform RectLight * uniform)li;
    const uniform LocalParamLight * uniform lpl = (const uniform LocalParamLight * uniform) li;

    // Cull the light if it's completely on the backside of the point.
    if (isValidCullingNormal(cullingNormal)) {
        Plane pl;
        Plane_init(&pl, p, cullingNormal);
        varying float d0, d1, d2, d3;
        if (!light->mMb) {
            d0 = Plane_getDistance(&pl, light->mRenderCorners[0]);
            d1 = Plane_getDistance(&pl, light->mRenderCorners[1]);
            d2 = Plane_getDistance(&pl, light->mRenderCorners[2]);
            d3 = Plane_getDistance(&pl, light->mRenderCorners[3]);
        } else {
            varying Vec3f corners[4];
            RectLight_computeCorners(light, corners, time);
            d0 = Plane_getDistance(&pl, corners[0]);
            d1 = Plane_getDistance(&pl, corners[1]);
            d2 = Plane_getDistance(&pl, corners[2]);
            d3 = Plane_getDistance(&pl, corners[3]);
        }
        const float threshold = sEpsilon - radius;
        bool canIllum = d0 > threshold || d1 > threshold ||
                        d2 > threshold || d3 > threshold;
        if (!canIllum) return false;
    }

    if (lightFilterList) {
        CanIlluminateData cid;
        cid.pv = pv;
        cid.lightPosition = Light_getPosition(li, time);
        cid.lightRadius = LocalParamLight_xformLocal2RenderScale(lpl, sqrt(light->mWidth * light->mWidth +
            light->mHeight * light->mHeight) / 2, time);
        cid.shadingPointPosition = p;
        cid.lightRender2LocalXform = LocalParamLight_getXformRender2Local(
            lpl, time, LightFilterList_getNeedsLightXform(lightFilterList));
        cid.shadingPointRadius = radius;
        cid.time = time;
        return LightFilterList_canIlluminate(lightFilterList, cid);
    }

    return true;
}

varying bool
RectLight_canIlluminate(const uniform Light * uniform li,
        const varying Vec3f &p, const varying Vec3f &cullingNormal, varying float time,
        varying float radius, const uniform LightFilterList * uniform lightFilterList,
        const varying PathVertex * uniform pv)
{
    const uniform RectLight * uniform light = (const uniform RectLight * uniform)li;

    MNRY_ASSERT(li->mOn);

    // Cull points which are completely on the backside of the light, taking sidedness into account
    const float threshold = sEpsilon - radius;
    if ((light->mSidedness != LIGHT_SIDEDNESS_2_SIDED) && (planeDistance(light, p, time) < threshold)) {
        return false;
    }

    return RectLight_canIlluminateHelper(li, p, cullingNormal, time, radius, lightFilterList, pv);
}

varying bool
RectLight_intersect(const uniform Light * uniform li,
        const varying Vec3f &p, const varying Vec3f& cullingNormal,
        const varying Vec3f &wi, varying float time,
        varying float maxDistance, varying LightIntersection &isect)
{
    const uniform LocalParamLight * uniform lpl = (const uniform LocalParamLight * uniform)li;
    const uniform RectLight * uniform light = (const uniform RectLight * uniform)li;

    // Get local direction and position
    Vec3f localWi = LocalParamLight_xformVectorRender2LocalRot(lpl, wi, time);
    Vec3f localP = LocalParamLight_xformVectorRender2Local(lpl, p - Light_getPosition(li, time), time);

    // Trivial rejection of pos/dir/sidedness cases
    if (Light_rejectPosDirSidedness(li, localP.z, localWi.z)) return false;

    // Reject if intersection with plane is beyond maxDistance
    float localDistance = -localP.z / localWi.z;
    float renderDistance = LocalParamLight_xformLocal2RenderScale(lpl, localDistance, time);
    if (renderDistance > maxDistance) {
        return false;
    }

    // Reject if intersection is outside rectangle
    Vec3f localHit = localP + localWi * localDistance;
    if (abs(localHit.x) >= light->mHalfWidth || abs(localHit.y) >= light->mHalfHeight) {
        return false;
    }

    if (light->mSpread < 1.f) {
        const float spreadLength = abs(localP.z) * light->mTanSpreadTheta;
        const bool insideSpread = max(abs(localWi.x), abs(localWi.y)) <=
                                  abs(localWi.z) * light->mTanSpreadTheta;
        Vec2f center;
        float width, height;
        if (light->mEmissionFocus >= 0.f && areaDiskFits(localP.x, localP.y, spreadLength, light->mHalfWidth, light->mHalfHeight)) {
            const float radius = LocalParamLight_xformLocal2RenderScale(lpl, spreadLength, time);
            const float radial2 = localWi.x*localWi.x + localWi.y*localWi.y;
            const float limit = localWi.z * light->mTanSpreadTheta;
            isect.pdf = radial2 <= limit*limit ? 1.f/(sPi*radius*radius) : 0.f;
        } else if (insideSpread && RectLight_getOverlapBounds(light, Vec2f_ctor(localP.x, localP.y), spreadLength,
                                                      center, width, height)) {
            isect.pdf = 1.f / (LocalParamLight_xformLocal2RenderScale(lpl, width, time) *
                               LocalParamLight_xformLocal2RenderScale(lpl, height, time));
        } else if (light->mEmissionFocus >= 0.f) {
            // Keep the geometric hit for shaped lights, even outside the proposal.
            isect.pdf = 0.f;
        } else {
            return false;
        }
    } else if (!light->mDistribution) {
        SphericalRectangle rect;
        sphericalRectangleInit(rect, localP.x, localP.y, localP.z, light->mHalfWidth, light->mHalfHeight);
        // Stored per area like the other proposals. eval() converts it back.
        if (rect.solidAngle > 0.f) {
            const Vec3f localN = isValidCullingNormal(cullingNormal) ?
                LocalParamLight_xformNormalRender2LocalRot(lpl, cullingNormal, time) : Vec3f_ctor(0.f);
            CosineWarp warp;
            cosineWarpInit(warp, rect, localN.x, localN.y, -localN.z * localP.z);
            float u, v;
            sphericalRectangleInvert(rect, localHit.x - localP.x, localHit.y - localP.y, u, v);
            isect.pdf = cosineWarpPdf(warp, u, v) * abs(localWi.z) /
                (rect.solidAngle * renderDistance * renderDistance);
        } else {
            isect.pdf = light->mInvArea;
        }
    }

    // Fill in isect members.
    // We will only reach this far if p is on the illuminated side of the light's plane (either side, for 2-sided).
    // The light's mDirection is its local z-axis, which is only guaranteed to concide with the normal for lights
    // with regular sidedness. The correct normal is obtained by ensuring the ray is travelling against the normal,
    // i.e. the ray's direction has negative local z-coordinate.
    Vec3f normal = Light_getDirection(li, time);
    isect.N = (localWi.z < 0.0f) ? normal : neg(normal);
    isect.uv = (light->mDistribution  ?  asAVec2f(localHit) * light->mUvScale + light->mUvOffset
                                       :  Vec2f_ctor(0.0f));
    isect.distance = renderDistance;

    return true;
}

varying bool
RectLight_sample(const uniform Light * uniform li,
        const varying Vec3f &p, const varying Vec3f &cullingNormal, varying float time, const varying Vec3f &random,
        varying Vec3f &wi, varying LightIntersection &isect, varying float rayDirFootprint)
{
    Vec3f r = random;
    if (li->mIesDistribution) {
        const Vec3f delta = Light_getPosition(li, time) - p;
        Vec3f localDir;
        if (iesSample(li->mIesDistribution, iesProbability(li->mIesDensity, li->mArea, dot(delta, delta)), r, localDir)) {
            wi = -1.f * LocalParamLight_xformVectorLocal2RenderRot((const uniform LocalParamLight * uniform)li, localDir, time);
            if (isValidCullingNormal(cullingNormal) && dot(cullingNormal, wi) < sEpsilon) return false;
            return RectLight_intersect(li, p, cullingNormal, wi, time, 1.e30f, isect);
        }
    }

    const uniform LocalParamLight * uniform lpl = (const uniform LocalParamLight * uniform)li;
    const uniform RectLight * uniform light = (const uniform RectLight * uniform)li;

    MNRY_ASSERT(li->mOn);

    // We don't cast light on points behind the light. Also we can't always
    // rely on canIlluminate() to test for that case, as it's an optional
    // culling function. canIlluminate() can also be passed a non-zero radius,
    // defining a p-region partially in front and partially behind the light.
    // So we have to test for it per sample, here too.
    float distance = planeDistance(light, p, time);
    if ((light->mSidedness != LIGHT_SIDEDNESS_2_SIDED) && (distance < sEpsilon)) {
        return false;
    }

    Vec3f localHit;
    
    float solidAnglePdf = 0.f;

    // There are 4 possible sampling modes:
    // 1) If there is an image distribution, sample that.
    // 2) If there is no image distribution, and the spread parameter is less than 1 and
    //    we are in a good region to sample the spread, then sample that region.
    // 3) If the light is close, sample the solid angle it covers.
    // 4) Otherwise, sample the shape of the light.
    if (light->mDistribution) {
        // Sample the image distribution if any
        ImageDistribution_sample(light->mDistribution, r.x, r.y, 0, &isect.uv, nullptr, light->mTextureFilter);
        localHit = Vec3f_ctor((isect.uv.x - light->mUvOffset.x) / light->mUvScale.x,
                         (isect.uv.y - light->mUvOffset.y) / light->mUvScale.y,
                         0.0f);

        // reject samples that are outside of the spread region.
        if (light->mSpread < 1.f) {
            Vec3f localP = LocalParamLight_xformPointRender2Local(lpl, p, time);
            Vec3f localWi = localHit - localP;
            Vec3f absLocalWi = abs(localWi);
            if (max(absLocalWi.x, absLocalWi.y) > absLocalWi.z * light->mTanSpreadTheta) {
                return false;
            }
        }

    } else if (light->mSpread < 1.f) {
        // Uniformly sample the rectangular region of overlap between the spread region and the RectLight.
        
        const bool shaped = light->mEmissionFocus >= 0.f;
        const Vec3f localP = shaped ?
            LocalParamLight_xformVectorRender2Local(lpl, p - Light_getPosition(li, time), time) :
            LocalParamLight_xformPointRender2Local(lpl, p, time);
        const float localSpreadLength = shaped ? abs(localP.z) * light->mTanSpreadTheta :
            LocalParamLight_xformRender2LocalScale(lpl, distance * light->mTanSpreadTheta, time);

        Vec2f center;
        float width, height;
        if (!RectLight_getOverlapBounds(light, Vec2f_ctor(localP.x, localP.y), localSpreadLength, 
            center, width, height)) {
            return false;
        }

        if (shaped && areaDiskFits(localP.x, localP.y, localSpreadLength, light->mHalfWidth, light->mHalfHeight)) {
            float x,y;
            squareSampleToCircle(r.x, r.y, &x, &y);
            localHit = Vec3f_ctor(localP.x + x*localSpreadLength, localP.y + y*localSpreadLength, 0.f);
            isect.uv = Vec2f_ctor(0.f);
            const float radius = LocalParamLight_xformLocal2RenderScale(lpl, localSpreadLength, time);
            isect.pdf = 1.f/(sPi*radius*radius);
        } else {
            // sample rectangular region of influence
            localHit = Vec3f_ctor((0.5f - r.x) * width + center.x,
                             (0.5f - r.y) * height + center.y,
                             0.0f);

            isect.uv = Vec2f_ctor(0.f);
            // store pdf
            isect.pdf = 1.f / (LocalParamLight_xformLocal2RenderScale(lpl, width, time) *
                               LocalParamLight_xformLocal2RenderScale(lpl, height, time));
        }

    } else {
        isect.uv = Vec2f_ctor(0.0f);
        const Vec3f localP = LocalParamLight_xformVectorRender2Local(lpl, p - Light_getPosition(li, time), time);
        SphericalRectangle rect;
        sphericalRectangleInit(rect, localP.x, localP.y, localP.z, light->mHalfWidth, light->mHalfHeight);
        if (rect.solidAngle > 0.f) {
            // Favor what lights the surface most, if there is one
            const Vec3f localN = isValidCullingNormal(cullingNormal) ?
                LocalParamLight_xformNormalRender2LocalRot(lpl, cullingNormal, time) : Vec3f_ctor(0.f);
            CosineWarp warp;
            cosineWarpInit(warp, rect, localN.x, localN.y, -localN.z * localP.z);
            float u = 1.f - r.x;
            float v = 1.f - r.y;
            cosineWarpSample(warp, u, v);
            solidAnglePdf = cosineWarpPdf(warp, u, v) / rect.solidAngle;
            float x, y;
            sphericalRectangleSample(rect, u, v, x, y);
            localHit = Vec3f_ctor(localP.x + x, localP.y + y, 0.0f);
        } else {
            // Otherwise uniformly distribute samples on rectangle area
            localHit = Vec3f_ctor((0.5f - r.x) * light->mWidth,
                             (0.5f - r.y) * light->mHeight,
                             0.0f);
            isect.pdf = light->mInvArea;
        }
    }

    Vec3f renderHit = LocalParamLight_xformPointLocal2Render(lpl, localHit, time);

    // Compute wi and d
    wi = renderHit - p;
    isect.distance = length(wi);
    if (isect.distance < sEpsilon) {
        return false;
    }
    wi = wi * (1.0f / isect.distance);
    if (isValidCullingNormal(cullingNormal)  &&  dot(cullingNormal, wi) < sEpsilon) {
        return false;
    }

    // We will only reach this far if p is on the illuminated side of the light's plane (either side, for 2-sided).
    // The light's mDirection is its local z-axis, which is only guaranteed to concide with the normal for lights
    // with regular sidedness. The correct normal is obtained by ensuring the ray is travelling against the normal,
    // i.e. the ray's direction has negative dot product with it.
    Vec3f normal = Light_getDirection(li, time);
    isect.N = (dot(normal, wi) < 0.0f) ? normal : neg(normal);
    if (solidAnglePdf > 0.f) {
        isect.pdf = solidAnglePdf * abs(dot(normal, wi)) / (isect.distance * isect.distance);
    }

    return true;
}

varying Color
RectLight_eval(const uniform Light * uniform li, uniform ShadingTLState * uniform tls,
        const varying Vec3f &wi, const varying Vec3f &p, const varying LightFilterRandomValues& filterR, varying float time,
        const varying LightIntersection &isect, uniform bool fromCamera,
        const uniform LightFilterList * uniform lightFilterList, const varying PathVertex * uniform pv,
        varying float rayDirFootprint, varying float * uniform visibility, varying float * uniform pdf)
{
    const uniform RectLight * uniform light = (const uniform RectLight * uniform)li;
    const uniform LocalParamLight * uniform lpl = (const uniform LocalParamLight * uniform) li;

    MNRY_ASSERT(li->mOn);

    Color radiance = light->mRadiance;

    if (light->mEmissionFocus >= 0.f) {
        const Vec3f d = LocalParamLight_xformVectorRender2LocalRot(lpl, wi, time);
        float tintWeight;
        const float white = areaEmissionWeight(d.x, d.y, d.z, light->mEmissionFocus,
                                                light->mConeAngle, light->mConeSoftness, tintWeight);
        radiance = radiance * (Color_ctor(white) + light->mFocusTint * tintWeight);
    } else if (light->mSpread < 1.f) {
        // modify radiance as if it were physically blocked by an eggcrate light filter.
        Vec3f localWi = LocalParamLight_xformVectorRender2LocalRot(lpl, wi, time);
        radiance = radiance * max(1.f - abs(localWi.x / (localWi.z * light->mTanSpreadTheta)), 0.f) * 
                              max(1.f - abs(localWi.y / (localWi.z * light->mTanSpreadTheta)), 0.f);
    }

    if (light->mDistribution) {
        // Point sample the texture if any
        // TODO: Use proper filtering with ray differentials and mip-mapping.
        radiance = radiance * ImageDistribution_eval(light->mDistribution,
                isect.uv.x, isect.uv.y, 0, light->mTextureFilter);
    } else {
        radiance = radiance * light->mTextureFallbackColor;
    }

    if (lightFilterList) {
        EvalData evalData;
        evalData.tls = tls;
        evalData.isect = &isect;
        evalData.lightPosition = Light_getPosition(li, time);
        evalData.lightDirection = Light_getDirection(li, time);
        evalData.pv = pv;
        evalData.shadingPointPosition = p;
        evalData.randVar = filterR;
        evalData.time = time;
        evalData.lightRender2LocalXform = LocalParamLight_getXformRender2Local(
            lpl, time, LightFilterList_getNeedsLightXform(lightFilterList));
        evalData.wi = wi;

        LightFilterList_eval(lightFilterList, evalData, visibility, &radiance);
    }

    if (pdf) {
        if (light->mDistribution) {
            *pdf = light->mInvArea * ImageDistribution_pdf(light->mDistribution,
                                                           isect.uv.x, isect.uv.y, 0, light->mTextureFilter);
        } else {
            // we sampled the spread region, the solid angle or the area, grab the stored pdf.
            *pdf = isect.pdf;
        }
        *pdf *= areaToSolidAngleScale(wi, isect.N, isect.distance);
    }

    if (li->mIesData) {
        const Vec3f outgoing = LocalParamLight_xformVectorRender2LocalRot(lpl, wi * -1.f, time);
        radiance = radiance * iesLookup(li->mIesData, outgoing.x, -outgoing.y, outgoing.z);
        if (pdf) {
            const Vec3f delta = Light_getPosition(li, time) - p;
            *pdf = iesPdf(li->mIesDistribution, iesProbability(li->mIesDensity, li->mArea, dot(delta, delta)), outgoing, *pdf);
        }
    }
    return radiance;
}

uniform float RectLight_getThetaO(const uniform Light * uniform li)
{
    const uniform RectLight * uniform light = (const uniform RectLight * uniform)li;
    return sPi * 0.5f * (light->mEmissionFocus >= 0.f ? 1.f : light->mSpread);
}
uniform float RectLight_getThetaE(const uniform Light * uniform li) { return sPi * 0.5f; }

//----------------------------------------------------------------------------

export void
RectLight_init(uniform RectLight * uniform light, uniform bool uniformSampling)
{
    Light_init((uniform Light * uniform)light,
               LIGHT_TYPE_RECT,
               RectLight_canIlluminate,
               RectLight_intersect,
               RectLight_sample,
               RectLight_eval,
               RectLight_getThetaO,
               RectLight_getThetaE);
}

//----------------------------------------------------------------------------

