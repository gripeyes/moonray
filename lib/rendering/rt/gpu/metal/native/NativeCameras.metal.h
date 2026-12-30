// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

inline bool nonProjectiveCamera(const device Frame& frame)
{
    return (kExtraFeatures & EXTRA_CAMERA_PROJECTION) && frame.cameraProjection != CAMERA_PROJECTIVE;
}

inline float3 domeFlips(float3 v, uint flags)
{
    if (flags & CAMERA_FLIP_X) v.x = -v.x;
    if (flags & CAMERA_FLIP_Y) {
        if (flags & CAMERA_ZENITH) v.z = -v.z;
        else v.y = -v.y;
    }
    return v;
}

inline float2 domeAngles(const device float* p, float2 raster, uint flags)
{
    const float2 angle = (2.f * raster * float2(p[2], p[3]) - 1.f) * float2(p[0], p[1]);
    return float2(angle.x, flags & CAMERA_ZENITH ? .5f * kPi - angle.y : angle.y);
}

inline bool angularDirection(const device Frame& frame, float2 raster, float3 origin, thread float3& d)
{
    const device float* p = frame.cameraParameters;
    const uint flags = frame.cameraProjectionFlags;
    if (frame.cameraProjection == CAMERA_FISHEYE) {
        const float2 delta = raster - float2(p[2], p[3]);
        const float distance = length(delta), r = distance * p[0], r2 = r * r;
        float sine, cosine;
        switch (flags) {
        case 0:
            sine = 2.f * r / (1.f + r2);
            cosine = (1.f - r2) / (1.f + r2);
            break;
        case 1:
            sine = sincos(.5f * kPi * r, cosine);
            break;
        case 2:
            if (r2 > 2.f) return false;
            sine = r * sqrt(2.f - r2);
            cosine = 1.f - r2;
            break;
        default:
            if (r2 > 1.f) return false;
            sine = r;
            cosine = sqrt(1.f - r2);
            break;
        }
        d = float3(sine * (distance > 0.f ? delta / distance : float2(1.f, 0.f)), -cosine);
        return atan2(sine, cosine) <= p[1];
    }
    if (frame.cameraProjection == CAMERA_SPHERICAL) {
        const float phi = fma(raster.x, p[0], p[1]), theta = fma(raster.y, p[2], p[3]);
        const float cosine = cos(theta);
        d = float3(cosine * sin(phi), sin(theta), -cosine * cos(phi));
        return true;
    }
    const float2 angle = domeAngles(p, raster, flags);
    const float sinPhi = sin(angle.x), cosPhi = cos(angle.x);
    const float sinTheta = sin(angle.y), cosTheta = cos(angle.y);
    d = flags & CAMERA_ZENITH ? float3(sinPhi * sinTheta, -cosPhi * sinTheta, -cosTheta)
                              : float3(sinPhi * cosTheta, sinTheta, -cosPhi * cosTheta);
    if ((flags & CAMERA_STEREO) && p[5] > 0.f) d *= p[5];
    d = normalize(domeFlips(d, flags) - origin);
    return true;
}

inline float3 angularOrigin(const device Frame& frame, float2 raster)
{
    if (frame.cameraProjection != CAMERA_DOME || !(frame.cameraProjectionFlags & CAMERA_STEREO)) return 0.f;
    const uint flags = frame.cameraProjectionFlags;
    const device float* p = frame.cameraParameters;
    const float phi = domeAngles(p, raster, flags).x;
    const float x = p[4] * cos(phi), offset = p[4] * sin(phi);
    const float3 origin = flags & CAMERA_ZENITH ? float3(x, offset, 0.f) : float3(x, 0.f, offset);
    return domeFlips(origin, flags);
}

inline void angularAuxiliary(const device Frame& frame, float2 raster, float3 origin, float3 d,
                             thread float3& dx, thread float3& dy)
{
    if (!angularDirection(frame, raster + float2(1.f, 0.f), origin, dx)) dx = d;
    if (!angularDirection(frame, raster + float2(0.f, 1.f), origin, dy)) dy = d;
    // The CPU leaves the differential origins at the primary origin, even
    // for the spherical inside-out projection and asymmetric dome stereo.
}

inline void initializeAngularCamera(const device Frame& frame, float2 raster, float t, device Path& path,
                                    thread float3& origin, thread float3& direction)
{
    raster += float3(frame.closeThrough).xy;
    float3 eye = angularOrigin(frame, raster);
    float3 d;
    if (!angularDirection(frame, raster, eye, d)) {
        path.flags |= PATH_INVALID_CAMERA;
        return;
    }
    float3 dx, dy;
    angularAuxiliary(frame, raster, eye, d, dx, dy);
    path.spread = frame.closePixelAngle * max(length(dx - d), length(dy - d));
    path.tMin = frame.nearPlane;

    if (frame.cameraProjection == CAMERA_SPHERICAL && (frame.cameraProjectionFlags & CAMERA_INSIDE_OUT)) {
        eye = frame.cameraParameters[4] * d;
        d = -d;
    }
    if (frame.cameraFlags) {
        eye = cameraRotate(frame, eye, t) + t * float3(frame.cameraShift);
        d = cameraRotate(frame, d, t);
    }
    origin = float3(frame.cameraCenter) + cameraRender(frame, eye);
    direction = cameraRender(frame, d);
}

inline float3 angularPrimaryAux(const device Frame& frame, thread const Hit& hit, float t, bool vertical, float2 raster)
{
    raster += float3(frame.closeThrough).xy;
    const float3 eye = angularOrigin(frame, raster);
    float3 d;
    if (!angularDirection(frame, raster + (vertical ? float2(0.f, 1.f) : float2(1.f, 0.f)), eye, d)) return -hit.wo;
    if (frame.cameraProjection == CAMERA_SPHERICAL && (frame.cameraProjectionFlags & CAMERA_INSIDE_OUT)) d = -d;
    if (frame.cameraFlags) d = cameraRotate(frame, d, t);
    return normalize(mix(-hit.wo, cameraRender(frame, d), frame.primaryDifferential));
}
