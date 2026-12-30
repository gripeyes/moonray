// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <scene_rdl2/scene/rdl2/VisibilityFlags.h>

#include <limits>

namespace moonray::geom::internal {

inline bool
collectBoxVolumeBoundaries(const RTCIntersectFunctionNArguments* args, const Box& box,
                          const Vec3f& localOrigin, const Vec3f& localDirection)
{
    using namespace scene_rdl2;
    constexpr unsigned volumeMask = rdl2::ALL_VISIBLE << rdl2::sNumVisibilityTypes;
    // The volume probe in Scene::intersectVolumes uses a scalar ray and
    // deliberately traces beyond the endpoint to classify starting interiors.
    if (args->N != 1) return false;
    auto& ray = reinterpret_cast<RTCRayHit*>(args->rayhit)->ray;
    if (!(ray.mask & volumeMask)) return false;

    const Vec3f pMin = box.getMinCorner();
    const Vec3f pMax = box.getMaxCorner();
    float entry = -std::numeric_limits<float>::infinity();
    float exit = std::numeric_limits<float>::infinity();
    Vec3f entryNormal(0.f), exitNormal(0.f);
    for (int axis = 0; axis < 3; ++axis) {
        const float direction = localDirection[axis];
        if (direction == 0.f) {
            if (localOrigin[axis] <= pMin[axis] || localOrigin[axis] >= pMax[axis]) return true;
            continue;
        }
        const float sign = direction > 0.f ? 1.f : -1.f;
        const float t0 = ((direction > 0.f ? pMin : pMax)[axis] - localOrigin[axis]) / direction;
        const float t1 = ((direction > 0.f ? pMax : pMin)[axis] - localOrigin[axis]) / direction;
        if (t0 > entry) {
            entry = t0;
            entryNormal = Vec3f(0.f);
            entryNormal[axis] = -sign;
        }
        if (t1 < exit) {
            exit = t1;
            exitNormal = Vec3f(0.f);
            exitNormal[axis] = sign;
        }
    }
    if (!(exit > entry)) return true;

    const auto report = [&](float t, const Vec3f& localNormal) {
        if (t < ray.tnear || t > ray.tfar) return;
        RTCRay candidateRay = ray;
        candidateRay.tfar = t;
        RTCHit candidateHit{};
        const Vec3f normal = math::transformNormal(box.getP2L(), localNormal);
        candidateHit.Ng_x = normal.x;
        candidateHit.Ng_y = normal.y;
        candidateHit.Ng_z = normal.z;
        candidateHit.primID = args->primID;
        candidateHit.geomID = args->geomID;
        int valid = -1;
        const RTCFilterFunctionNArguments filterArgs{
            &valid, args->geometryUserPtr, args->context,
            reinterpret_cast<RTCRayN*>(&candidateRay), reinterpret_cast<RTCHitN*>(&candidateHit), 1
        };
        rtcInvokeIntersectFilterFromGeometry(args, &filterArgs);
    };
    report(entry, entryNormal);
    report(exit, exitNormal);
    return true;
}

} // namespace moonray::geom::internal
