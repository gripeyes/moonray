// Copyright 2023-2024 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#include "EvalAttribute.isph"
#include <scene_rdl2/common/platform/IspcUtil.isph>

ISPC_UTIL_EXPORT_UNIFORM_STRUCT_TO_HEADER(NormalAAStrategyType);

extern "C" void CPP_getNormalMapKeys(uniform int * uniform keys);

varying Vec3f
getNormalMapTangent(uniform ShadingTLState * uniform tls, const varying State &me, varying float &side)
{
    uniform int keys[2];
    CPP_getNormalMapKeys(keys);

    // Undo the flip towards the viewer to compare with the surface
    Vec3f N = getN(me);
    if (!isEntering(me)) N = N * -1.f;

    Vec3f T = getdPds(me);
    if (isProvided(me, keys[0])) {
        const Vec3f authored = getVec3fAttribute(tls, me, keys[0]);
        if (lengthSqr(cross(N, authored)) > 1.e-6f * lengthSqr(authored)) T = authored;
    }
    Vec3f B = getdPdt(me);
    if (isProvided(me, keys[1])) B = getVec3fAttribute(tls, me, keys[1]);

    side = dot(cross(N, T), B) < 0.f ? -1.f : 1.f;
    return normalize(T);
}
