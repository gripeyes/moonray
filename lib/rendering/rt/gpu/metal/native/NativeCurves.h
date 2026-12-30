// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Included after the common hit and instance helpers in Native.metal.h.
template <typename Found>
inline bool describeRoundLinear(const device Frame& frame, thread const Found& found,
                                const device HitGroupData& record, thread const PerRayData& prd,
                                float time, float width, float spread, float3 origin, float3 direction,
                                thread Hit& hit)
{
    const device auto& curve = record.u.curve;
    const uint index = curve.mIndices[found.primitive_id];
    const float4 p0 = roundLinearControlPoint(curve, index, time);
    const float4 p1 = roundLinearControlPoint(curve, index + 1, time);
    const float u = prd.customUV.x;
    const float2 span = curve.mSpanSt[found.primitive_id];

    // LineSegments::postIntersect supplies the ray-facing shading frame even
    // for round geometry. Move the view vector through the same transposes.
    float3 facing = -direction;
    for (uint level = 0; level + 1 < found.instance_count; ++level) {
        const InstanceTransform m = instanceAt(frame, found.user_instance_id[level], time);
        const thread float* rows = m.rows;
        facing = facing.x * float3(rows[0], rows[1], rows[2]) +
                 facing.y * float3(rows[4], rows[5], rows[6]) +
                 facing.z * float3(rows[8], rows[9], rows[10]);
    }
    facing = normalize(facing);
    float3 dpds = p1.xyz - p0.xyz;
    float3 dpdt = cross(dpds, facing);
    if (length_squared(dpdt) < FLOAT_EPSILON) {
        const Basis frame = basisAround(facing);
        dpds = frame.x;
        dpdt = frame.y;
    }

    hit = {};
    hit.mesh = found.user_instance_id[found.instance_count - 1];
    hit.time = time;
    hit.edgeDistance2 = kInfinity;
    hit.st = float2(span.x + u * span.y, 0.5f + 0.5f * prd.customUV.y);
    hit.n = hit.ng = normalize(cross(dpdt, dpds));
    hit.curveEpsilon = curve.mRayEpsilon > 0.f ? curve.mRayEpsilon : 1.5f * mix(p0.w, p1.w, u);
    if ((kFeatures & FEATURE_OUTPUTS) && frame.motionOutput && frame.geometryMotion && !prd.closestShadow) {
        float3 delta = 0.f;
        if (curve.mMotionSamplesCount > 1) {
            const uint close = curve.mNumControlPoints + index;
            delta = mix(curve.mControlPoints[close].xyz - curve.mControlPoints[index].xyz,
                        curve.mControlPoints[close + 1].xyz - curve.mControlPoints[index + 1].xyz, u);
        }
        hit.motion = primitiveMotion(frame, found, time, mix(p0.xyz, p1.xyz, u), delta);
    }
    finishHit(frame, found, record, time, width, spread, direction, dpds, dpdt, hit);
    hit.position = origin + found.distance * direction;
    return true;
}
