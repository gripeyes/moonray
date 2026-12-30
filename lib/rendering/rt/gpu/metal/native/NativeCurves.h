// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Included after the common hit and instance helpers in Native.metal.h.
template <typename Found>
inline bool describeCurve(const device Frame& frame, thread const Found& found,
                                const device HitGroupData& record, thread const PerRayData& prd,
                                float time, float width, float spread, float3 origin, float3 direction,
                                thread Hit& hit)
{
    const device auto& curve = record.u.curve;
    const uint index = curve.mIndices[found.primitive_id];
    float4 controls[4];
    curveControlPoints(curve, index, time, controls);
    const float u = prd.customUV.x;
    const float4 weights = curveWeights(curve.mBasis, u);
    const float4 point = evaluateCurve(controls, weights);
    const float2 span = curve.mSpanSt[found.primitive_id];

    // LineSegments uses a ray-facing frame even for round geometry.
    // CubicSpline uses the geometric normal for round curves.
    float3 facing = -direction;
    for (uint level = 0; level + 1 < found.instance_count; ++level) {
        const InstanceTransform m = instanceAt(frame, found.user_instance_id[level], time);
        const thread float* rows = m.rows;
        facing = facing.x * float3(rows[0], rows[1], rows[2]) +
                 facing.y * float3(rows[4], rows[5], rows[6]) +
                 facing.z * float3(rows[8], rows[9], rows[10]);
    }
    facing = normalize(facing);
    const bool roundCubic = curve.mRound && curve.mBasis != CURVE_LINEAR;
    const float3 normalHint = roundCubic ? normalize(prd.customNormal) : facing;
    float3 dpds = evaluateCurve(controls, curveDerivativeWeights(curve.mBasis, u)).xyz;
    float3 dpdt = cross(dpds, normalHint);
    if (length_squared(dpdt) < FLOAT_EPSILON) {
        const Basis frame = basisAround(normalHint);
        dpds = frame.x;
        dpdt = frame.y;
    }

    hit = {};
    hit.curveHit = true;
    hit.curveScatterTag = NAN;
    if (curve.mScatterSamples) {
        const uint i = found.primitive_id;
        float4 values = curve.mScatterTag[i];
        if (curve.mScatterSamples > 1) {
            values = mix(values, curve.mScatterTag[curve.mNumSpans + i], time);
        }
        hit.curveScatterTag = dot(values, curveWeights(curve.mScatterBasis, u));
    }
    hit.mesh = found.user_instance_id[found.instance_count - 1];
    hit.time = time;
    hit.edgeDistance2 = kInfinity;
    hit.st = float2(span.x + u * span.y, 0.5f + 0.5f * prd.customUV.y);
    hit.n = hit.ng = roundCubic ? normalHint : normalize(cross(dpdt, dpds));
    hit.curveEpsilon = curve.mRayEpsilon > 0.f ? curve.mRayEpsilon : 1.5f * point.w;
    if ((kFeatures & FEATURE_OUTPUTS) && frame.motionOutput && frame.geometryMotion && !prd.closestShadow) {
        float3 delta = 0.f;
        if (curve.mMotionSamplesCount > 1) {
            float4 openControls[4], closeControls[4];
            curveControlPoints(curve, index, 0.f, openControls);
            curveControlPoints(curve, index, 1.f, closeControls);
            delta = evaluateCurve(closeControls, weights).xyz - evaluateCurve(openControls, weights).xyz;
        }
        hit.motion = primitiveMotion(frame, found, time, point.xyz, delta);
    }
    finishHit(frame, found, record, time, width, spread, direction, dpds, dpdt, hit);
    hit.position = origin + found.distance * direction;
    return true;
}
