// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Included by MetalGPUPrograms.metal, after the common custom-hit callbacks.
#include "../optix/EmbreeRoundlineIntersector.h"

template <typename Curve>
inline float4 roundLinearControlPoint(const device Curve& curve, uint index, float time)
{
    const float4 first = curve.mControlPoints[index];
    if (curve.mMotionSamplesCount < 2) return first;
    const float4 second = curve.mControlPoints[curve.mNumControlPoints + index];
    return first * (1.f - time) + second * time;
}

static BoundingBoxIntersectionResult
intersectionRoundLinear(const device void* hgData, ray_data PerRayData& prd,
                        uint prim, float3 origin, float3 direction, float tNear, float tFar,
                        array_ref<uint> instances)
{
    if (!instancePathVisible(hgData, prd, instances)) return {false, true, 0.f};
    const uint leaf = instances[instances.size() - 1];
    if (!__anyhit__(hgData, prd, true, prim, leaf)) return {false, true, 0.f};

    const device auto& curve = static_cast<const device HitGroupData*>(hgData)[leaf].u.curve;
    const uint control = curve.mIndices[prim];
    const float time = clamp(prd.pointTime, 0.f, 1.f);
    const float4 v0 = roundLinearControlPoint(curve, control, time);
    const float4 v1 = roundLinearControlPoint(curve, control + 1, time);
    // Embree generates neighbor flags from consecutive primitive indices when
    // the geometry doesn't provide a flags buffer.
    const float4 missing(roundline::pos_inf);
    const float4 left = prim > 0 && curve.mIndices[prim - 1] + 1 == control
                      ? roundLinearControlPoint(curve, control - 1, time) : missing;
    const float4 right = prim + 1 < curve.mNumSpans && curve.mIndices[prim + 1] == control + 1
                       ? roundLinearControlPoint(curve, control + 2, time) : missing;

    roundline::EmbreeRayHit hit = {origin, direction, tNear, tFar, float3(0.f), 0.f, 0.f};
    const roundline::RoundLinearCurveEpilog epilog(&hit);
    roundline::RoundLinearCurveIntersector intersector;
    if (!intersector.intersect(true, hit, v0, v1, left, right, epilog)) return {false, true, 0.f};
    const bool closest = prd.regular || prd.closestShadow;
    if (closest) recordCustomHit(prd, hit.tfar, prim, leaf, hit.Ng, float2(hit.u, hit.v));
    return {true, closest, hit.tfar};
}

#define ROUND_LINEAR_INTERSECTION(suffix, ...)                                                        \
[[intersection(bounding_box, triangle_data, instancing, max_levels<MLI_MAX_LEVELS_COUNT> __VA_ARGS__)]] \
BoundingBoxIntersectionResult                                                                         \
__intersection__roundLinear##suffix(const device void* records [[buffer(0)]],                          \
                                    ray_data PerRayData& prd [[payload]],                              \
                                    uint primitive [[primitive_id]],                                   \
                                    float3 origin [[origin]], float3 direction [[direction]],          \
                                    float tNear [[min_distance]], float tFar [[max_distance]],          \
                                    array_ref<uint> instances [[user_instance_id]])                     \
{                                                                                                      \
    return intersectionRoundLinear(records, prd, primitive, origin, direction, tNear, tFar, instances); \
}

ROUND_LINEAR_INTERSECTION(, )
ROUND_LINEAR_INTERSECTION(_im, , instance_motion)
ROUND_LINEAR_INTERSECTION(_pm, , primitive_motion)
ROUND_LINEAR_INTERSECTION(_im_pm, , instance_motion, primitive_motion)
#undef ROUND_LINEAR_INTERSECTION
