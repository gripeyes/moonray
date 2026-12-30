// Copyright 2023-2024 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#ifndef __APPLE__
#define __APPLE__
#define __arm__
#endif

// we use Constexpr if
#pragma clang diagnostic ignored "-Wc++17-extensions"

#include <metal_atomic>
#include <metal_pack>
#include <metal_stdlib>
#include <simd/simd.h>
using namespace metal;
using namespace metal::raytracing;

#define __host__
#define __device__
#define __global__ device
#define __gpu_device__ device
#define __gpu_thread__ thread
#define __constant__ constant

#include "MetalGPUParams.h"

typedef intersection_function_table<curve_data, triangle_data, instancing, max_levels<MLI_MAX_LEVELS_COUNT>> ift_type_base;
typedef metal::raytracing::intersector<curve_data, triangle_data, instancing, max_levels<MLI_MAX_LEVELS_COUNT>> intersector_type_base;

typedef intersection_function_table<curve_data, triangle_data, instancing, instance_motion, max_levels<MLI_MAX_LEVELS_COUNT>> ift_type_im;
typedef metal::raytracing::intersector<curve_data, triangle_data, instancing, instance_motion, max_levels<MLI_MAX_LEVELS_COUNT>> intersector_type_im;

typedef intersection_function_table<curve_data, triangle_data, instancing, primitive_motion, max_levels<MLI_MAX_LEVELS_COUNT>> ift_type_pm;
typedef metal::raytracing::intersector<curve_data, triangle_data, instancing, primitive_motion, max_levels<MLI_MAX_LEVELS_COUNT>> intersector_type_pm;

typedef intersection_function_table<curve_data, triangle_data, instancing, instance_motion, primitive_motion, max_levels<MLI_MAX_LEVELS_COUNT>> ift_type_im_pm;
typedef metal::raytracing::intersector<curve_data, triangle_data, instancing, instance_motion, primitive_motion, max_levels<MLI_MAX_LEVELS_COUNT>> intersector_type_im_pm;

#include "MetalGPUMath.h"
#include "../GPURay.h"
#include "MetalGPUSBTRecord.h"

using namespace moonray::rt;

/* For a bounding box intersection function. */
struct BoundingBoxIntersectionResult {
  bool accept [[accept_intersection]];
  bool continue_search [[continue_search]];
  float distance [[distance]];
};

/* For a triangle intersection function. */
struct TriangleIntersectionResult {
  bool accept [[accept_intersection]];
  bool continue_search [[continue_search]];
};

// Each occlusion ray has a PerRayData associated with it that is globally
// available in all of the programs.  Inputs and outputs are passed via this
// struct.

struct PerRayData
{
    int mShadowReceiverId;        // used for shadow linking (input)
    uint64_t mLightId;  // used for shadow linking (input)
    bool regular;
    uint mask;
    uint hitGroupCount;
    bool badInstancePath;
    // Keep shadow linking and visibility, but collect the nearest hit
    // and its attributes for fractional presence instead of early out.
    bool closestShadow;
    bool needPointMotion;
    float3 pointCenter, pointDelta;

    float3 customNormal;
    float2 customUV;
    float customDistance;
    uint customPrimitive;
    uint customLeaf;
    bool hasCustomHit;
    bool ambiguousCustomHit;
};

void recordCustomHit(ray_data PerRayData& prd,
                     float distance, uint primitive, uint leaf,
                     float3 normal, float2 uv)
{
    // Traversal may invoke several callbacks. Retain the closest custom hit's
    // attributes and verify its identity against the intersector result.
    if (!prd.hasCustomHit || distance < prd.customDistance) {
        prd.customDistance = distance;
        prd.customPrimitive = primitive;
        prd.customLeaf = leaf;
        prd.customNormal = normal;
        prd.customUV = uv;
        prd.hasCustomHit = true;
        prd.ambiguousCustomHit = false;
    } else if (distance == prd.customDistance) {
        prd.ambiguousCustomHit = true;
    }
}


float3 meshVertex(const device HitGroupData& mesh, uint index, float time)
{
    const float3 key0 = mesh.mMeshVertices[index];
    if (mesh.mMeshVertexKeyStride == 0) return key0;
    return mix(key0, mesh.mMeshVertices[mesh.mMeshVertexKeyStride + index], time);
}


// The leaf record carries primitive visibility. Each enclosing instance must
// independently match the full MoonRay ray mask, as in Embree.
static bool
instancePathVisible(const device void* hgData, ray_data PerRayData& prd,
                    array_ref<uint> instanceIDs)
{
    if (!prd.regular) return true;
    const device auto* records = static_cast<const device HitGroupData*>(hgData);
    const uint count = instanceIDs.size();
    if (!count || count > kMaxSceneInstanceDepth + 1) {
        prd.badInstancePath = true;
        return false;
    }
    for (uint level = 0; level < count; ++level) {
        const uint id = instanceIDs[level];
        const bool isEnclosingInstance = level + 1 < count;
        if (id >= prd.hitGroupCount || records[id].mIsSceneInstance != isEnclosingInstance) {
            prd.badInstancePath = true;
            return false;
        }
        if (isEnclosingInstance && !(records[id].mVisibility & prd.mask)) return false;
    }
    return true;
}

// The __anyhit__ program is called for all intersections reported by optixReportIntersection().
// Here we can ignore intersections based on sidedness, visible shadows, shadow linking.
bool __anyhit__(const __gpu_device__ void* hgData,
                ray_data PerRayData &prd,
                bool isTriangleFrontFace,
                uint primIdx,
                uint instanceIdx)
{
    const HitGroupData __gpu_device__* data =
    (HitGroupData __gpu_device__*)hgData + instanceIdx;

    if (data->mIsSingleSided && !isTriangleFrontFace) {
        return false;
    }
    if (prd.regular) return (data->mVisibility & prd.mask) != 0;
    if (!data->mVisibleShadow) {
        return false;
    }

    // int assignmentId = data->mAssignmentIds[primIdx];
    // for (uint i = 0; i < data->mNumShadowLinkEntries; i++) {
    //     if (assignmentId == data->mShadowLinkAssignmentIds[i] &&
    //         prd.mLightId == data->mShadowLinkLightIds[i]) {

    //         return false;
    //     }

    unsigned int casterId = data->mAssignmentIds[primIdx];

    for (unsigned i = 0; i < data->mNumShadowLinkLights; i++) {
        if (casterId != data->mShadowLinkLights[i].mCasterId) {
            // entry doesn't apply to this caster id
            continue;
        }
        if (prd.mLightId == data->mShadowLinkLights[i].mLightId) {
            // if there is a match, the current object can't cast a shadow
            // from this specific light
            //optixIgnoreIntersection();
            return false;
        }
    }

    bool receiverMatches = false;
    bool isComplemented = false;
    for (unsigned i = 0; i < data->mNumShadowLinkReceivers; i++) {
        if (casterId != data->mShadowLinkReceivers[i].mCasterId) {
            // entry doesn't apply to this caster id
            continue;
        }

        // this is the same for all [i] for this matching casterId,
        // we just need one of them
        isComplemented = data->mShadowLinkReceivers[i].mIsComplemented;

        if (prd.mShadowReceiverId == data->mShadowLinkReceivers[i].mReceiverId) {
            // if there is a match, the current object can't cast a shadow
            // onto this receiver
            receiverMatches = true;
            break;
        }
    }

    if (receiverMatches ^ isComplemented) {
        //optixIgnoreIntersection();
        return false;


    }
    
    return true;
}

// The __raygen__ program sets up the PerRayData and then calls optixTrace()
// which starts the BVH traversal and calling of other programs.  It copies
// the prd.mIsOccluded result to the appropriate location in the output buffer.
// A __raygen__ function normally implements a camera.

template<typename accel_struct_type, typename ift_type, typename intersector_type, bool use_motion>
void raygen(constant MetalGPUParams &params,
            accel_struct_type accel,
            ift_type intersection_functions,
            const __gpu_device__ void* hgData,
            device float3 *debug_buffer,
            uint gridIndex)
{
    const uint idx = gridIndex;

    if (idx >= params.mNumRays) {
        return;
    }

    const float __gpu_device__ *cpuRay =
        (const float __gpu_device__*)(params.mCPURays + (params.mCPURayStride * idx));

    PerRayData prd = {};
    prd.regular = params.mRegular;
    if (prd.regular) {
        prd.mask = reinterpret_cast<const device GPURegularRay*>(cpuRay)->mMask;
        prd.hitGroupCount = params.mHitGroupCount;
    } else {
        const device auto* ray = params.mRaysBuf + idx;
        prd.mShadowReceiverId = ray->mShadowReceiverId;
        prd.mLightId = ray->mLightId;
    }

    typename intersector_type::result_type intersection;
    metal::raytracing::ray r(float3(cpuRay[0], cpuRay[1], cpuRay[2]),
                             float3(cpuRay[3], cpuRay[4], cpuRay[5]),
                             cpuRay[6], cpuRay[7]);
    intersector_type metalrt_intersect;
    metalrt_intersect.assume_geometry_type(geometry_type::curve | geometry_type::triangle | geometry_type::bounding_box);
    if (prd.regular) metalrt_intersect.force_opacity(forced_opacity::non_opaque);
    uint ray_mask = prd.regular ? kMetalRegularRayMask : kMetalShadowRayMask;
    const float time = prd.regular ? clamp(cpuRay[8], 0.f, 1.f) : cpuRay[8];
    if constexpr (use_motion) {
        intersection = metalrt_intersect.intersect(r,
                                                   accel,
                                                   ray_mask,
                                                   time,
                                                   intersection_functions,
                                                   prd);
    }
    else {
        intersection = metalrt_intersect.intersect(r,
                                                   accel,
                                                   ray_mask,
                                                   intersection_functions,
                                                   prd);
    }

    if (!params.mRegular) {
        params.mIsOccludedBuf[idx] = intersection.type != intersection_type::none;
        return;
    }

    GPURayIsect hit = {};
    hit.mTFar = cpuRay[7];
    hit.mEmbreeGeomID = ~0u;
    hit.mL2R[0][0] = hit.mL2R[1][1] = hit.mL2R[2][2] = 1.f;
    device auto& path = params.mRegularInstancePaths[idx];
    path.mCount = ~0u;
    if (prd.badInstancePath) return;
    if (intersection.type == intersection_type::none) {
        path.mCount = 0;
        reinterpret_cast<device GPURayIsect*>(params.mIsOccludedBuf)[idx] = hit;
        return;
    }

    const uint instanceCount = intersection.instance_count;
    if (!instanceCount || instanceCount > kMaxSceneInstanceDepth + 1) return;
    const device auto* records = static_cast<const device HitGroupData*>(hgData);
    const uint leafId = intersection.user_instance_id[instanceCount - 1];
    if (leafId >= params.mHitGroupCount || records[leafId].mIsSceneInstance ||
        !records[leafId].mUserData || records[leafId].mGeomID == ~0u) return;
    for (uint level = 0; level + 1 < instanceCount; ++level) {
        const uint id = intersection.user_instance_id[level];
        if (id >= params.mHitGroupCount || !records[id].mIsSceneInstance) return;
        path.mUserIDs[level] = id;
    }

    if (intersection.type == intersection_type::triangle) {
        const device auto& mesh = records[leafId];
        const uint tri = intersection.primitive_id;
        const device auto* indices = mesh.mMeshIndices + 3 * tri;
        const float3 a = meshVertex(mesh, indices[0], time);
        const float3 b = meshVertex(mesh, indices[1], time);
        const float3 c = meshVertex(mesh, indices[2], time);
        const float3 ng = cross(b - a, c - a);
        const float2 uv = intersection.triangle_barycentric_coord;
        // The second triangle uses corners (1, 2, 3) in quad space.
        const bool second = mesh.mQuad && (tri & 1);
        hit.mU = second ? 1.f - uv.y : uv.x;
        hit.mV = second ? uv.x + uv.y : uv.y;
        hit.mTFar = intersection.distance;
        hit.mNgX = ng.x;
        hit.mNgY = ng.y;
        hit.mNgZ = ng.z;
        hit.mPrimID = mesh.mQuad ? tri / 2 : tri;
        // An instance transform introduces another rounding step. Near a
        // shared edge this can select another primitive or the other half
        // of a non-planar quad. Reserve an invalid primID for exact retry.
        const float edge = min(min(uv.x, uv.y), 1.f - uv.x - uv.y);
        if (instanceCount > 1 && edge < 0.002f) hit.mPrimID = ~0u;
        hit.mEmbreeGeomID = mesh.mGeomID;
        hit.mEmbreeUserData = mesh.mUserData;
    }
    if (intersection.type == intersection_type::bounding_box) {
        const device auto& custom = records[leafId];
        if (!prd.hasCustomHit || prd.ambiguousCustomHit ||
            prd.customLeaf != leafId || prd.customPrimitive != intersection.primitive_id ||
            prd.customDistance != intersection.distance) {
            return;
        }
        hit.mTFar = intersection.distance;
        hit.mPrimID = intersection.primitive_id;
        hit.mEmbreeGeomID = custom.mGeomID;
        hit.mEmbreeUserData = custom.mUserData;
        hit.mNgX = prd.customNormal.x;
        hit.mNgY = prd.customNormal.y;
        hit.mNgZ = prd.customNormal.z;
        hit.mU = prd.customUV.x;
        hit.mV = prd.customUV.y;
    }
    if (hit.mEmbreeGeomID == ~0u) return;
    path.mCount = instanceCount - 1;
    reinterpret_cast<device GPURayIsect*>(params.mIsOccludedBuf)[idx] = hit;
}

kernel
void __raygen_v3__base(constant MetalGPUParams &params [[buffer(0)]],
                    acceleration_structure<instancing> accel [[buffer(1)]],
                    ift_type_base intersection_functions [[buffer(2)]],
                    const __gpu_device__ void* hgData [[buffer(3)]],
                    device float3 *debug_buffer [[buffer(4)]],
                    uint gridIndex [[thread_position_in_grid]])
{
    raygen<acceleration_structure<instancing>,
           ift_type_base,
           intersector_type_base,
           false>
         (params, accel, intersection_functions, hgData, debug_buffer, gridIndex);
}

kernel
void __raygen_v3__im(constant MetalGPUParams &params [[buffer(0)]],
                  acceleration_structure<instancing, instance_motion> accel [[buffer(1)]],
                  ift_type_im intersection_functions [[buffer(2)]],
                  const __gpu_device__ void* hgData [[buffer(3)]],
                  device float3 *debug_buffer [[buffer(4)]],
                  uint gridIndex [[thread_position_in_grid]])
{
    raygen<acceleration_structure<instancing, instance_motion>,
           ift_type_im,
           intersector_type_im,
           true>
         (params, accel, intersection_functions, hgData, debug_buffer, gridIndex);
}

kernel
void __raygen_v3__pm(constant MetalGPUParams &params [[buffer(0)]],
                  acceleration_structure<instancing, primitive_motion> accel [[buffer(1)]],
                  ift_type_pm intersection_functions [[buffer(2)]],
                  const __gpu_device__ void* hgData [[buffer(3)]],
                  device float3 *debug_buffer [[buffer(4)]],
                  uint gridIndex [[thread_position_in_grid]])
{
    raygen<acceleration_structure<instancing, primitive_motion>,
           ift_type_pm,
           intersector_type_pm,
           true>
         (params, accel, intersection_functions, hgData, debug_buffer, gridIndex);
}

kernel
void __raygen_v3__im_pm(constant MetalGPUParams &params [[buffer(0)]],
                     acceleration_structure<instancing, instance_motion, primitive_motion> accel [[buffer(1)]],
                     ift_type_im_pm intersection_functions [[buffer(2)]],
                     const __gpu_device__ void* hgData [[buffer(3)]],
                     device float3 *debug_buffer [[buffer(4)]],
                     uint gridIndex [[thread_position_in_grid]])
{
    raygen<acceleration_structure<instancing, instance_motion, primitive_motion>,
           ift_type_im_pm,
           intersector_type_im_pm,
           true>
         (params, accel, intersection_functions, hgData, debug_buffer, gridIndex);
}

// First, we have the ray __intersection__ program for the triangle primitives.
// Closely adapted from the existing Moonray code or from Embree 3.9.


// Triangles

[[intersection(triangle, triangle_data, instancing, max_levels<MLI_MAX_LEVELS_COUNT>)]]
TriangleIntersectionResult
__intersection__triangle(const __gpu_device__ void* hgData [[buffer(0)]],
                         ray_data PerRayData &prd [[payload]],
                         bool isTriangleFrontFace [[front_facing]],
                         uint primIdx [[primitive_id]],
                         array_ref<uint> instanceIdx [[user_instance_id]])
{
    TriangleIntersectionResult result;
    result.accept = instancePathVisible(hgData, prd, instanceIdx) &&
        __anyhit__(hgData, prd, isTriangleFrontFace, primIdx, instanceIdx[instanceIdx.size() - 1]);
    result.continue_search = (prd.regular || prd.closestShadow) || !result.accept;
    return result;
}

[[intersection(triangle, triangle_data, instancing, max_levels<MLI_MAX_LEVELS_COUNT>, instance_motion)]]
TriangleIntersectionResult
__intersection__triangle_im(const __gpu_device__ void* hgData [[buffer(0)]],
                            ray_data PerRayData &prd [[payload]],
                            bool isTriangleFrontFace [[front_facing]],
                            uint primIdx [[primitive_id]],
                            array_ref<uint> instanceIdx [[user_instance_id]])
{
    TriangleIntersectionResult result;
    result.accept = instancePathVisible(hgData, prd, instanceIdx) &&
        __anyhit__(hgData, prd, isTriangleFrontFace, primIdx, instanceIdx[instanceIdx.size() - 1]);
    result.continue_search = (prd.regular || prd.closestShadow) || !result.accept;
    return result;
}


[[intersection(triangle, triangle_data, instancing, max_levels<MLI_MAX_LEVELS_COUNT>, primitive_motion)]]
TriangleIntersectionResult
__intersection__triangle_pm(const __gpu_device__ void* hgData [[buffer(0)]],
                            ray_data PerRayData &prd [[payload]],
                            bool isTriangleFrontFace [[front_facing]],
                            uint primIdx [[primitive_id]],
                            array_ref<uint> instanceIdx [[user_instance_id]])
{
    TriangleIntersectionResult result;
    result.accept = instancePathVisible(hgData, prd, instanceIdx) &&
        __anyhit__(hgData, prd, isTriangleFrontFace, primIdx, instanceIdx[instanceIdx.size() - 1]);
    result.continue_search = (prd.regular || prd.closestShadow) || !result.accept;
    return result;
}

[[intersection(triangle, triangle_data, instancing, max_levels<MLI_MAX_LEVELS_COUNT>, instance_motion, primitive_motion)]]
TriangleIntersectionResult
__intersection__triangle_im_pm(const __gpu_device__ void* hgData [[buffer(0)]],
                               ray_data PerRayData &prd [[payload]],
                               bool isTriangleFrontFace [[front_facing]],
                               uint primIdx [[primitive_id]],
                               array_ref<uint> instanceIdx [[user_instance_id]])
{
    TriangleIntersectionResult result;
    result.accept = instancePathVisible(hgData, prd, instanceIdx) &&
        __anyhit__(hgData, prd, isTriangleFrontFace, primIdx, instanceIdx[instanceIdx.size() - 1]);
    result.continue_search = (prd.regular || prd.closestShadow) || !result.accept;
    return result;
}


// Next, we have all of the ray __intersection__ programs for the Custom Primitives.
// These are closely adapted from the existing Moonray code or from Embree 3.9.


// Boxes

BoundingBoxIntersectionResult
intersectionBox(const __gpu_device__ void* hgData,
                ray_data PerRayData &prd,
                uint primIdx,
                const float3 rayOriginIn,
                const float3 rayDirIn,
                const float rayTnear,
                const float rayTfar,
                const uint instanceIdx)
{
    // See: lib/rendering/geom/prim/Box.cc::intersectFunc()
    BoundingBoxIntersectionResult result;
    result.continue_search = (prd.regular || prd.closestShadow);
    
    const HitGroupData __gpu_device__* data =
        (const HitGroupData __gpu_device__*)hgData + instanceIdx;
    const float xLength = data->u.box.mLength;
    const float yHeight = data->u.box.mHeight;
    const float zWidth = data->u.box.mWidth;

    const float3 rayOrigin = data->u.box.mP2L.transformPoint(rayOriginIn);
    const float3 rayDir = data->u.box.mP2L.transformVector(rayDirIn);

    const bool isSingleSided = data->mIsSingleSided;
    const bool isNormalReversed = data->mIsNormalReversed;
    const float3 minCoord = {-xLength * 0.5f, -yHeight * 0.5f, -zWidth * 0.5f};
    const float3 maxCoord = {xLength * 0.5f, yHeight * 0.5f, zWidth * 0.5f};

    float t0 = -FLOAT_MAX;
    float t1 = FLOAT_MAX;
    {
        const float invDirX = 1.f / rayDir.x;
        float tNearX = (minCoord.x - rayOrigin.x) * invDirX;
        float tFarX = (maxCoord.x - rayOrigin.x) * invDirX;
        // Note that tNearX or tFarX can be NaN if rayDir.x == 0 
        // and min/maxCoord.x == rayOrigin.x.  This is an indeterminate situation
        // where the ray lies entirely in the YZ plane and grazes the box at the
        // min/max X coordinate.  We make the simplification that the hit/miss
        // is "don't care" when this happens.
        // NaNs are OK in this logic because all comparisons with NaN are false,
        // so the code still does something defined, if inconsistent depending on which
        // values are NaN.
        if (tNearX > tFarX) {
            swapf(tNearX, tFarX);
        }
        t0 = tNearX > t0 ? tNearX : t0;
        t1 = tFarX < t1 ? tFarX : t1;
        if (t0 > t1) {
            result.accept = false;
            return result;
        }
    }
    {
        const float invDirY = 1.f / rayDir.y;
        float tNearY = (minCoord.y - rayOrigin.y) * invDirY;
        float tFarY = (maxCoord.y - rayOrigin.y) * invDirY;
        if (tNearY > tFarY) {
            swapf(tNearY, tFarY);
        }
        t0 = tNearY > t0 ? tNearY : t0;
        t1 = tFarY < t1 ? tFarY : t1;
        if (t0 > t1) {
            result.accept = false;
            return result;
        }
    }
    {
        const float invDirZ = 1.f / rayDir.z;
        float tNearZ = (minCoord.z - rayOrigin.z) * invDirZ;
        float tFarZ = (maxCoord.z - rayOrigin.z) * invDirZ;
        if (tNearZ > tFarZ) {
            swapf(tNearZ, tFarZ);
        }
        t0 = tNearZ > t0 ? tNearZ : t0;
        t1 = tFarZ < t1 ? tFarZ : t1;
        if (t0 > t1) {
            result.accept = false;
            return result;
        }
    }

    if (t0 > rayTfar || t1 < rayTnear) {
        result.accept = false;
        return result;
    }
    float tHit = t0;
    if (t0 < rayTnear || (isSingleSided && isNormalReversed)) {
        tHit = t1;
        if (tHit > rayTfar || (isSingleSided && !isNormalReversed)) {
            result.accept = false;
            return result;
        }
    }

    result.accept = __anyhit__(hgData, prd, true, primIdx, instanceIdx);
    result.distance = tHit;
    if (result.accept && (prd.regular || prd.closestShadow)) {
        const float3 pHit = rayOrigin + tHit * rayDir;
        const float3 edge = maxCoord * (1.f - 1e-5f);
        const float3 extent = maxCoord - minCoord;
        float3 ng(0.f);
        float2 uv;
        // Match Box::intersectFunc's priority at edges and corners.
        if (pHit.x < -edge.x || pHit.x > edge.x) {
            ng.x = copysign(1.f, pHit.x);
            uv = (pHit.yz - minCoord.yz) / extent.yz;
        } else if (pHit.y < -edge.y || pHit.y > edge.y) {
            ng.y = copysign(1.f, pHit.y);
            uv = (pHit.xz - minCoord.xz) / extent.xz;
        } else {
            ng.z = copysign(1.f, pHit.z);
            uv = (pHit.xy - minCoord.xy) / extent.xy;
        }
        recordCustomHit(prd, tHit, primIdx, instanceIdx, ng, uv);
    }
    return result;
}

[[intersection(bounding_box, triangle_data, instancing, max_levels<MLI_MAX_LEVELS_COUNT>)]]
BoundingBoxIntersectionResult
__intersection__box(const __gpu_device__ void* hgData [[buffer(0)]],
                    ray_data PerRayData &prd [[payload]],
                    uint primIdx [[primitive_id]],
                    const float3 rayOriginIn [[origin]],
                    const float3 rayDirIn [[direction]],
                    const float rayTnear [[min_distance]],
                    const float rayTfar [[max_distance]],
                    array_ref<uint> instanceIdx [[user_instance_id]])
{
    if (!instancePathVisible(hgData, prd, instanceIdx)) return {false, true, 0.f};
    return intersectionBox(hgData, prd, primIdx, rayOriginIn, rayDirIn, rayTnear, rayTfar, instanceIdx[instanceIdx.size() - 1]);
}

[[intersection(bounding_box, triangle_data, instancing, max_levels<MLI_MAX_LEVELS_COUNT>, instance_motion)]]
BoundingBoxIntersectionResult
__intersection__box_im(const __gpu_device__ void* hgData [[buffer(0)]],
                       ray_data PerRayData &prd [[payload]],
                       uint primIdx [[primitive_id]],
                       const float3 rayOriginIn [[origin]],
                       const float3 rayDirIn [[direction]],
                       const float rayTnear [[min_distance]],
                       const float rayTfar [[max_distance]],
                       array_ref<uint> instanceIdx [[user_instance_id]])
{
    if (!instancePathVisible(hgData, prd, instanceIdx)) return {false, true, 0.f};
    return intersectionBox(hgData, prd, primIdx, rayOriginIn, rayDirIn, rayTnear, rayTfar, instanceIdx[instanceIdx.size() - 1]);
}

[[intersection(bounding_box, triangle_data, instancing, max_levels<MLI_MAX_LEVELS_COUNT>, primitive_motion)]]
BoundingBoxIntersectionResult
__intersection__box_pm(const __gpu_device__ void* hgData [[buffer(0)]],
                       ray_data PerRayData &prd [[payload]],
                       uint primIdx [[primitive_id]],
                       const float3 rayOriginIn [[origin]],
                       const float3 rayDirIn [[direction]],
                       const float rayTnear [[min_distance]],
                       const float rayTfar [[max_distance]],
                       array_ref<uint> instanceIdx [[user_instance_id]])
{
    if (!instancePathVisible(hgData, prd, instanceIdx)) return {false, true, 0.f};
    return intersectionBox(hgData, prd, primIdx, rayOriginIn, rayDirIn, rayTnear, rayTfar, instanceIdx[instanceIdx.size() - 1]);
}

[[intersection(bounding_box, triangle_data, instancing,  max_levels<MLI_MAX_LEVELS_COUNT>, instance_motion, primitive_motion)]]
BoundingBoxIntersectionResult
__intersection__box_im_pm(const __gpu_device__ void* hgData [[buffer(0)]],
                          ray_data PerRayData &prd [[payload]],
                          uint primIdx [[primitive_id]],
                          const float3 rayOriginIn [[origin]],
                          const float3 rayDirIn [[direction]],
                          const float rayTnear [[min_distance]],
                          const float rayTfar [[max_distance]],
                          array_ref<uint> instanceIdx [[user_instance_id]])
{
    if (!instancePathVisible(hgData, prd, instanceIdx)) return {false, true, 0.f};
    return intersectionBox(hgData, prd, primIdx, rayOriginIn, rayDirIn, rayTnear, rayTfar, instanceIdx[instanceIdx.size() - 1]);
}


// Points

BoundingBoxIntersectionResult
intersectionPoints(__gpu_device__ void* hgData [[buffer(0)]],
                   ray_data PerRayData &prd,
                   const unsigned int primIdx,
                   const float3 rayOrg,
                   const float3 rayDir,
                   const float rayTmin,
                   const float rayTmax,
                   const uint instanceIdx,
                   const float time)
{
    BoundingBoxIntersectionResult result;
    result.continue_search = true;
    result.accept = false;
    // See: lib/rendering/geom/prim/Points.cc::intersectFunc()

    const HitGroupData __gpu_device__* data =
        (const HitGroupData __gpu_device__*)hgData + instanceIdx;

    const int motionSamplesCount = data->u.points.mMotionSamplesCount;
    float4 p4;
    if (motionSamplesCount == 1) {
        p4 = data->u.points.mPoints[primIdx]; // xyzr
    } else {
        const float sampleTime = (prd.regular || prd.closestShadow) ? clamp(time, 0.f, 1.f) : time;
        const float idxPlusT = sampleTime * (motionSamplesCount - 1);
        const unsigned int idx0 = static_cast<unsigned int>(idxPlusT);
        const unsigned int idx1 = min(idx0 + 1u, motionSamplesCount - 1u); // clamp to time = 1
        const float t = idxPlusT - static_cast<float>(idx0);
        const uint first = primIdx * motionSamplesCount + idx0;
        const uint second = primIdx * motionSamplesCount + idx1;
        const device float4& p0 = data->u.points.mPoints[first];
        const device float4& p1 = data->u.points.mPoints[second];
        if (prd.regular || prd.closestShadow) {
            // Points::getPosition uses this lerp order. Radius has no motion keys.
            p4 = float4((p1.xyz - p0.xyz) * t + p0.xyz, p0.w);
        } else {
            p4 = lerp(p0, p1, t);
        }
    }

    const float3 p = make_float3(p4);
    const float r = p4.w;
    const float r2 = r * r;

    const float3 v = p - rayOrg;
    if (dot(rayDir, v) < 0.f) {
        // ray is travelling away from sphere centre
        return result;
    }
    if (dot(v, v) < r2) {
        // ray origin is inside sphere
        return result;
    }

    const float3 dxv = cross(rayDir, v);
    const float d2 = dot(rayDir, rayDir);
    const float D = d2 * r2 - dot(dxv, dxv);
    if (D < 0.f) {
        // no intersections
        return result;
    }

    const float Q = sqrtf(D);
    const float3 dxdxv = cross(rayDir, dxv);
    float3 Ng = (dxdxv - Q * rayDir) / d2;
    const float t = length(v + Ng) * ((prd.regular || prd.closestShadow) ? rsqrt(d2) : 1.f);
    if (rayTmin < t && t < rayTmax) {
        result.distance = t;
        result.accept = __anyhit__(hgData, prd, true, primIdx, instanceIdx);
        result.continue_search = (prd.regular || prd.closestShadow) || !result.accept;
        if (result.accept && (prd.regular || prd.closestShadow)) {
            if (prd.needPointMotion && (!prd.hasCustomHit || t < prd.customDistance)) {
                // Capture the same center keys as Points::postIntersect while
                // the callback owns the point buffer and primitive index.
                const uint base = primIdx * motionSamplesCount;
                prd.pointCenter = data->u.points.mPoints[base].xyz;
                prd.pointDelta = 0.f;
                if (motionSamplesCount > 1) {
                    prd.pointDelta = data->u.points.mPoints[base + 1].xyz - prd.pointCenter;
                    prd.pointCenter += time * prd.pointDelta;
                }
            }
            recordCustomHit(prd, t, primIdx, instanceIdx, Ng / r, float2(0.f));
        }
    }
    
    return result;
}

[[intersection(bounding_box, triangle_data, instancing, max_levels<MLI_MAX_LEVELS_COUNT>)]]
BoundingBoxIntersectionResult
__intersection__points(__gpu_device__ void* hgData [[buffer(0)]],
                       ray_data PerRayData &prd [[payload]],
                       const unsigned int primIdx [[primitive_id]],
                       const float3 rayOrg [[origin]],
                       const float3 rayDir [[direction]],
                       const float rayTmin [[min_distance]],
                       const float rayTmax [[max_distance]],
                       array_ref<uint> instanceIdx [[user_instance_id]])
{
    if (!instancePathVisible(hgData, prd, instanceIdx)) return {false, true, 0.f};
    return intersectionPoints(hgData, prd, primIdx, rayOrg, rayDir, rayTmin, rayTmax, instanceIdx[instanceIdx.size() - 1], 0.0f);
}

[[intersection(bounding_box, triangle_data, instancing, max_levels<MLI_MAX_LEVELS_COUNT>, instance_motion)]]
BoundingBoxIntersectionResult
__intersection__points_im(__gpu_device__ void* hgData [[buffer(0)]],
                          ray_data PerRayData &prd [[payload]],
                          const unsigned int primIdx [[primitive_id]],
                          const float3 rayOrg [[origin]],
                          const float3 rayDir [[direction]],
                          const float rayTmin [[min_distance]],
                          const float rayTmax [[max_distance]],
                          array_ref<uint> instanceIdx [[user_instance_id]])
{
    if (!instancePathVisible(hgData, prd, instanceIdx)) return {false, true, 0.f};
    return intersectionPoints(hgData, prd, primIdx, rayOrg, rayDir, rayTmin, rayTmax, instanceIdx[instanceIdx.size() - 1], 0.0f);
}

[[intersection(bounding_box, triangle_data, instancing, max_levels<MLI_MAX_LEVELS_COUNT>, primitive_motion)]]
BoundingBoxIntersectionResult
__intersection__points_pm(__gpu_device__ void* hgData [[buffer(0)]],
                          ray_data PerRayData &prd [[payload]],
                          const unsigned int primIdx [[primitive_id]],
                          const float3 rayOrg [[origin]],
                          const float3 rayDir [[direction]],
                          const float rayTmin [[min_distance]],
                          const float rayTmax [[max_distance]],
                          array_ref<uint> instanceIdx [[user_instance_id]],
                          const float time [[time]])
{
    if (!instancePathVisible(hgData, prd, instanceIdx)) return {false, true, 0.f};
    return intersectionPoints(hgData, prd, primIdx, rayOrg, rayDir, rayTmin, rayTmax, instanceIdx[instanceIdx.size() - 1], time);
}

[[intersection(bounding_box, triangle_data, instancing, max_levels<MLI_MAX_LEVELS_COUNT>, instance_motion, primitive_motion)]]
BoundingBoxIntersectionResult
__intersection__points_im_pm(__gpu_device__ void* hgData [[buffer(0)]],
                             ray_data PerRayData &prd [[payload]],
                             const unsigned int primIdx [[primitive_id]],
                             const float3 rayOrg [[origin]],
                             const float3 rayDir [[direction]],
                             const float rayTmin [[min_distance]],
                             const float rayTmax [[max_distance]],
                             array_ref<uint> instanceIdx [[user_instance_id]],
                             const float time [[time]])
{
    if (!instancePathVisible(hgData, prd, instanceIdx)) return {false, true, 0.f};
    return intersectionPoints(hgData, prd, primIdx, rayOrg, rayDir, rayTmin, rayTmax, instanceIdx[instanceIdx.size() - 1], time);
}


// Spheres

float spherePhi(thread float3& point, float radius, bool regular)
{
    if (regular) {
        // Sphere::intersectFunc refines the point before testing the clipping planes.
        point *= radius / length(point);
        if (point.x == 0.f && point.y == 0.f) point.x = 1e-5f * radius;
    } else if (point.x == 0.f && point.y == 0.f) {
        return 0.f;
    }
    const float phi = atan2f(point.y, point.x);
    return phi < 0.f ? phi + 2.f * M_PI_F : phi;
}

BoundingBoxIntersectionResult
intersectionSphere(__gpu_device__ void* hgData,
                   ray_data PerRayData &prd,
                   const unsigned int primIdx,
                   const float3 rayOriginIn,
                   const float3 rayDirIn,
                   const float rayTmin,
                   const float rayTmax,
                   const uint instanceIdx,
                   const float time)
{
    BoundingBoxIntersectionResult result;
    result.continue_search = (prd.regular || prd.closestShadow);
    result.accept = false;

    // See: lib/rendering/geom/prim/Sphere.cc::intersectFunc()

    const HitGroupData __gpu_device__* data =
        (const HitGroupData __gpu_device__*)hgData + instanceIdx;

    const float3 rayOrg = data->u.sphere.mP2L.transformPoint(rayOriginIn);
    const float3 rayDir = data->u.sphere.mP2L.transformVector(rayDirIn);

    const bool isSingleSided = data->mIsSingleSided;
    const bool isNormalReversed = data->mIsNormalReversed;
    const float radius = data->u.sphere.mRadius;

    // compute quadratic sphere coefficients
    const float A = dot(rayDir, rayDir);
    const float B = dot(rayOrg, rayDir);
    // Note all the 0.5 and 2 and 4 terms can (and have) been removed as they cancel
    const float C = dot(rayOrg, rayOrg) - radius * radius;
    // solve quadratic equation for t values
    float D;
    if (prd.regular || prd.closestShadow) {
        const float radialDistance = length(rayOrg - (B / A) * rayDir);
        if (radius < radialDistance) return result;
        D = A * (radius + radialDistance) * (radius - radialDistance);
    } else {
        D = B * B - A * C;
        if (D < 0.f) return result;
    }
    const float rootDiscrim = sqrtf(D);
    float q = (B < 0.0f ? rootDiscrim : -rootDiscrim) - B;
    float t0 = q / A;
    float t1 = C / q;
    if (t0 > t1) {
        swapf(t0, t1);
    }

    // compute intersection distance along ray
    if (t0 > rayTmax || t1 < rayTmin) {
        return result;
    }
    float tHit = t0;
    if (t0 < rayTmin || (isSingleSided && isNormalReversed)) {
        tHit = t1;
        if (tHit > rayTmax || (isSingleSided && !isNormalReversed)) {
            return result;
        }
    }
    // compute hit position and phi
    float3 pHit = rayOrg + tHit * rayDir;

    float phi = spherePhi(pHit, radius, (prd.regular || prd.closestShadow));

    float zMin = data->u.sphere.mZMin;
    float zMax = data->u.sphere.mZMax;
    float phiMax = data->u.sphere.mPhiMax;
    // test sphere intersection against clipping parameters
    if (pHit.z < zMin || pHit.z > zMax || phi > phiMax) {
        if (tHit == t1) {
            return result;
        }
        if (t1 > rayTmax || (isSingleSided && !isNormalReversed)) {
            return result;
        }
        tHit = t1;
        pHit = rayOrg + tHit * rayDir;

        phi = spherePhi(pHit, radius, (prd.regular || prd.closestShadow));

        if (pHit.z < zMin || pHit.z > zMax || phi > phiMax) {
            return result;
        }
    }

    result.distance = tHit;
    result.accept = __anyhit__(hgData, prd, true, primIdx, instanceIdx);
    if (result.accept && (prd.regular || prd.closestShadow)) {
        // Embree puts the refined local hit point in Ng and the azimuth in u.
        recordCustomHit(prd, tHit, primIdx, instanceIdx, pHit, float2(phi, 0.f));
    }

    return result;
}

[[intersection(bounding_box, triangle_data, instancing, max_levels<MLI_MAX_LEVELS_COUNT>)]]
BoundingBoxIntersectionResult
__intersection__sphere(__gpu_device__ void* hgData [[buffer(0)]],
                       ray_data PerRayData &prd [[payload]],
                       const unsigned int primIdx [[primitive_id]],
                       const float3 rayOriginIn [[origin]],
                       const float3 rayDirIn [[direction]],
                       const float rayTmin [[min_distance]],
                       const float rayTmax [[max_distance]],
                       array_ref<uint> instanceIdx [[user_instance_id]])
{
    if (!instancePathVisible(hgData, prd, instanceIdx)) return {false, true, 0.f};
    return intersectionSphere(hgData, prd, primIdx, rayOriginIn, rayDirIn, rayTmin, rayTmax, instanceIdx[instanceIdx.size() - 1], 0.0f);
}

[[intersection(bounding_box, triangle_data, instancing, max_levels<MLI_MAX_LEVELS_COUNT>, instance_motion)]]
BoundingBoxIntersectionResult
__intersection__sphere_im(__gpu_device__ void* hgData [[buffer(0)]],
                          ray_data PerRayData &prd [[payload]],
                          const unsigned int primIdx [[primitive_id]],
                          const float3 rayOriginIn [[origin]],
                          const float3 rayDirIn [[direction]],
                          const float rayTmin [[min_distance]],
                          const float rayTmax [[max_distance]],
                          array_ref<uint> instanceIdx [[user_instance_id]])
{
    if (!instancePathVisible(hgData, prd, instanceIdx)) return {false, true, 0.f};
    return intersectionSphere(hgData, prd, primIdx, rayOriginIn, rayDirIn, rayTmin, rayTmax, instanceIdx[instanceIdx.size() - 1], 0.0f);
}

[[intersection(bounding_box, triangle_data, instancing, max_levels<MLI_MAX_LEVELS_COUNT>, primitive_motion)]]
BoundingBoxIntersectionResult
__intersection__sphere_pm(__gpu_device__ void* hgData [[buffer(0)]],
                          ray_data PerRayData &prd [[payload]],
                          const unsigned int primIdx [[primitive_id]],
                          const float3 rayOriginIn [[origin]],
                          const float3 rayDirIn [[direction]],
                          const float rayTmin [[min_distance]],
                          const float rayTmax [[max_distance]],
                          array_ref<uint> instanceIdx [[user_instance_id]],
                          const float time [[time]])
{
    if (!instancePathVisible(hgData, prd, instanceIdx)) return {false, true, 0.f};
    return intersectionSphere(hgData, prd, primIdx, rayOriginIn, rayDirIn, rayTmin, rayTmax, instanceIdx[instanceIdx.size() - 1], time);
}

[[intersection(bounding_box, triangle_data, instancing, max_levels<MLI_MAX_LEVELS_COUNT>, instance_motion, primitive_motion)]]
BoundingBoxIntersectionResult
__intersection__sphere_im_pm(__gpu_device__ void* hgData [[buffer(0)]],
                             ray_data PerRayData &prd [[payload]],
                             const unsigned int primIdx [[primitive_id]],
                             const float3 rayOriginIn [[origin]],
                             const float3 rayDirIn [[direction]],
                             const float rayTmin [[min_distance]],
                             const float rayTmax [[max_distance]],
                             array_ref<uint> instanceIdx [[user_instance_id]],
                             const float time [[time]])
{
    if (!instancePathVisible(hgData, prd, instanceIdx)) return {false, true, 0.f};
    return intersectionSphere(hgData, prd, primIdx, rayOriginIn, rayDirIn, rayTmin, rayTmax, instanceIdx[instanceIdx.size() - 1], time);
}

// The renderer that keeps whole light paths on the GPU
#include "native/Native.metal.h"
