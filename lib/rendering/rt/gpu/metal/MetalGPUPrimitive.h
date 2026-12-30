// Copyright 2023-2024 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <Metal/Metal.h>
#include <simd/simd.h>
#include "MetalGPUBuffer.h"
#include "MetalGPUMath.h"
#include "MetalGPUShadowLinking.h"

using namespace simd;

#include <array>
#include <memory>
#include <vector>

namespace moonray {
namespace rt {

static const int GPU_MOTION_NONE = 0;
static const int GPU_MOTION_INSTANCES = 1;
static const int GPU_MOTION_PRIMITIVES = 2;

// The host-side representation of the geometric primitives in the scene.
// Typically this is a few parameters and a set of buffers that live on the
// GPU (as it is up to the host to manage the GPU memory.)

class MetalGPUPrimitive
{
public:
    MetalGPUPrimitive(id<MTLDevice> context):
        mAssignmentIds(context),
        mShadowLinkReceivers(context),
        mShadowLinkLights(context) {}
    virtual ~MetalGPUPrimitive() {}

    std::string mName;
    float3 mBounds[2];
    unsigned int mInputFlags;
    bool mIsSingleSided;
    bool mIsNormalReversed;
    bool mVisibleShadow;
    unsigned mVisibility = 0;
    unsigned mGeomID = 0;
    intptr_t mUserData = 0;
    bool mVolume = false;

    // per sub-primitive (or just one item if no sub-primitives)
    MetalGPUBuffer<int> mAssignmentIds;

    MetalGPUBuffer<ShadowLinkLight> mShadowLinkLights;
    MetalGPUBuffer<ShadowLinkReceiver> mShadowLinkReceivers;
};

// Basic triangle mesh geometry.  Each triangle has 3 verts.  Moonray quads
// have been tessellated into tris.
// Triangle meshes are hardware accelerated and do not have intersection programs.

// The structure of a mesh, found again by what is in the mesh
struct MetalGPUTriangleStructure
{
    using Key = std::array<uint64_t, 4>;

    MetalGPUTriangleStructure(id<MTLAccelerationStructure> accel) : mAccel([accel retain]) {}
    ~MetalGPUTriangleStructure() { [mAccel release]; }
    MetalGPUTriangleStructure(const MetalGPUTriangleStructure&) = delete;
    MetalGPUTriangleStructure& operator=(const MetalGPUTriangleStructure&) = delete;

    static std::shared_ptr<MetalGPUTriangleStructure> find(const Key& key);
    /// One in use with the same faces but other points, best one that can be moved
    static std::shared_ptr<MetalGPUTriangleStructure> findShape(const Key& key);

    /// Some points of the mesh the boxes were made for
    static std::vector<float3> samplePoints(const float3* vertices, size_t count);
    /// Whether the points are where the boxes still fit them: moved, but not turned or bent much
    bool canMoveTo(const std::vector<float3>& points) const;
    static void add(const Key& key, const std::shared_ptr<MetalGPUTriangleStructure>& structure);

    const id<MTLAccelerationStructure> mAccel;
    std::vector<float3> mPoints;    // empty if it cannot be moved
};

class MetalGPUTriMesh : public MetalGPUPrimitive
{
public:
    MetalGPUTriMesh(id<MTLDevice> context):
        MetalGPUPrimitive(context),
        mVertices(context),
        mIndices(context) {}

    MetalGPUBuffer<float3>          mVertices;
    // We need to keep a pointer to each motion sample's vertex buffer. If there is no motion blur, both pointers
    // will point to the same buffer.
    std::array<uint64_t, 2>    mVerticesPtrs;
    size_t                     mNumVertices;

    MetalGPUBuffer<unsigned int>    mIndices;
    size_t                     mNumFaces;

    bool mQuad = false;
    bool                       mEnableMotionBlur;

    MetalGPUTriangleStructure::Key getKey() const;
    std::shared_ptr<MetalGPUTriangleStructure> mStructure;
    std::vector<float3> mStructurePoints;      // for mStructure, while it is made
};

// Linear or BSpline round curves.  This is supported as a built-in type by Optix 7.1,
// thus they do not need an intersection program specified.

class MetalGPURoundCurves : public MetalGPUPrimitive
{
public:
    MetalGPURoundCurves(id<MTLDevice> context):
        MetalGPUPrimitive(context),
        mIndices(context),
        mVertices(context),
        mWidths(context) {}
    MTLCurveType mSubType;
    MTLCurveBasis mType;

    int mMotionSamplesCount; // 1 or 2 - a current limitation of RoundCurves

    // each index points to the first control point in a curve segment
    MetalGPUBuffer<unsigned int> mIndices;

    int mNumControlPoints;
    // We need to keep a pointer to each motion sample's vertex buffer. If there is no motion blur, both pointers
    // will point to the same buffer.
    std::array<uint64_t, 2> mVerticesPtrs;
    MetalGPUBuffer<float3> mVertices;
    std::array<uint64_t, 2> mWidthsPtrs;
    MetalGPUBuffer<float> mWidths; // radius, but Optix calls it width
};

// Custom primitives for non-trimesh geometry.  These have custom intersection
// programs on the GPU.  You cannot mix trimeshes and custom primitives in the
// same traversable (BVH) so they are treated separately throughout the GPU code.

class MetalGPUCustomPrimitive : public MetalGPUPrimitive
{
public:
    MetalGPUCustomPrimitive(id<MTLDevice> context):
        MetalGPUPrimitive(context) {}
    virtual ~MetalGPUCustomPrimitive() {}

    // Optix/Metal needs the Aabb(s) to put the custom primitive into the BVH.
    // If this is something simple like a sphere, there are no sub-primitives and
    // aabbs.size() == 1.  If it is a set of points, there is a separate Aabb
    // for each point as each sub-primitive may land in a different BVH node.
    virtual void getPrimitiveAabbs(std::vector<OptixAabb>* aabbs) const = 0;

    // Metal uses this offset to index into the intersection_function_table to
    // call the correct kernel function to perform the intersection check
    virtual int getFuncTableOffset() const = 0;

    // Metal must know which types of acceleration structures are present in the
    // acceleration structure, so that the correct __raygen__ and  intersection
    // function tables are used against it
    virtual void hasMotionBlur(uint32_t *flags) const = 0;
    
    // Custom primitives hold onto the host-side geometry for a while so the
    // getPrimitiveAabbs() function can compute aabbs.  After the BVH is built
    // we can free this memory.
    virtual void freeHostMemory() {}
};

class MetalGPUBox : public MetalGPUCustomPrimitive
{
public:
    MetalGPUBox(id<MTLDevice> context) : MetalGPUCustomPrimitive(context) {}

    void getPrimitiveAabbs(std::vector<OptixAabb>* aabbs) const override;
    int getFuncTableOffset() const override;
    void hasMotionBlur(uint32_t *flags) const override {}

    MetalGPUXform mL2P;  // Local to Primitive
    MetalGPUXform mP2L;  // Primitive to Local
    float mLength;
    float mHeight;
    float mWidth;
};

class MetalGPUCurve : public MetalGPUCustomPrimitive
{
public:
    MetalGPUCurve(id<MTLDevice> context)
        : MetalGPUCustomPrimitive(context)
        , mIndices(context)
        , mControlPoints(context)
        , mSpanSt(context)
        , mScatterTag(context) {}

    void getPrimitiveAabbs(std::vector<OptixAabb>* aabbs) const override;
    int getFuncTableOffset() const override;
    // The custom acceleration structure uses bounds swept across the shutter.
    void hasMotionBlur(uint32_t*) const override {}
    void freeHostMemory() override;

    bool mExplicitFrame = false;
    float mRayEpsilon = 0.f;
    unsigned int mSegmentsPerCurve;
    unsigned int mBasis;  // CURVE_BEZIER, CURVE_BSPLINE, CURVE_LINEAR
    bool mRound;

    // Number of motion samples for motion blur.  1 = no motion blur.
    int mMotionSamplesCount;

    // Host-side copy of the curve indices
    std::vector<unsigned int> mHostIndices;

    int mNumControlPoints;
    // Host-side copy of the control points
    // Control points are XYZ and radius
    std::vector<float4> mHostControlPoints;

    // GPU-side copy of the indices
    MetalGPUBuffer<unsigned int> mIndices;

    // GPU-side copy of the control points
    MetalGPUBuffer<float4> mControlPoints;
    MetalGPUBuffer<float2> mSpanSt;
    MetalGPUBuffer<float4> mScatterTag;
    unsigned mScatterSamples = 0;
    unsigned mScatterBasis = 0;
};

class MetalGPUPoints : public MetalGPUCustomPrimitive
{
public:
    bool mExplicitFrame = false;
    MetalGPUPoints(id<MTLDevice> context) :
        MetalGPUCustomPrimitive(context),
        mPoints(context) {}

    void getPrimitiveAabbs(std::vector<OptixAabb>* aabbs) const override;
    // getPrimitiveAabbs encloses all center keys. Unlike moving triangles
    // this custom primitive needs only ray time, never a motion BLAS.
    void hasMotionBlur(uint32_t*) const override {}
    int getFuncTableOffset() const override;
    void freeHostMemory() override;

    // Number of motion samples for motion blur.  1 = no motion blur.
    int mMotionSamplesCount;

    // Points are XYZ and radius
    std::vector<float4> mHostPoints;

    // GPU-side copy of the points
    MetalGPUBuffer<float4> mPoints;
};

class MetalGPUSphere : public MetalGPUCustomPrimitive
{
public:
    MetalGPUSphere(id<MTLDevice> context) : MetalGPUCustomPrimitive(context) {}

    void getPrimitiveAabbs(std::vector<OptixAabb>* aabbs) const override;
    void hasMotionBlur(uint32_t *flags) const override {}
    int getFuncTableOffset() const override;

    MetalGPUXform mL2P;  // Local to Primitive
    MetalGPUXform mP2L;  // Primitive to Local
    float mRadius;
    float mPhiMax;
    float mZMin;
    float mZMax;
};

} // namespace rt
} // namespace moonray

