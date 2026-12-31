// Copyright 2023-2024 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#include "NativeMediaPolicy.h"

#include "MetalGPUAccelerator.h"
#include "Math2MetalGPUMath.h"
#include "NativeConvexVolume.h"
#include "native/NativeGeometryTrials.h"
#include "native/NativePointCoordinates.h"
#include <moonray/rendering/rt/EmbreeAccelerator.h>
#include <scene_rdl2/scene/rdl2/VisibilityFlags.h>
#include <chrono>
#include <cmath>
#include <unordered_map>

#include <moonray/rendering/geom/PolygonMesh.h>
#include <moonray/rendering/geom/PrimitiveVisitor.h>
#include <moonray/rendering/geom/ProceduralLeaf.h>
#include <moonray/rendering/geom/SubdivisionMesh.h>
#include <moonray/rendering/geom/Types.h>
#include <moonray/rendering/geom/prim/Box.h>
#include <moonray/rendering/geom/prim/BVHHandle.h>
#include <moonray/rendering/geom/prim/CubicSpline.h>
#include <moonray/rendering/geom/prim/Curves.h>
#include <moonray/rendering/geom/prim/Instance.h>
#include <moonray/rendering/shading/InstanceAttributes.h>
#include <array>
#include <cstring>
#include <moonray/rendering/geom/prim/Mesh.h>
#include <moonray/rendering/geom/prim/OpenSubdivMesh.h>
#include <moonray/rendering/geom/prim/Points.h>
#include <moonray/rendering/geom/prim/PolyMesh.h>
#include <moonray/rendering/geom/prim/Primitive.h>
#include <moonray/rendering/geom/prim/PrimitivePrivateAccess.h>
#include <moonray/rendering/geom/prim/Sphere.h>
#include <moonray/rendering/geom/prim/VdbVolume.h>
#include <moonray/rendering/rt/AcceleratorUtils.h>
#include <moonray/rendering/rt/gpu/metal/native/NativeTypes.h>
#include <scene_rdl2/render/util/BitUtils.h>
#include <scene_rdl2/render/util/GetEnv.h>

#include <Metal/Metal.h>

using namespace moonray::geom;

namespace moonray {
namespace rt {


// Optix will call this callback for information / error messages.
// Phase 2 needs a CPU comparison of primary and shadow hits before admission.
constexpr bool kTestNativeCurves = false;
constexpr bool kTestCurveScatterTag = false;

static void optixMessageCallback(unsigned int level,
                                 const char *tag,
                                 const char *message,
                                 void *)
{
    scene_rdl2::logging::Logger::info("GPU: ", message);
}


#include "MetalGPUCurveAttributes.h"

class MetalGPUBVHBuilder : public geom::PrimitiveVisitor
{
public:
    // Extremely similar to EmbreeAccelerator.cc BVHBuilder.  This is intentional so
    // it behaves the same and is easy to maintain and debug.

    MetalGPUBVHBuilder(id<MTLDevice> context,
                  bool allowUnsupportedFeatures,
                  const scene_rdl2::rdl2::Layer* layer,
                  const scene_rdl2::rdl2::Geometry* geometry,
                  MetalGPUPrimitiveGroup* parentGroup,
                  SharedGroupMap& groups) :
        mContext(context),
        mAllowUnsupportedFeatures(allowUnsupportedFeatures),
        mFailed(false),
        mLayer(layer),
        mGeometry(geometry),
        mParentGroup(parentGroup),
        mSharedGroups(groups) {}

    virtual void visitCurves(geom::Curves& curves) override
    {
        if (mFailed) return;

        if (!kTestNativeCurves) {
            mFailed = true;
            mWhyFailed = "Metal curve shadows differ from Embree. Rendering curves on CPU.";
            return;
        }

        const auto* primitive = geom::internal::PrimitivePrivateAccess::getPrimitiveImpl(&curves);
        MNRY_ASSERT_REQUIRE(primitive && primitive->getType() == geom::internal::Primitive::CURVES);
        const auto& segments = *static_cast<const geom::internal::Curves*>(primitive);
        const bool round = curves.getCurvesSubType() == geom::Curves::SubType::ROUND;
        const bool flat = curves.getCurvesSubType() == geom::Curves::SubType::RAY_FACING;
        if ((!round && !flat) || segments.getMotionSamplesCount() > 2) {
            mFailed = true;
            mWhyFailed = "Metal supports flat and round curves with up to two motion keys. Rendering other curves on CPU.";
            return;
        }
        createCurves(segments, curves.getCurvesType(), curves.getTessellationRate(), round);
    }

    virtual void visitPoints(geom::Points& p) override
    {
        if (mFailed) {
            return;
        }

        geom::internal::Primitive* pImpl =
            geom::internal::PrimitivePrivateAccess::getPrimitiveImpl(&p);
        MNRY_ASSERT_REQUIRE(pImpl != nullptr);
        MNRY_ASSERT_REQUIRE(pImpl->getType() == geom::internal::Primitive::QUADRIC);
        const auto pPoints = static_cast<const geom::internal::Points*>(pImpl);

        createPoints(*pPoints);
    }

    virtual void visitPolygonMesh(geom::PolygonMesh& p) override
    {
        if (mFailed) {
            return;
        }

        geom::internal::Primitive* pImpl =
            geom::internal::PrimitivePrivateAccess::getPrimitiveImpl(&p);
        MNRY_ASSERT_REQUIRE(pImpl != nullptr);
        MNRY_ASSERT_REQUIRE(pImpl->getType() == geom::internal::Primitive::POLYMESH);
        const auto pMesh = static_cast<geom::internal::Mesh*>(pImpl);

        createPolyMesh(*pMesh);
    }

    virtual void visitSphere(geom::Sphere& s) override
    {
        if (mFailed) {
            return;
        }

        geom::internal::Primitive* pImpl =
            geom::internal::PrimitivePrivateAccess::getPrimitiveImpl(&s);
        MNRY_ASSERT_REQUIRE(pImpl != nullptr);
        MNRY_ASSERT_REQUIRE(pImpl->getType() == geom::internal::Primitive::QUADRIC);
        const auto pSphere = static_cast<geom::internal::Sphere*>(pImpl);

        createSphere(*pSphere);
    }

    virtual void visitBox(geom::Box& b) override
    {
        if (mFailed) {
            return;
        }

        geom::internal::Primitive* pImpl =
            geom::internal::PrimitivePrivateAccess::getPrimitiveImpl(&b);
        MNRY_ASSERT_REQUIRE(pImpl != nullptr);
        MNRY_ASSERT_REQUIRE(pImpl->getType() == geom::internal::Primitive::QUADRIC);
        const auto pBox = static_cast<const geom::internal::Box*>(pImpl);

        createBox(*pBox);
    }

    virtual void visitSubdivisionMesh(geom::SubdivisionMesh& s) override
    {
        if (mFailed) {
            return;
        }

        geom::internal::Primitive* pImpl =
            geom::internal::PrimitivePrivateAccess::getPrimitiveImpl(&s);
        MNRY_ASSERT_REQUIRE(pImpl != nullptr);
        MNRY_ASSERT_REQUIRE(pImpl->getType() == geom::internal::Primitive::POLYMESH);
        const auto pMesh = static_cast<geom::internal::Mesh*>(pImpl);

        createPolyMesh(*pMesh);
    }

    virtual void visitPrimitiveGroup(geom::PrimitiveGroup& pg) override
    {
        if (mFailed) {
            return;
        }

        // Recursively travel down scene graph (we may have primitive groups,
        // instances, regular primitives inside each primitive group).

        // Like EmbreeAccelerator.cc::visitPrimitiveGroup(), we do not run parallel here.
        // See that function for explanation.
        bool isParallel = false;
        pg.forEachPrimitive(*this, isParallel);
    }

    virtual void visitTransformedPrimitive(geom::TransformedPrimitive& t) override
    {
        if (mFailed) {
            return;
        }

        t.getPrimitive()->accept(*this);
    }

    virtual void visitInstance(geom::Instance& i) override
    {
        if (mFailed) {
            return;
        }

        const auto& ref = i.getReference();
        // visit the referenced Primitive if it's not visited yet
        if (mSharedGroups.insert(std::make_pair(ref, nullptr)).second) {
            MetalGPUPrimitiveGroup *group = new MetalGPUPrimitiveGroup(mContext);
            MetalGPUBVHBuilder builder(mContext, mAllowUnsupportedFeatures, mLayer, mGeometry, group, mSharedGroups);
            ref->getPrimitive()->accept(builder);
            // mark the BVH representation of referenced primitive (group)
            // has been correctly constructed so that all the instances
            // reference it can start accessing it
            mSharedGroups[ref] = group;
            for (const auto& msg : builder.warningMsgs()) {
                logWarningMsg(msg);
            }
            if (builder.hasFailed()) {
                mFailed = true;
                mWhyFailed = builder.whyFailed();
                return;
            }
        }
        // wait for the first visited instance to construct the shared scene
        SharedGroupMap::const_iterator it = mSharedGroups.find(ref);
        while (it == mSharedGroups.end() || !it->second) {
            it = mSharedGroups.find(ref);
        }
        auto pImpl = geom::internal::PrimitivePrivateAccess::getPrimitiveImpl(&i);
        MNRY_ASSERT_REQUIRE(pImpl != nullptr);
        MNRY_ASSERT_REQUIRE(pImpl->getType() == geom::internal::Primitive::INSTANCE);
        auto pInstance = static_cast<geom::internal::Instance*>(pImpl);

        createInstance(*pInstance, mSharedGroups[ref]);
    }

    virtual void visitVdbVolume(geom::VdbVolume& v) override
    {
        if (mFailed) {
            return;
        }

        geom::internal::Primitive* pImpl =
            geom::internal::PrimitivePrivateAccess::getPrimitiveImpl(&v);
        MNRY_ASSERT_REQUIRE(pImpl != nullptr);
        MNRY_ASSERT_REQUIRE(pImpl->getType() == geom::internal::Primitive::VDB_VOLUME);
        const auto pVolume = static_cast<geom::internal::VdbVolume*>(pImpl);

        if (!pVolume->isEmpty()) {
            // Native Metal reads the density tree. Regular Metal rays still
            // leave volumes to Embree's separate volume traversal.
            mParentGroup->mVdbVolumes.push_back(pVolume);
        }
    }

    const std::vector<std::string>& warningMsgs() const { return mWarningMsgs; }

    bool hasFailed() const { return mFailed; }
    std::string whyFailed() const { return mWhyFailed; }

private:
    void logWarningMsg(const std::string& msg);

    void createBox(const geom::internal::Box& geomBox);

    void createCurves(const geom::internal::Curves& geomCurves,
                      const geom::Curves::Type curvesType,
                      const int tessellationRate, bool round);

    void createRoundCurves(const geom::internal::Curves& geomCurves,
                           const geom::Curves::Type curvesType,
                           const geom::Curves::SubType curvesSubType);

    void createPoints(const geom::internal::Points& geomPoints);

    void createPolyMesh(const geom::internal::Mesh& geomMesh);

    void createSphere(const geom::internal::Sphere& geomSphere);

    void createInstance(const geom::internal::Instance& instance,
                        MetalGPUPrimitiveGroup* group);

    unsigned int resolveVisibilityMask(const geom::internal::NamedPrimitive& np) const;

    bool getShadowLinkingLights(const geom::internal::NamedPrimitive& np,
                                MetalGPUBuffer<ShadowLinkLight>& lightsBuf) const;

    bool getShadowLinkingReceivers(const geom::internal::NamedPrimitive& np,
                                   MetalGPUBuffer<ShadowLinkReceiver>& receiversBuf) const;

    bool mAllowUnsupportedFeatures;
    std::vector<std::string> mWarningMsgs;
    id<MTLDevice> mContext;
    bool mFailed;
    std::string mWhyFailed;
    const scene_rdl2::rdl2::Layer* mLayer;
    const scene_rdl2::rdl2::Geometry* mGeometry;
    MetalGPUPrimitiveGroup* mParentGroup;
    SharedGroupMap& mSharedGroups;
};

void
MetalGPUBVHBuilder::logWarningMsg(const std::string& msg)
{
    for (auto& prevMsg : mWarningMsgs) {
        if (msg == prevMsg) {
            // only log a particular warning message once
            return;
        }
    }
    mWarningMsgs.push_back(msg);
}

void
MetalGPUBVHBuilder::createBox(const geom::internal::Box& geomBox)
{
    MetalGPUBox* gpuBox = new MetalGPUBox(mContext);
    mParentGroup->mCustomPrimitives.push_back(gpuBox);

    // Boxes only have one motion sample

    gpuBox->mInputFlags = 0;
    gpuBox->mIsSingleSided = geomBox.getIsSingleSided();
    gpuBox->mIsNormalReversed = geomBox.getIsNormalReversed();
    gpuBox->mVisibility = resolveVisibilityMask(geomBox);
    gpuBox->mVisibleShadow = gpuBox->mVisibility & scene_rdl2::rdl2::SHADOW;
    gpuBox->mGeomID = geomBox.mEmbreeGeomID;
    gpuBox->mUserData = reinterpret_cast<intptr_t>(geomBox.mEmbreeUserData);
    gpuBox->mVolume = geomBox.hasVolumeAssignment(mLayer);

    if (!getShadowLinkingLights(geomBox,
                                gpuBox->mShadowLinkLights)) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the shadow linking light IDs to the GPU";
        return;
    }

    if (!getShadowLinkingReceivers(geomBox,
                                   gpuBox->mShadowLinkReceivers)) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the shadow linking receiver IDs to the GPU";
        return;
    }

    std::vector<int> assignmentIds(1);
    assignmentIds[0] = geomBox.getIntersectionAssignmentId(0);
    if (gpuBox->mAssignmentIds.allocAndUpload(assignmentIds) != cudaSuccess) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the assignment IDs to the GPU";
        return;
    }
    [gpuBox->mAssignmentIds.deviceptr() setLabel:@"GPUBox: AssigmentIDs Buf"];

    gpuBox->mL2P = mat43ToMetalGPUXform(geomBox.getL2P());
    gpuBox->mP2L = mat43ToMetalGPUXform(geomBox.getP2L());
    gpuBox->mLength = geomBox.getLength();
    gpuBox->mWidth = geomBox.getWidth();
    gpuBox->mHeight = geomBox.getHeight();
}

void
MetalGPUBVHBuilder::createCurves(const geom::internal::Curves& geomCurves,
                            const geom::Curves::Type curvesType,
                            const int tessellationRate,
                            const bool round)
{
    geom::internal::Curves::Spans spans;
    geomCurves.getTessellatedSpans(spans);

    MetalGPUCurve* gpuCurve = new MetalGPUCurve(mContext);
    mParentGroup->mCustomPrimitives.push_back(gpuCurve);

    gpuCurve->mVisibility = resolveVisibilityMask(geomCurves);
    gpuCurve->mGeomID = geomCurves.mEmbreeGeomID;
    gpuCurve->mUserData = reinterpret_cast<intptr_t>(geomCurves.mEmbreeUserData);
    gpuCurve->mVolume = geomCurves.hasVolumeAssignment(mLayer);
    gpuCurve->mExplicitFrame = geomCurves.hasAttribute(shading::StandardAttributes::sExplicitShading) ||
                               geomCurves.hasAttribute(shading::StandardAttributes::sSt) ||
                               geomCurves.hasAttribute(shading::StandardAttributes::sUv);
    gpuCurve->mRayEpsilon = mGeometry->getRayEpsilon();
    gpuCurve->mInputFlags = 0;
    gpuCurve->mIsSingleSided = false;
    gpuCurve->mIsNormalReversed = false;
    gpuCurve->mVisibleShadow = resolveVisibilityMask(geomCurves) & scene_rdl2::rdl2::SHADOW;

    if (!getShadowLinkingLights(geomCurves,
                                gpuCurve->mShadowLinkLights)) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the shadow linking light IDs to the GPU";
        return;
    }

    if (!getShadowLinkingReceivers(geomCurves,
                                   gpuCurve->mShadowLinkReceivers)) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the shadow linking receiver IDs to the GPU";
        return;
    }

    gpuCurve->mRound = round;
    gpuCurve->mMotionSamplesCount = geomCurves.getMotionSamplesCount();
    gpuCurve->mHostIndices.resize(spans.mSpanCount);
    gpuCurve->mNumControlPoints = spans.mVertexCount;
    gpuCurve->mHostControlPoints.resize(spans.mVertexCount * gpuCurve->mMotionSamplesCount);

    switch (curvesType) {
    case geom::Curves::Type::LINEAR:
        gpuCurve->mBasis = CURVE_LINEAR;
    break;
    case geom::Curves::Type::BEZIER:
        gpuCurve->mBasis = CURVE_BEZIER; // the rdlcurves default
    break;
    case geom::Curves::Type::BSPLINE:
        gpuCurve->mBasis = CURVE_BSPLINE; // the furdeform/willow default
    break;
    default:
        MNRY_ASSERT_REQUIRE(false);
    }

    const unsigned int* indices = reinterpret_cast<const unsigned int*>(spans.mIndexBufferDesc.mData);
    std::vector<int> assignmentIds(spans.mSpanCount);
    std::vector<float2> spanSt(spans.mSpanCount);

    for (size_t i = 0; i < spans.mSpanCount; i++) {
        // We only want every third element of the index buffer to get the vertex index.
        // See: geom/prim/Curves.h struct IndexData
        gpuCurve->mHostIndices[i] = indices[i * 3];
        assignmentIds[i] = geomCurves.getIntersectionAssignmentId(i);
        const unsigned chain = indices[i * 3 + 1], span = indices[i * 3 + 2];
        const int vertices = geomCurves.getCurvesVertexCount()[chain];
        int spanCount = vertices - 1;
        if (curvesType == geom::Curves::Type::BEZIER) spanCount = (vertices - 1) / 3;
        if (curvesType == geom::Curves::Type::BSPLINE) spanCount = vertices - 3;
        const float spanRange = 1.f / spanCount;
        spanSt[i] = {span * spanRange, spanRange};
    }

    const geom::Curves::VertexBuffer& verts = geomCurves.getVertexBuffer();

    for (int ms = 0; ms < gpuCurve->mMotionSamplesCount; ms++) {
        for (size_t i = 0; i < spans.mVertexCount; i++) {
            const scene_rdl2::math::Vec3fa& cp = verts(i, ms);
            gpuCurve->mHostControlPoints[ms * spans.mVertexCount + i] =
                {cp.x, cp.y, cp.z, cp.w};
        }
    }

    if (gpuCurve->mAssignmentIds.allocAndUpload(assignmentIds) != cudaSuccess) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the assignment IDs to the GPU";
        return;
    }
    [gpuCurve->mAssignmentIds.deviceptr() setLabel:@"GPUCurve: AssigmentIDs Buf"];

    if (gpuCurve->mIndices.allocAndUpload(gpuCurve->mHostIndices) != cudaSuccess) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the curve indices to the GPU";
        return;
    }
    [gpuCurve->mIndices.deviceptr() setLabel:@"GPUCurve: Indices Buf"];

    if (kTestCurveScatterTag && !uploadCurveScatterTag(geomCurves, *gpuCurve, indices)) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the curve scatter tags to the GPU";
        return;
    }
    if (gpuCurve->mSpanSt.allocAndUpload(spanSt) != cudaSuccess) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the curve span coordinates to the GPU";
        return;
    }
    if (gpuCurve->mControlPoints.allocAndUpload(gpuCurve->mHostControlPoints)) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the curve control points to the GPU";
        return;
    }
    [gpuCurve->mControlPoints.deviceptr() setLabel:@"GPUCurve: Control Points Buf"];

    gpuCurve->mSegmentsPerCurve = std::clamp(tessellationRate, 1, 16); // Embree ribbon tessellation range
}

void
MetalGPUBVHBuilder::createRoundCurves(const geom::internal::Curves& geomCurves,
                                 const geom::Curves::Type curvesType,
                                 const geom::Curves::SubType curvesSubType)
{

    // This code assumes that there is a max of 2 motion samples.
    // TODO: add support for round curves with more motion samples.
    bool motionBlur = geomCurves.getMotionSamplesCount() > 1;
    if (geomCurves.getMotionSamplesCount() > 2) {
        mFailed = true;
        mWhyFailed = "Round curves with more than 2 motion samples are currently unsupported in XPU mode";
        return;
    }

    if (curvesSubType == geom::Curves::SubType::NORMAL_ORIENTED) {
        mFailed = true;
        mWhyFailed = "Normal oriented curves are currently unsupported in XPU mode";
        return;
    }

    if (curvesSubType == geom::Curves::SubType::ROUND && curvesType != geom::Curves::Type::LINEAR) {
        // Metal doesn't report a hit for a ray that starts inside a round curve, Embree does. Shadow rays
        // start there because of the shadow ray epsilon, so light would leak through the strands.
        mFailed = true;
        mWhyFailed = "Round bezier and bspline curves are currently unsupported in XPU mode";
        return;
    }

    geom::internal::Curves::Spans spans;
    geomCurves.getTessellatedSpans(spans);

    MetalGPURoundCurves* gpuCurve = new MetalGPURoundCurves(mContext);
    if (!motionBlur) {
        mParentGroup->mRoundCurves.push_back(gpuCurve);
    } else {
        mParentGroup->mRoundCurvesMB.push_back(gpuCurve);
    }

    gpuCurve->mInputFlags = 0;
    gpuCurve->mIsSingleSided = false;
    gpuCurve->mIsNormalReversed = false;
    gpuCurve->mVisibleShadow = resolveVisibilityMask(geomCurves) & scene_rdl2::rdl2::SHADOW;

    if (!getShadowLinkingLights(geomCurves,
                                gpuCurve->mShadowLinkLights)) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the shadow linking light IDs to the GPU";
        return;
    }

    if (!getShadowLinkingReceivers(geomCurves,
                                   gpuCurve->mShadowLinkReceivers)) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the shadow linking receiver IDs to the GPU";
        return;
    }

    gpuCurve->mMotionSamplesCount = geomCurves.getMotionSamplesCount();

    switch (curvesSubType) {
       case geom::Curves::SubType::RAY_FACING:
       gpuCurve->mSubType = MTLCurveTypeFlat;
    break;
       case geom::Curves::SubType::ROUND:
       gpuCurve->mSubType = MTLCurveTypeRound;
    break;
    default:
       MNRY_ASSERT_REQUIRE(false);
    }

    switch (curvesType) {
    case geom::Curves::Type::LINEAR:
       gpuCurve->mType = MTLCurveBasisLinear;
    break;
    case geom::Curves::Type::BSPLINE:
       gpuCurve->mType = MTLCurveBasisBSpline;
    break;
    case geom::Curves::Type::BEZIER:
      gpuCurve->mType = MTLCurveBasisBezier;
    break;
    default:
       MNRY_ASSERT_REQUIRE(false);
    }

    gpuCurve->mNumControlPoints = spans.mVertexCount;
    const unsigned int* indices = reinterpret_cast<const unsigned int*>(spans.mIndexBufferDesc.mData);

    std::vector<int> assignmentIds(spans.mSpanCount);
    std::vector<unsigned int> hostIndices(spans.mSpanCount);
    std::vector<float3> hostVertices(spans.mVertexCount * gpuCurve->mMotionSamplesCount);
    std::vector<float> hostWidths(spans.mVertexCount * gpuCurve->mMotionSamplesCount);

    for (size_t i = 0; i < spans.mSpanCount; i++) {
        // We only want every third element of the index buffer to get the vertex index.
        // See: geom/prim/Curves.h struct IndexData
        hostIndices[i] = indices[i * 3];
        assignmentIds[i] = geomCurves.getIntersectionAssignmentId(i);
    }

    const geom::Curves::VertexBuffer& verts = geomCurves.getVertexBuffer();

    for (int ms = 0; ms < gpuCurve->mMotionSamplesCount; ms++) {
        for (size_t i = 0; i < spans.mVertexCount; i++) {
            const scene_rdl2::math::Vec3fa& cp = verts(i, ms);
            hostVertices[ms * spans.mVertexCount + i] = {cp.x, cp.y, cp.z};
            hostWidths[ms * spans.mVertexCount + i] = cp.w;
        }
    }

    if (gpuCurve->mAssignmentIds.allocAndUpload(assignmentIds) != cudaSuccess) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the assignment IDs to the GPU";
        return;
    }
    [gpuCurve->mAssignmentIds.deviceptr() setLabel:@"GPUCurve: AssigmentIDs Buf"];

    if (gpuCurve->mIndices.allocAndUpload(hostIndices) != cudaSuccess) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the curve indices to the GPU";
        return;
    }
    [gpuCurve->mIndices.deviceptr() setLabel:@"GPUCurve: Indices Buf"];

    if (gpuCurve->mVertices.allocAndUpload(hostVertices) != cudaSuccess) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the curve vertices to the GPU";
        return;
    }
    [gpuCurve->mVertices.deviceptr() setLabel:@"GPUCurve: Vertices Buf"];

    if (gpuCurve->mWidths.allocAndUpload(hostWidths) != cudaSuccess) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the curve widths to the GPU";
        return;
    }
    [gpuCurve->mWidths.deviceptr() setLabel:@"GPUCurve: Widths Buf"];

    // Get the vertex/width buffer pointers.  For curves without motion blur, the
    // second pointer is null.
    gpuCurve->mVerticesPtrs[0] = 0;
    gpuCurve->mWidthsPtrs[0] = 0;
    if (gpuCurve->mMotionSamplesCount == 2) {
        gpuCurve->mVerticesPtrs[1] = gpuCurve->mNumControlPoints * sizeof(float3);
        gpuCurve->mWidthsPtrs[1] = gpuCurve->mNumControlPoints * sizeof(float);
    } else {
        gpuCurve->mVerticesPtrs[1] = 0;
        gpuCurve->mWidthsPtrs[1] = 0;
    }
}

void
MetalGPUBVHBuilder::createPoints(const geom::internal::Points& geomPoints)
{
    MetalGPUPoints* gpuPoints = new MetalGPUPoints(mContext);
    mParentGroup->mCustomPrimitives.push_back(gpuPoints);

    gpuPoints->mVisibility = resolveVisibilityMask(geomPoints);
    gpuPoints->mExplicitFrame = geomPoints.hasAttribute(shading::StandardAttributes::sExplicitShading) ||
                                geomPoints.hasAttribute(shading::StandardAttributes::sSt) ||
                                geomPoints.hasAttribute(shading::StandardAttributes::sUv);
    gpuPoints->mGeomID = geomPoints.mEmbreeGeomID;
    gpuPoints->mUserData = reinterpret_cast<intptr_t>(geomPoints.mEmbreeUserData);
    gpuPoints->mVolume = geomPoints.hasVolumeAssignment(mLayer);
    gpuPoints->mInputFlags = 0;
    gpuPoints->mIsSingleSided = false;
    gpuPoints->mIsNormalReversed = false;
    gpuPoints->mVisibleShadow = resolveVisibilityMask(geomPoints) & scene_rdl2::rdl2::SHADOW;

    if (!getShadowLinkingLights(geomPoints,
                                gpuPoints->mShadowLinkLights)) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the shadow linking light IDs to the GPU";
        return;
    }

    if (!getShadowLinkingReceivers(geomPoints,
                                   gpuPoints->mShadowLinkReceivers)) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the shadow linking receiver IDs to the GPU";
        return;
    }

    gpuPoints->mMotionSamplesCount = geomPoints.getMotionSamplesCount();

    int numPoints = geomPoints.getSubPrimitiveCount();
    std::vector<int> assignmentIds(numPoints);
    gpuPoints->mHostPoints.resize(numPoints * gpuPoints->mMotionSamplesCount);

    const geom::Points::VertexBuffer& verts = geomPoints.getVertexBuffer();
    const geom::Points::RadiusBuffer& radii = geomPoints.getRadiusBuffer();

    for (int i = 0; i < numPoints; i++) {
        const float radius = radii[i]; // radius doesn't have motion samples
        for (int ms = 0; ms < gpuPoints->mMotionSamplesCount; ms++) {
            const scene_rdl2::math::Vec3f& vert = verts(i, ms);
            gpuPoints->mHostPoints[i * gpuPoints->mMotionSamplesCount + ms] =
                {vert.x, vert.y, vert.z, radius};
        }
        assignmentIds[i] = geomPoints.getIntersectionAssignmentId(i);
    }

    if (gpuPoints->mAssignmentIds.allocAndUpload(assignmentIds) != cudaSuccess) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the assignment IDs to the GPU";
        return;
    }
    [gpuPoints->mAssignmentIds.deviceptr() setLabel:@"GPUPoints: AssigmentIDs Buf"];

    if (gpuPoints->mPoints.allocAndUpload(gpuPoints->mHostPoints) != cudaSuccess) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the points to the GPU";
        return;
    }
    [gpuPoints->mPoints.deviceptr() setLabel:@"GPUPoints: Points Buf"];
}

void
MetalGPUBVHBuilder::createPolyMesh(const geom::internal::Mesh& geomMesh)
{
    geom::internal::Mesh::TessellatedMesh mesh;
    geomMesh.getTessellatedMesh(mesh);

    // This code assumes that there is a max of 2 motion samples
    // TODO: add support for mesh with more motion samples.
    const size_t mbSamples = mesh.mVertexBufferDesc.size();
    const bool enableMotionBlur = mbSamples  > 1;
    if (mbSamples  > 2) {
        mFailed = true;
        mWhyFailed = "Meshes with more than 2 motion samples are currently unsupported in XPU mode";
        return;
    }

    MetalGPUTriMesh* gpuMesh = new MetalGPUTriMesh(mContext);
    gpuMesh->mName = geomMesh.getName();
    if (enableMotionBlur) {
        mParentGroup->mTriMeshesMB.push_back(gpuMesh);
    } else {
        mParentGroup->mTriMeshes.push_back(gpuMesh);
    }

    bool hasVolumeAssignment = geomMesh.hasVolumeAssignment(mLayer);

    gpuMesh->mInputFlags = 0;
    gpuMesh->mIsSingleSided = geomMesh.getIsSingleSided() && !hasVolumeAssignment;
    gpuMesh->mIsNormalReversed = geomMesh.getIsNormalReversed();
    gpuMesh->mVisibleShadow = resolveVisibilityMask(geomMesh) & scene_rdl2::rdl2::SHADOW;
    gpuMesh->mVisibility = resolveVisibilityMask(geomMesh);
    gpuMesh->mGeomID = geomMesh.mEmbreeGeomID;
    gpuMesh->mUserData = reinterpret_cast<intptr_t>(geomMesh.mEmbreeUserData);
    gpuMesh->mVolume = hasVolumeAssignment;
    gpuMesh->mQuad = mesh.mIndexBufferType == geom::internal::MeshIndexType::QUAD;
    gpuMesh->mEnableMotionBlur = enableMotionBlur;

    if (!getShadowLinkingLights(geomMesh,
                                gpuMesh->mShadowLinkLights)) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the shadow linking light IDs to the GPU";
        return;
    }

    if (!getShadowLinkingReceivers(geomMesh,
                                   gpuMesh->mShadowLinkReceivers)) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the shadow linking receiver IDs to the GPU";
        return;
    }

    unsigned int vertsPerFace;
    switch (mesh.mIndexBufferType) {
    case geom::internal::MeshIndexType::TRIANGLE:
    {
        vertsPerFace = 3;
        break;
    }
    case geom::internal::MeshIndexType::QUAD:
    {
        vertsPerFace = 4;
        break;
    }
    default:
        MNRY_ASSERT_REQUIRE(false);
        break;
    }

    // Record the bounding box of all vertices
    scene_rdl2::math::Vec3fa vMin(std::numeric_limits<float>::max(),
                                  std::numeric_limits<float>::max(),
                                  std::numeric_limits<float>::max());
    scene_rdl2::math::Vec3fa vMax(std::numeric_limits<float>::lowest(),
                                  std::numeric_limits<float>::lowest(),
                                  std::numeric_limits<float>::lowest());

    if (vertsPerFace == 3) {
        gpuMesh->mNumVertices = mesh.mVertexCount;
        gpuMesh->mNumFaces = mesh.mFaceCount;

        // When a mesh uses motion blur, the vertices of each motion key are stored consecutively in a single buffer.
        // According to Nvidia, GAS construction is most efficient when each motion buffer is 16-byte aligned. This
        // isn't a problem for the first motion key buffer, but the second motion key buffer may not be correctly aligned.
        // We handle that case here. Note that motionKeyOffsets is {0, 0} if there is no motion. This way, if some mesh
        // don't support motion blur, their mVerticesPtrs will both point to the same buffer. Optix needs both pointers
        // to point to a valid buffer.
        const std::array<size_t, 2> motionKeyOffsets = {0, enableMotionBlur ? scene_rdl2::util::alignUp<size_t>(mesh.mVertexCount, 4) : 0};
        const size_t gpuVerticesSize = motionKeyOffsets[1] + mesh.mVertexCount;
        std::vector<float3> gpuVertices(gpuVerticesSize);

        std::vector<unsigned int> gpuIndices(mesh.mFaceCount * 3);
        const unsigned int* indices = reinterpret_cast<const unsigned int*>(mesh.mIndexBufferDesc.mData);
        std::vector<int> assignmentIds(mesh.mFaceCount);

        // First set all assignmentIds and indices
        for (size_t i = 0; i < mesh.mFaceCount; i++) {
            assignmentIds[i] = geomMesh.getIntersectionAssignmentId(i);
            gpuIndices[i * 3 + 0] = indices[i * 3 + 0];
            gpuIndices[i * 3 + 1] = indices[i * 3 + 1];
            gpuIndices[i * 3 + 2] = indices[i * 3 + 2];

            assert(gpuIndices[i * 3 + 0] < gpuMesh->mNumVertices);
            assert(gpuIndices[i * 3 + 1] < gpuMesh->mNumVertices);
            assert(gpuIndices[i * 3 + 2] < gpuMesh->mNumVertices);
        }

        for (size_t ms = 0; ms < mbSamples; ms++) {
            // Because the offset and stride members of mVertexBufferDesc are in bytes, we want to perform pointer
            // arithmetic on pointers to char (or anything byte sized).
            const char* vertices = reinterpret_cast<const char*>(mesh.mVertexBufferDesc[ms].mData);

            const unsigned int offset = mesh.mVertexBufferDesc[ms].mOffset;
            const unsigned int stride = mesh.mVertexBufferDesc[ms].mStride;
            const size_t motionKeyOffset = motionKeyOffsets[ms];

            for (size_t i = 0; i < mesh.mVertexCount; i++) {
                scene_rdl2::math::Vec3fa vtx = *reinterpret_cast<const scene_rdl2::math::Vec3fa*>(&vertices[offset + stride * i]);
                gpuVertices[motionKeyOffset + i] = {vtx.x, vtx.y, vtx.z};

                if (vtx.x < vMin.x) vMin.x = vtx.x;
                if (vtx.y < vMin.y) vMin.y = vtx.y;
                if (vtx.z < vMin.z) vMin.z = vtx.z;

                if (vtx.x > vMax.x) vMax.x = vtx.x;
                if (vtx.y > vMax.y) vMax.y = vtx.y;
                if (vtx.z > vMax.z) vMax.z = vtx.z;
            }
        }

        gpuMesh->mBounds[0].x = vMin.x;
        gpuMesh->mBounds[0].y = vMin.y;
        gpuMesh->mBounds[0].z = vMin.z;
        gpuMesh->mBounds[1].x = vMax.x;
        gpuMesh->mBounds[1].y = vMax.y;
        gpuMesh->mBounds[1].z = vMax.z;

        if (gpuMesh->mVertices.allocAndUpload(gpuVertices) != cudaSuccess) {
            mFailed = true;
            mWhyFailed = "There was a problem uploading the vertices to the GPU";
            return;
        }
        [gpuMesh->mVertices.deviceptr() setLabel:@"GPUMesh: Vertices Buffer"];
        
        if (gpuMesh->mIndices.allocAndUpload(gpuIndices) != cudaSuccess) {
            mFailed = true;
            mWhyFailed = "There was a problem uploading the indices to the GPU";
            return;
        }
        [gpuMesh->mIndices.deviceptr() setLabel:@"GPUMesh: Indices Buffer"];
        
        if (gpuMesh->mAssignmentIds.allocAndUpload(assignmentIds) != cudaSuccess) {
            mFailed = true;
            mWhyFailed = "There was a problem uploading the assignment IDs to the GPU";
            return;
        }
        [gpuMesh->mAssignmentIds.deviceptr() setLabel:@"GPUMesh: AssigmentIDs Buf"];

        gpuMesh->mVerticesPtrs[0] = 0;
        gpuMesh->mVerticesPtrs[1] = motionKeyOffsets[1] * sizeof(float3);

    } else if (vertsPerFace == 4) {
        // convert quads to tris

        gpuMesh->mNumVertices = mesh.mVertexCount;
        gpuMesh->mNumFaces = mesh.mFaceCount * 2;

        // See above for reason this code exists:
        const std::array<size_t, 2> motionKeyOffsets = {0, enableMotionBlur ? scene_rdl2::util::alignUp<size_t>(mesh.mVertexCount, 4) : 0};
        const size_t gpuVerticesSize = motionKeyOffsets[1] + mesh.mVertexCount;
        std::vector<float3> gpuVertices(gpuVerticesSize);

        std::vector<unsigned int> gpuIndices(mesh.mFaceCount * 6);
        const unsigned int* indices = reinterpret_cast<const unsigned int*>(mesh.mIndexBufferDesc.mData);
        std::vector<int> assignmentIds(mesh.mFaceCount * 2);

        // First set all assignmentIds:
        for (size_t i = 0; i < mesh.mFaceCount; i++) {
            assignmentIds[i * 2 + 0] = geomMesh.getIntersectionAssignmentId(i);
            assignmentIds[i * 2 + 1] = assignmentIds[i * 2];
            // quad -> two tris
            unsigned int idx0 = indices[i * 4 + 0];
            unsigned int idx1 = indices[i * 4 + 1];
            unsigned int idx2 = indices[i * 4 + 2];
            unsigned int idx3 = indices[i * 4 + 3];
            // first tri 0-1-3
            gpuIndices[i * 6 + 0] = idx0;
            gpuIndices[i * 6 + 1] = idx1;
            gpuIndices[i * 6 + 2] = idx3;
            // second tri 1-2-3
            gpuIndices[i * 6 + 3] = idx1;
            gpuIndices[i * 6 + 4] = idx2;
            gpuIndices[i * 6 + 5] = idx3;
        }

        for (size_t ms = 0; ms < mbSamples; ms++) {
            // Because the offset and stride members of mVertexBufferDesc are in bytes, we want to perform pointer
            // arithmetic on pointers to char (or anything byte sized).
            const char* vertices = reinterpret_cast<const char*>(mesh.mVertexBufferDesc[ms].mData);

            const unsigned int offset = mesh.mVertexBufferDesc[ms].mOffset;
            const unsigned int stride = mesh.mVertexBufferDesc[ms].mStride;
            const size_t motionKeyOffset = motionKeyOffsets[ms];

            for (size_t i = 0; i < mesh.mVertexCount; i++) {
                scene_rdl2::math::Vec3fa vtx = *reinterpret_cast<const scene_rdl2::math::Vec3fa*>(&vertices[offset + stride * i]);
                gpuVertices[motionKeyOffset + i] = {vtx.x, vtx.y, vtx.z};

                if (vtx.x < vMin.x) vMin.x = vtx.x;
                if (vtx.y < vMin.y) vMin.y = vtx.y;
                if (vtx.z < vMin.z) vMin.z = vtx.z;

                if (vtx.x > vMax.x) vMax.x = vtx.x;
                if (vtx.y > vMax.y) vMax.y = vtx.y;
                if (vtx.z > vMax.z) vMax.z = vtx.z;
            }
        }

        if (gpuMesh->mVertices.allocAndUpload(gpuVertices) != cudaSuccess) {
            mFailed = true;
            mWhyFailed = "There was a problem uploading the vertices to the GPU";
            return;
        }
        [gpuMesh->mVertices.deviceptr() setLabel:@"GPUMesh: Vertices Buffer"];
        
        if (gpuMesh->mIndices.allocAndUpload(gpuIndices) != cudaSuccess) {
            mFailed = true;
            mWhyFailed = "There was a problem uploading the indices to the GPU";
            return;
        }
        [gpuMesh->mIndices.deviceptr() setLabel:@"GPUMesh: Indices Buffer"];
        
        if (gpuMesh->mAssignmentIds.allocAndUpload(assignmentIds) != cudaSuccess) {
            mFailed = true;
            mWhyFailed = "There was a problem uploading the assignment IDs to the GPU";
            return;
        }
        [gpuMesh->mAssignmentIds.deviceptr() setLabel:@"GPUMesh: AssigmentIDs Buf"];

        gpuMesh->mVerticesPtrs[0] = 0;
        gpuMesh->mVerticesPtrs[1] = motionKeyOffsets[1] * sizeof(float3);
    }
}

void
MetalGPUBVHBuilder::createSphere(const geom::internal::Sphere& geomSphere)
{
    MetalGPUSphere* gpuSphere = new MetalGPUSphere(mContext);
    mParentGroup->mCustomPrimitives.push_back(gpuSphere);

    // Spheres only have one motion sample

    gpuSphere->mInputFlags = 0;
    gpuSphere->mIsSingleSided = geomSphere.getIsSingleSided();
    gpuSphere->mIsNormalReversed = geomSphere.getIsNormalReversed();
    gpuSphere->mVisibility = resolveVisibilityMask(geomSphere);
    gpuSphere->mVisibleShadow = gpuSphere->mVisibility & scene_rdl2::rdl2::SHADOW;
    gpuSphere->mGeomID = geomSphere.mEmbreeGeomID;
    gpuSphere->mUserData = reinterpret_cast<intptr_t>(geomSphere.mEmbreeUserData);
    gpuSphere->mVolume = geomSphere.hasVolumeAssignment(mLayer);


    if (!getShadowLinkingLights(geomSphere,
                                gpuSphere->mShadowLinkLights)) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the shadow linking light IDs to the GPU";
        return;
    }

    if (!getShadowLinkingReceivers(geomSphere,
                                   gpuSphere->mShadowLinkReceivers)) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the shadow linking receiver IDs to the GPU";
        return;
    }

    std::vector<int> assignmentIds(1);
    assignmentIds[0] = geomSphere.getIntersectionAssignmentId(0);
    if (gpuSphere->mAssignmentIds.allocAndUpload(assignmentIds) != cudaSuccess) {
        mFailed = true;
        mWhyFailed = "There was a problem uploading the assignment IDs to the GPU";
        return;
    }
    [gpuSphere->mAssignmentIds.deviceptr() setLabel:@"GPUSphere: AssigmentIDs Buf"];

    gpuSphere->mL2P = mat43ToMetalGPUXform(geomSphere.getL2P());
    gpuSphere->mP2L = mat43ToMetalGPUXform(geomSphere.getP2L());
    gpuSphere->mRadius = geomSphere.getRadius();
    gpuSphere->mPhiMax = geomSphere.getPhiMax();
    gpuSphere->mZMin = geomSphere.getZMin();
    gpuSphere->mZMax = geomSphere.getZMax();
}

void
MetalGPUBVHBuilder::createInstance(const geom::internal::Instance& instance,
                              MetalGPUPrimitiveGroup* group)
{
    const geom::internal::MotionTransform& l2pXform = instance.getLocal2Parent();

    scene_rdl2::math::Xform3f xforms[MetalGPUInstance::sNumMotionKeys];
    bool hasMotionBlur;
    if (!l2pXform.isMotion()) {
        xforms[0] = l2pXform.getStaticXform();
        hasMotionBlur = false;
    } else {
        // Sample MoonRay's slerp for Metal's linearly interpolated traversal.
        // Closest-hit shading evaluates the original transform at the ray time.
        for (int i = 0; i < MetalGPUInstance::sNumMotionKeys; i++) {
            float t = i / static_cast<float>(MetalGPUInstance::sNumMotionKeys - 1);
            xforms[i] = l2pXform.eval(t);
        }
        hasMotionBlur = true;
    }

    // The visibility mask needs to take volume assignments into account.
    // We use the visibility flags of the instance geometry, but do the
    // volume/surface shift based on the reference's assignments.
    const std::shared_ptr<geom::SharedPrimitive> &ref = instance.getReference();
    bool hasSurfaceAssignment = ref->getHasSurfaceAssignment();
    bool hasVolumeAssignment = ref->getHasVolumeAssignment();
    if (!hasSurfaceAssignment && !hasVolumeAssignment) {
        // In the case of multi-level instancing we'll need to
        // recurse through the primitives to check for volume assignments
        GetAssignments ga(hasVolumeAssignment, hasSurfaceAssignment);
        ref->getPrimitive()->accept(ga);
    }
    unsigned int mask = 0;
    if (hasSurfaceAssignment) {
        mask |= mGeometry->getVisibilityMask();
    }
    if (hasVolumeAssignment) {
        mask |= mGeometry->getVisibilityMask() << scene_rdl2::rdl2::sNumVisibilityTypes;
    }

    if (!mask) return;

    MetalGPUInstance* gpuInstance = new MetalGPUInstance();
    mParentGroup->mInstances.push_back(gpuInstance);
    gpuInstance->mGroup = group;
    gpuInstance->mInstance = &instance;
    gpuInstance->mVisibility = mask;
    gpuInstance->mVisibleShadow = (mask & scene_rdl2::rdl2::SHADOW) != 0;

    if (hasMotionBlur) {
        for (int i = 0; i < MetalGPUInstance::sNumMotionKeys; i++) {
            gpuInstance->mXforms[i] = mat43ToMetalGPUXform(xforms[i]);
        }
    } else {
        gpuInstance->mXforms[0] = mat43ToMetalGPUXform(xforms[0]);
    }

    gpuInstance->mHasMotionBlur = hasMotionBlur;
}

unsigned int
MetalGPUBVHBuilder::resolveVisibilityMask(const geom::internal::NamedPrimitive& np) const
{
    unsigned int mask = 0;
    if (np.hasSurfaceAssignment(mLayer)) {
        // visibility for surface ray query
        mask |= mGeometry->getVisibilityMask();
    }
    if (np.hasVolumeAssignment(mLayer)) {
        // visibility for volume ray query
        mask |= mGeometry->getVisibilityMask() << scene_rdl2::rdl2::sNumVisibilityTypes;
    }
    return mask;
}

bool
MetalGPUBVHBuilder::getShadowLinkingLights(const geom::internal::NamedPrimitive& np,
                                           MetalGPUBuffer<ShadowLinkLight>& lightsBuf) const
{
    std::vector<ShadowLinkLight> lights;

    for (const auto& element : np.getShadowLinkings()) {
        int casterId = element.first;
        const geom::internal::ShadowLinking *linking = element.second;

        if (linking == nullptr) {
            // skip any empty
            continue;
        }

        for (const auto& light : linking->getLights()) {
            ShadowLinkLight lgt;
            lgt.mCasterId = casterId;
            lgt.mLightId = reinterpret_cast<intptr_t>(light);
            lights.push_back(lgt);
        }
    }
    if (lightsBuf.allocAndUpload(lights) != cudaSuccess) {
        return false;
    }
    return true;
}

bool
MetalGPUBVHBuilder::getShadowLinkingReceivers(const geom::internal::NamedPrimitive& np,
                                              MetalGPUBuffer<ShadowLinkReceiver>& receiversBuf) const
{
    std::vector<ShadowLinkReceiver> receivers;

    for (const auto& element : np.getShadowLinkings()) {
        int casterId = element.first;
        const geom::internal::ShadowLinking *linking = element.second;

        if (linking == nullptr) {
            // skip any empty
            continue;
        }

        if (linking->getIsComplemented() && linking->getReceivers().empty()) {
            // No receiver gets a shadow from this caster. An entry that matches no receiver says so.
            receivers.push_back({casterId, std::numeric_limits<int>::min(), true});
        }

        for (const auto& receiverId : linking->getReceivers()) {
            ShadowLinkReceiver rcv;
            rcv.mCasterId = casterId;
            rcv.mReceiverId = receiverId;
            // the same for all entries for this caster
            rcv.mIsComplemented = linking->getIsComplemented();
            receivers.push_back(rcv);
        }
    }
    if (receiversBuf.allocAndUpload(receivers) != cudaSuccess) {
        return false;
    }
    return true;
}



MetalGPUAccelerator::MetalGPUAccelerator(bool allowUnsupportedFeatures,
                                        const uint32_t numCPUThreads,
                                       const scene_rdl2::rdl2::Layer *layer,
                                       const scene_rdl2::rdl2::SceneContext::GeometrySetVector& geometrySets,
                                       const scene_rdl2::rdl2::Layer::GeometryToRootShadersMap* g2s,
                                       std::vector<std::string>& warningMsgs,
                                       std::string* errorMsg) :
    mAllowUnsupportedFeatures {allowUnsupportedFeatures},
    mContext(createMetalContext()),
    mModule {nullptr},
    mRootGroup {nullptr},
    mHitGroupRecordBuf(mContext),
    mHasMotionBlur(GPU_MOTION_NONE),
    mDebugBuf(mContext)
{
    // The constructor fully initializes the GPU.  We are ready to trace rays afterwards.
    @autoreleasepool {

    scene_rdl2::logging::Logger::info("GPU: Creating accelerator");

    if (!validateMetalContext(mContext,
                              &mGPUDeviceName,
                              errorMsg)) {
        return;
    }

    mEncoderStates.resize(numCPUThreads);
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        const char* request = std::getenv("MOONRAY_METAL4");
        mUseMetal4 = (!request || std::string(request) == "1") &&
                     [mContext supportsFamily:MTLGPUFamilyMetal4];
        if (mUseMetal4) scene_rdl2::logging::Logger::info("GPU: Metal 4 shadow dispatch");
    }
#endif

    const std::string moonrayRootPath = scene_rdl2::util::getenv<std::string>("REZ_MOONRAY_ROOT");
    const std::string metalLibPath = moonrayRootPath + "/shaders/default.metallib";
    scene_rdl2::logging::Logger::info("GPU: Loading .metallib: ", metalLibPath);

    if (!createMetalLibrary(mContext,
                            metalLibPath,
                            //pipelineCompileOptions,
                            &mModule,
                            errorMsg)) {
        return;
    }

    scene_rdl2::logging::Logger::info("GPU: Creating traversables");

    std::string buildErrorMsg;
    if (!build(layer, geometrySets, g2s, warningMsgs, &buildErrorMsg) ||
        !finishStructure(&buildErrorMsg)) {
        *errorMsg = "GPU: Accel creation failed: " + buildErrorMsg;
        return;
    }

    scene_rdl2::logging::Logger::info("GPU: Creating pipeline");

    if (!createPipeline(errorMsg)) {
        return;
    }

    scene_rdl2::logging::Logger::info("GPU: Creating shader binding table");

    if (!createShaderBindingTable(&buildErrorMsg)) {
        *errorMsg = "GPU: Shader binding table creation failed: " + buildErrorMsg;
        return;
    }

    scene_rdl2::logging::Logger::info("GPU: Allocating ray, occlusion and params buffers");

    mRaysBuf.reserve(numCPUThreads);
    mIsOccludedBuf.reserve(numCPUThreads);
    mParamsBuf.reserve(numCPUThreads);
    for (int i = 0; i < numCPUThreads; i++) {
        mRaysBuf.push_back(MetalGPUBuffer<GPURay>(mContext));
        if (mRaysBuf[i].alloc(mRaysBufSize) != cudaSuccess) {
            *errorMsg = "GPU: Error allocating rays buffer";
            return;
        }
        [mRaysBuf[i].deviceptr() setLabel:[NSString stringWithFormat:@"GPU Occl Ray [%d]", i]];
        mIsOccludedBuf.push_back(MetalGPUBuffer<unsigned char>(mContext));
        if (mIsOccludedBuf[i].alloc(mRaysBufSize) != cudaSuccess) {
            *errorMsg = "GPU: Error allocating occlusion buffer";
            return;
        }
        [mIsOccludedBuf[i].deviceptr() setLabel:[NSString stringWithFormat:@"Is it Occluded?  [%d]", i]];
        mParamsBuf.push_back(MetalGPUBuffer<MetalGPUParams>(mContext));
        if (mParamsBuf[i].alloc(1) != cudaSuccess) {
            *errorMsg = "GPU: Error allocating params buffer";
            return;
        }
        [mParamsBuf[i].deviceptr() setLabel:[NSString stringWithFormat:@"GPU Params [%d]", i]];
    }

    scene_rdl2::logging::Logger::info("GPU: Setup complete");
    } // @autoreleasepool
}

MetalGPUAccelerator::~MetalGPUAccelerator()
{
    if (mUpdate.joinable()) mUpdate.join();
    scene_rdl2::logging::Logger::info("GPU: Freeing accelerator");

    for (auto& encoderState : mEncoderStates) {
        if (encoderState.cpuBuffer) {
            [encoderState.cpuBuffer release];
            encoderState.cpuBuffer = nil;
        }
        [encoderState.regular release];
        discardEncoder(encoderState);
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            releaseMetal4(encoderState);
        }
#endif
        if (encoderState.mQueue) {
            [encoderState.mQueue release];
            encoderState.mQueue = nil;
        }
    }
    mEncoderStates.clear();

    releaseScene();
    [mIntersectFuncTable release];
    [mRayGenPSO release];

    if (mModule != nullptr) {
        [mModule release];
        mModule = nil;
    }

    if (mContext != nullptr) {
        [mContext release];
        mContext = nil;
    }
}

std::shared_ptr<void>
MetalGPUAccelerator::keepStructures() const
{
    auto kept = std::make_shared<std::vector<std::shared_ptr<MetalGPUTriangleStructure>>>();
    const auto keep = [&](const MetalGPUPrimitiveGroup* group) {
        if (!group) return;
        for (const auto* mesh : group->mTriMeshes) {
            if (mesh->mStructure) kept->push_back(mesh->mStructure);
        }
    };
    keep(mRootGroup);
    for (const auto& entry : mSharedGroups) keep(entry.second);
    return kept;
}

void
MetalGPUAccelerator::releaseScene()
{
    for (const auto& groupEntry : mSharedGroups) {
        delete groupEntry.second;
    }
    delete mRootGroup;

    mRootGroup = nullptr;
    mSharedGroups.clear();
    mInstanceByUserID.clear();
    mBottomLevelAS.clear();
    mUsedIndirectResources.clear();
    mHitGroupRecordBuf.free();
}

bool
MetalGPUAccelerator::refresh(bool allowUnsupportedFeatures, uint32_t numCPUThreads,
                 const scene_rdl2::rdl2::Layer* layer,
                 const scene_rdl2::rdl2::SceneContext::GeometrySetVector& geometrySets,
                 const scene_rdl2::rdl2::Layer::GeometryToRootShadersMap* g2s,
                 std::vector<std::string>& warnings, std::string* error)
{
    if (numCPUThreads != mEncoderStates.size() || allowUnsupportedFeatures != mAllowUnsupportedFeatures) {
        return false;
    }
    // Render prep owns the queues exclusively. Never retain client geometry,
    // a layer pointer or a caller-owned error string in the background task.
    if (mUpdate.joinable()) mUpdate.join();
    mReady.store(false);
    mFailed.store(true);        // until the background work has begun
    @autoreleasepool {
        for (auto& slot : mEncoderStates) {
            discardEncoder(slot);
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
            if (@available(macOS 26.0, *)) {
                releaseMetal4(slot);
            }
#endif
        }
        releaseScene();
        const auto oldMotion = mHasMotionBlur;
        mHasMotionBlur = GPU_MOTION_NONE;
        if (!build(layer, geometrySets, g2s, warnings, error)) return true;
        if (mHasMotionBlur != oldMotion) {
            [mIntersectFuncTable release];
            mIntersectFuncTable = nil;
            [mRayGenPSO release];
            mRayGenPSO = nil;
            if (!createPipeline(error)) return true;
        }
        mFailed.store(false);
        mUpdate = std::thread([this] {
            @autoreleasepool {
                std::string reason;
                try {
                    if (finishStructure(&reason) && createShaderBindingTable(&reason)) {
                        mReady.store(true, std::memory_order_release);
                        return;
                    }
                } catch (const std::exception& e) {
                    reason = e.what();
                }
                scene_rdl2::logging::Logger::error("GPU: update failed, using CPU: ", reason);
                mFailed.store(true, std::memory_order_release);
            }
        });
    }
    return true;
}

std::string
MetalGPUAccelerator::getGPUDeviceName() const
{
    return mGPUDeviceName;
}

bool
buildGPUBVHBottomUp(bool allowUnsupportedFeatures,
                    id<MTLDevice> context,
                    const scene_rdl2::rdl2::Layer* layer,
                    scene_rdl2::rdl2::Geometry* geometry,
                    MetalGPUPrimitiveGroup* rootGroup,
                    SharedGroupMap& groups,
                    std::unordered_set<scene_rdl2::rdl2::Geometry*>& visitedGeometry,
                    std::vector<std::string>& warningMsgs,
                    std::string* errorMsg)
{

    // Extremely similar to EmbreeAccelerator.cc buildBVHBottomUp().  This is intentional so
    // it behaves the same and is easy to maintain and debug.

    geom::Procedural* procedural = geometry->getProcedural();
    // All parts in a procedural are unassigned in the layer
    if (!procedural) {
        return true;
    }
    // This BVH part for this particular rdl geometry has been constructed
    if (visitedGeometry.find(geometry) != visitedGeometry.end()) {
        return true;
    }
    // Do a bottom up traversal so that referenced BVH is built first
    const scene_rdl2::rdl2::SceneObjectVector& references =
        geometry->get(scene_rdl2::rdl2::Geometry::sReferenceGeometries);

    for (const auto& ref : references) {
        if (!ref->isA<scene_rdl2::rdl2::Geometry>()) {
            continue;
        }
        scene_rdl2::rdl2::Geometry* referencedGeometry = ref->asA<scene_rdl2::rdl2::Geometry>();
        if (!buildGPUBVHBottomUp(allowUnsupportedFeatures,
                                 context,
                                 layer,
                                 referencedGeometry,
                                 rootGroup,
                                 groups,
                                 visitedGeometry,
                                 warningMsgs,
                                 errorMsg)) {
            return false;
        }
    }

    // We disable parallelism here to solve the non-deterministic
    // issue for some hair/fur related scenes.
    // Also, testing shows no speed gain is achieved when this for() loop is parallelized.
    bool doParallel = false;
    if (procedural->isReference()) {
        const std::shared_ptr<geom::SharedPrimitive>& ref =
            procedural->getReference();
        if (groups.insert(std::make_pair(ref, nullptr)).second) {
            MetalGPUPrimitiveGroup *group = new MetalGPUPrimitiveGroup(context);
            MetalGPUBVHBuilder builder(context, allowUnsupportedFeatures, layer, geometry, group, groups);
            ref->getPrimitive()->accept(builder);
            // mark the BVH representation of referenced primitive (group)
            // has been correctly constructed so that all the instances
            // reference it can start accessing it
            groups[ref] = group;
            warningMsgs.insert(warningMsgs.end(),
                               builder.warningMsgs().begin(),
                               builder.warningMsgs().end());
            if (builder.hasFailed()) {
                *errorMsg = builder.whyFailed();
                return false;
            }
        }
    } else {
        MetalGPUPrimitiveGroup *aGroup = rootGroup;

        MetalGPUBVHBuilder geomBuilder(context,
                                  allowUnsupportedFeatures,
                                  layer,
                                  geometry,
                                  aGroup,
                                  groups);

        unsigned int aCount = procedural->getPrimitivesCount();

        procedural->forEachPrimitive(geomBuilder, doParallel);

        warningMsgs.insert(warningMsgs.end(),
                           geomBuilder.warningMsgs().begin(),
                           geomBuilder.warningMsgs().end());

        if (geomBuilder.hasFailed()) {
            *errorMsg = geomBuilder.whyFailed();
            return false;
        }
    }
    visitedGeometry.insert(geometry);

    return true;
}

bool
MetalGPUAccelerator::build(const scene_rdl2::rdl2::Layer *layer,
                          const scene_rdl2::rdl2::SceneContext::GeometrySetVector& geometrySets,
                          const scene_rdl2::rdl2::Layer::GeometryToRootShadersMap* g2s,
                          std::vector<std::string>& warningMsgs,
                          std::string* errorMsg)
{
    // See embree EmbreeAccelerator::build()

    mRootGroup = new MetalGPUPrimitiveGroup(mContext);

    std::unordered_set<scene_rdl2::rdl2::Geometry*> visitedGeometry;
    for (const auto& geometrySet : geometrySets) {
        const scene_rdl2::rdl2::SceneObjectIndexable& geometries = geometrySet->getGeometries();
        for (auto& sceneObject : geometries) {
            scene_rdl2::rdl2::Geometry* geometry = sceneObject->asA<scene_rdl2::rdl2::Geometry>();
            if (g2s != nullptr && g2s->find(geometry) == g2s->end()) {
                continue;
            }
            if (!buildGPUBVHBottomUp(mAllowUnsupportedFeatures,
                                     mContext,
                                     layer,
                                     geometry,
                                     mRootGroup,
                                     mSharedGroups,
                                     visitedGeometry,
                                     warningMsgs,
                                     errorMsg)) {
                return false;
            }
        }
    }

    // Each group reached by traversal must have complete Embree hit metadata.
    const auto hasRoundLinear = [](const MetalGPUPrimitiveGroup* group) {
        return std::any_of(group->mCustomPrimitives.begin(), group->mCustomPrimitives.end(),
                           [](const auto* primitive) { return dynamic_cast<const MetalGPUCurve*>(primitive); });
    };
    mHasRoundLinear = hasRoundLinear(mRootGroup);
    for (const auto& entry : mSharedGroups) mHasRoundLinear |= hasRoundLinear(entry.second);

    const auto supportsRegularGroup = [](const MetalGPUPrimitiveGroup* group, bool allowNativeVolume,
                                         std::string* why = nullptr) {
        const auto refuse = [why](const char* reason) {
            if (why) *why = reason;
            return false;
        };
        const auto supportsRegularSurface = [](const MetalGPUPrimitive* prim) {
            return !prim->mVolume && prim->mUserData && prim->mGeomID != ~0u;
        };
        if (!group->mRoundCurves.empty() || !group->mRoundCurvesMB.empty()) return refuse("curves");
        if (!allowNativeVolume && !group->mVdbVolumes.empty()) return refuse("volumes in a shared group");
        for (const auto* prim : group->mCustomPrimitives) {
            // Native Metal handles root volume boxes with a separate slab test.
            if (allowNativeVolume && prim->mVolume && dynamic_cast<const MetalGPUBox*>(prim)) continue;
            if (!supportsRegularSurface(prim) ||
                !(dynamic_cast<const MetalGPUPoints*>(prim) ||
                  dynamic_cast<const MetalGPUSphere*>(prim) ||
                  dynamic_cast<const MetalGPUBox*>(prim) ||
                  dynamic_cast<const MetalGPUCurve*>(prim))) return refuse(prim->mVolume ? "a volume shape other than a box" : "a primitive without picking data");
        }
        for (const auto* mesh : group->mTriMeshes) {
            if (allowNativeVolume && mesh->mVolume &&
                !(mesh->mVisibility & scene_rdl2::rdl2::ALL_VISIBLE)) continue;
            if (!supportsRegularSurface(mesh)) {
                return refuse(mesh->mVolume ? "a volume mesh with a surface" : "a mesh without picking data");
            }
        }
        if (!std::all_of(group->mTriMeshesMB.begin(), group->mTriMeshesMB.end(),
                         supportsRegularSurface)) return refuse("a moving mesh that is a volume or has no picking data");
        for (const auto* inst : group->mInstances) {
            if (!inst->mInstance->mEmbreeUserData || inst->mInstance->mEmbreeGeomID == ~0u) return refuse("an instance without picking data");
            // Matrix interpolation cannot reproduce MoonRay's quaternion
            // interpolation at arbitrary shutter times. Even a small angle
            // error can change silhouette hits. The ordinary path admits translation only.
            const auto& transform = inst->mInstance->getLocal2Parent();
            if (transform.isMotion()) {
                const auto start = transform.eval(0.f);
                const auto end = transform.eval(1.f);
                if (native::qualifyInstanceScale(transform, start, end)) continue;
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        if (start.l[r][c] != end.l[r][c]) return refuse("an instance that turns during the exposure");
                    }
                }
            }
        }
        return true;
    };
    bool supportedSharedGroups = warningMsgs.empty();
    for (const auto& entry : mSharedGroups) {
        supportedSharedGroups = supportedSharedGroups && supportsRegularGroup(entry.second, false);
    }
    std::unordered_map<const MetalGPUPrimitiveGroup*, unsigned int> groupDepths;
    const auto instanceDepth = [&](const auto& recurse, const MetalGPUPrimitiveGroup* group) -> unsigned int {
        constexpr unsigned int tooDeep = kMaxSceneInstanceDepth + 1;
        const auto [it, inserted] = groupDepths.emplace(group, tooDeep);
        if (!inserted) return it->second;
        unsigned int depth = 0;
        for (const auto* inst : group->mInstances) {
            depth = std::max(depth, 1 + recurse(recurse, inst->mGroup));
            if (depth >= tooDeep) return tooDeep;
        }
        groupDepths[group] = depth;
        return depth;
    };
    const bool supportedGroups = supportedSharedGroups &&
        instanceDepth(instanceDepth, mRootGroup) <= kMaxSceneInstanceDepth;
    mSupportsRegular = supportedGroups && supportsRegularGroup(mRootGroup, false);
    std::string why = !warningMsgs.empty() ? warningMsgs.front() : "instances the GPU cannot trace";
    mSupportsNative = mSupportsRegular || (supportedGroups &&
                                           supportsRegularGroup(mRootGroup, kNativeMediaQualified, &why));
    mNativeObstacle = mSupportsNative ? std::string() : "geometry the GPU cannot trace for the camera: " + why;
    if (!mSupportsRegular) {
        scene_rdl2::logging::Logger::info("Closest hits on CPU. Metal requires supported surface geometry and instance metadata.");
    }
    mHasMotionBlur = GPU_MOTION_NONE;
    unsigned int baseID = 0;
    mRootGroup->setAccelStructBaseID(baseID);
    mRootGroup->hasMotionBlur(&mHasMotionBlur);

    for (auto& groupEntry : mSharedGroups) {
        MetalGPUPrimitiveGroup *group = groupEntry.second;
        group->setAccelStructBaseID(baseID);
        group->hasMotionBlur(&mHasMotionBlur);
    }

    if (mSupportsNative) {
        mInstanceByUserID.resize(baseID);
        const auto mapInstances = [&](const MetalGPUPrimitiveGroup* group) {
            auto out = mInstanceByUserID.begin() + group->mFirstSceneInstanceID;
            std::copy(group->mInstances.begin(), group->mInstances.end(), out);
        };
        mapInstances(mRootGroup);
        for (const auto& entry : mSharedGroups) mapInstances(entry.second);
    }


    return true;
}

bool
MetalGPUAccelerator::finishStructure(std::string* errorMsg)
{
    static std::atomic<uint64_t> generation{0};
    mGeneration = ++generation;

    // Geometry has already been copied into this generation's primitive groups.
    id<MTLCommandQueue> queue = [mContext newCommandQueue];
    const bool built = mRootGroup->build(mContext, queue, mHasMotionBlur, &mBottomLevelAS, errorMsg);
    [queue release];

    return built;
}

// The program variants, in the order of the GPU_MOTION_* flags.
// See MetalGPUPrograms.metal for the implementations of the programs.
static const char* const sProgramVariants[] = { "", "_im", "_pm", "_im_pm" };

NSArray*
MetalGPUAccelerator::linkedFunctions(std::string* errorMsg) const
{
    NSMutableArray* linkedFunctions = [NSMutableArray array];
    const char* const names[] = { "triangle", "box", "points", "sphere", "roundLinear" };
    const size_t count = mHasRoundLinear ? 5 : 4;
    for (size_t i = 0; i < count; ++i) {
        const char* name = names[i];
        const std::string fullName = "__intersection__" + std::string(name) + sProgramVariants[mHasMotionBlur];
        MTLFunctionDescriptor *desc = [MTLIntersectionFunctionDescriptor functionDescriptor];
        desc.name = @(fullName.c_str());

        NSError *error = nil;
        id<MTLFunction> function = [mModule newFunctionWithDescriptor:desc error:&error];
        if (function == nil) {
            *errorMsg = "Error fetching intersection function \"" + fullName + "\": " +
                (error ? [[error localizedDescription] UTF8String] : "not found");
            return nil;
        }
        function.label = desc.name;
        [linkedFunctions addObject:function];
        [function release];
    }
    return linkedFunctions;
}

bool
MetalGPUAccelerator::createPipeline(std::string* errorMsg)
{
    NSArray* functions = linkedFunctions(errorMsg);
    if (!functions) return false;
    const std::string variant = sProgramVariants[mHasMotionBlur];
    const std::string raygenName = "__raygen_v3__" + (variant.empty() ? std::string("base") : variant.substr(1));
    return createMetalRaygenKernel(mContext, mModule, functions, raygenName.c_str(),
                                   &mRayGenPSO, errorMsg, nil,
                                   ((mHasRoundLinear ? "curves-" : "rays-") + raygenName).c_str()) &&
           createIntersectionFunctionTables(functions, mRayGenPSO, &mIntersectFuncTable, errorMsg);
}

MetalGPUAccelerator::NativePipelineMaker
MetalGPUAccelerator::getNativePipelineMaker(const char* kernel, std::string* errorMsg) const
{
    NSArray* functions = linkedFunctions(errorMsg);
    if (!functions) return {};
    const auto keep = [](id object) {
        return std::shared_ptr<void>([object retain], [](void* p) { [static_cast<id>(p) release]; });
    };
    return [device = keep(mContext), library = keep(mModule), linked = keep(functions), kernel = std::string(kernel)](
        uint64_t features, bool onlySaved, id<MTLComputePipelineState>* pipeline,
        id<MTLIntersectionFunctionTable>* table, std::string* errorMsg) {
        const auto linkedFunctions = static_cast<NSArray*>(linked.get());
        MTLFunctionConstantValues* constants = [[MTLFunctionConstantValues alloc] init];
        const uint32_t base = uint32_t(features), extra = uint32_t(features >> 32);
        [constants setConstantValue:&base type:MTLDataTypeUInt atIndex:0];
        [constants setConstantValue:&extra type:MTLDataTypeUInt atIndex:1];
        const std::string archive = "native-" + kernel + "-" + std::to_string(features);
        const bool made = createMetalRaygenKernel(static_cast<id<MTLDevice>>(device.get()),
                                                  static_cast<id<MTLLibrary>>(library.get()), linkedFunctions,
                                                  kernel.c_str(), pipeline, errorMsg, constants,
                                                  archive.c_str(), onlySaved);
        [constants release];
        return made && createIntersectionFunctionTables(linkedFunctions, *pipeline, table, errorMsg);
    };
}

void
MetalGPUAccelerator::bindNative(id<MTLComputeCommandEncoder> encoder, id<MTLIntersectionFunctionTable> table) const
{
    [table setBuffer:mHitGroupRecordBuf.deviceptr() offset:0 atIndex:0];
    [encoder setAccelerationStructure:mRootGroup->mTopLevelIAS atBufferIndex:1];
    [encoder setIntersectionFunctionTable:table atBufferIndex:2];
    [encoder setBuffer:mHitGroupRecordBuf.deviceptr() offset:0 atIndex:3];
    [encoder useResources:mBottomLevelAS.data() count:mBottomLevelAS.size() usage:MTLResourceUsageRead];
    [encoder useResources:mUsedIndirectResources.data()
                    count:mUsedIndirectResources.size()
                    usage:MTLResourceUsageRead];
}

// hdMoonray supplies one float picking ID per nesting level.
static const auto& nativeInstanceKeys()
{
    using Key = shading::TypedAttributeKey<float>;
    static const std::array<Key, 5> keys = {
        Key("instanceId"), Key("instanceIdA"), Key("instanceIdB"), Key("instanceIdC"),
        shading::StandardAttributes::sShadowRayEpsilon
    };
    return keys;
}

void
MetalGPUAccelerator::getInstanceRows(uint32_t record, float* rows, float& shadowEpsilon,
                    const std::vector<int>& keys, std::vector<float>& values, uint32_t& first,
                    uint32_t& motion, uint32_t& keyCount) const
{
    const MetalGPUInstance* instance = record < mInstanceByUserID.size() ? mInstanceByUserID[record] : nullptr;
    const auto* attrs = instance ? instance->mInstance->getAttributes() : nullptr;
    const auto key = shading::StandardAttributes::sShadowRayEpsilon;
    shadowEpsilon = attrs && attrs->isSupported(key) ? std::max(0.f, attrs->getAttribute(key)) : -1.f;
    first = 0;
    // Each overridden component has a separate presence bit (stored as a
    // float), so all float payloads, including signed zeros, remain legal.
    if (attrs) {
        for (int index : keys) {
            if (attrs->isSupported(shading::AttributeKey(index))) {
                first = uint32_t(values.size()) + 1;
                break;
            }
        }
        if (first) {
            for (int index : keys) {
                const shading::AttributeKey key(index);
                const size_t count = key.getSize() / sizeof(float);
                const size_t start = values.size();
                values.resize(start + 2 * count, 0.f);
                if (!attrs->isSupported(key)) continue;
                const auto append = [&](const auto& v) {
                    static_assert(sizeof(v) <= 16 * sizeof(float));
                    std::memcpy(&values[start + count], &v, sizeof(v));
                    values[start] = 1.f;
                };
                using namespace scene_rdl2::rdl2;
                switch (key.getType()) {
                case TYPE_INT: append(float(attrs->getAttribute(shading::TypedAttributeKey<int>(key)))); break;
                case TYPE_FLOAT: append(attrs->getAttribute(shading::TypedAttributeKey<float>(key))); break;
                case TYPE_VEC2F: append(attrs->getAttribute(shading::TypedAttributeKey<Vec2f>(key))); break;
                case TYPE_VEC3F: append(attrs->getAttribute(shading::TypedAttributeKey<Vec3f>(key))); break;
                case TYPE_RGB: append(attrs->getAttribute(shading::TypedAttributeKey<Rgb>(key))); break;
                case TYPE_MAT4F:
                    if (native::qualifyInstanceObjectKey(key))
                        append(attrs->getAttribute(shading::StandardAttributes::sInstanceObjectTransform));
                    break;
                default: break;
                }
            }
        }
    }
    // Use the very same motion keys and time intervals as the Metal IAS.
    motion = keyCount = 0;
    if (instance && instance->mHasMotionBlur) {
        motion = uint32_t(values.size());
        keyCount = MetalGPUInstance::sNumMotionKeys;
        for (uint32_t i = 0; i < keyCount; ++i) {
            const auto& key = instance->mXforms[i];
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 4; ++c) values.push_back(key.m[r][c]);
            }
        }
    }
    const MetalGPUXform xform = instance ? instance->mXforms[0] : MetalGPUXform::identityXform();
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) rows[4 * r + c] = xform.m[r][c];
    }
}

bool
MetalGPUAccelerator::waitUntilReady() const
{
    // The update thread ends in one of two ways. Joining it belongs to refresh().
    while (!mReady.load(std::memory_order_acquire) && !mFailed.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    return mReady.load(std::memory_order_acquire) && mRootGroup && mRootGroup->mTopLevelIAS;
}

std::string
MetalGPUAccelerator::findNativeObstacle(const std::vector<int>& attributes,
                                       bool& customMotion, bool& analytic, uint32_t& curveCount,
                                       std::vector<NativeVolumeBox>& boxes) const
{
    if (!mSupportsNative) return mNativeObstacle;
    std::vector<shading::AttributeKey> accepted(nativeInstanceKeys().begin(), nativeInstanceKeys().end());
    for (int index : attributes) {
        const shading::AttributeKey key(index);
        using namespace scene_rdl2::rdl2;
        if (key.getType() != TYPE_INT && key.getType() != TYPE_FLOAT && key.getType() != TYPE_VEC2F &&
            key.getType() != TYPE_VEC3F && key.getType() != TYPE_RGB &&
            !native::qualifyInstanceObjectKey(key)) return "unsupported attribute type";
        if (std::none_of(accepted.begin(), accepted.end(), [index](const auto& k) { return k.getIndex() == index; }))
            accepted.push_back(key);
    }
    const auto check = [&](const MetalGPUPrimitiveGroup* group) -> std::string {
        if (!group->mRoundCurves.empty() || !group->mRoundCurvesMB.empty()) return "curves";
        for (const auto* custom : group->mCustomPrimitives) {
            if (custom->mVolume) {
                if (!kNativeMediaQualified) return "volumes";
                const auto* box = dynamic_cast<const MetalGPUBox*>(custom);
                if (!box || group != mRootGroup) return "unsupported volume geometry";
                if (boxes.size() == native::kMaxNativeMedia) return "too many homogeneous volumes";
                if ((box->mVisibility & scene_rdl2::rdl2::ALL_VISIBLE) || box->mAssignmentIds.count() != 1) {
                    return "a volume box with a surface assignment";
                }
                if (box->mShadowLinkLights.count() || box->mShadowLinkReceivers.count()) {
                    return "volume shadow linking";
                }
                NativeVolumeBox input = {};
                input.assignment = box->mAssignmentIds.cpu_ptr()[0];
                input.visibility = box->mVisibility >> scene_rdl2::rdl2::sNumVisibilityTypes;
                input.halfSize[0] = box->mLength * 0.5f;
                input.halfSize[1] = box->mHeight * 0.5f;
                input.halfSize[2] = box->mWidth * 0.5f;
                for (float halfSize : input.halfSize) {
                    if (!std::isfinite(halfSize) || halfSize <= 0.f) return "degenerate volume box extents";
                }
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 4; ++c) {
                        const float value = box->mP2L.m[r][c];
                        if (!std::isfinite(value)) return "a nonfinite volume box transform";
                        input.toLocal[4 * r + c] = value;
                    }
                }
                boxes.push_back(input);
                analytic = true;
                continue;
            }
            if (const auto* curve = dynamic_cast<const MetalGPUCurve*>(custom)) {
                if (!attributes.empty() &&
                    (!kTestCurveScatterTag || attributes.size() != 1 ||
                     attributes.front() != shading::StandardAttributes::sScatterTag.getIndex())) {
                    return "primitive attributes on curves";
                }
                if (curve->mExplicitFrame) return "authored curve coordinates or shading frame";
                customMotion |= curve->mMotionSamplesCount > 1;
                ++curveCount;
                continue;
            }
            if (!attributes.empty()) {
                const auto* source = native::analyticAttributesSource(custom->mUserData);
                if (!native::supportsAnalyticAttributes(source, attributes, dynamic_cast<const MetalGPUPoints*>(custom))) {
                    return "unsupported authored analytic attribute rate or time samples";
                }
                return "primitive attributes on analytic surfaces";
            }
            if (const auto* points = dynamic_cast<const MetalGPUPoints*>(custom)) {
                customMotion |= points->mMotionSamplesCount > 1;
                if (points->mExplicitFrame) {
                    const auto* source = native::analyticAttributesSource(points->mUserData);
                    if (!native::supportsNativePointCoordinates(source)) return "animated point coordinates or authored shading frame";
                    return "authored point coordinates or shading frame";
                }
            } else if (!dynamic_cast<const MetalGPUSphere*>(custom) && !dynamic_cast<const MetalGPUBox*>(custom)) {
                return "unsupported procedural primitive";
            }
            analytic = true;
        }
        if (kNativeMediaQualified) {
            for (const auto* mesh : group->mTriMeshes) {
                if (!mesh->mVolume) continue;
                if (group != mRootGroup) return "a volume mesh instance";
                if (boxes.size() == native::kMaxNativeMedia) return "too many homogeneous volumes";
                NativeVolumeBox input = {};
                if (const char* reason = packNativeConvexVolume(*mesh, input)) return reason;
                boxes.push_back(std::move(input));
            }
        }
        if (!kNativeMediaQualified && !group->mVdbVolumes.empty()) return "volumes";
        for (const auto* vdb : group->mVdbVolumes) {
            if (group != mRootGroup) return "a VDB instance";
            if (!mRootGroup->mTopLevelIAS) return "a VDB without native surface geometry";
            if (boxes.size() == native::kMaxNativeMedia) return "too many volumes";
            const int assignment = vdb->getIntersectionAssignmentId(0);
            // GeometryManager adds an entry per assignment, normally without any link in it.
            for (const auto& link : vdb->getShadowLinkings()) {
                if (link.second && (link.second->getIsComplemented() || !link.second->getLights().empty() ||
                                    !link.second->getReceivers().empty())) return "volume shadow linking";
            }
            NativeVolumeBox input = {};
            input.assignment = assignment;
            input.visibility = vdb->getRdlGeometry()->getVisibilityMask();
            input.vdb = vdb;
            boxes.push_back(input);
        }
        for (const auto* instance : group->mInstances) {
            const auto* attrs = instance->mInstance->getAttributes();
            if (attrs && !attrs->containsOnly(accepted)) {
                return "unsupported instance attributes";
            }
        }
        return {};
    };
    std::string obstacle = check(mRootGroup);
    for (const auto& entry : mSharedGroups) {
        if (obstacle.empty()) obstacle = check(entry.second);
    }
    return obstacle;
}

std::vector<MetalGPUAccelerator::NativeMesh>
MetalGPUAccelerator::getNativeMeshes() const
{
    std::vector<NativeMesh> meshes;
    const HitGroupRecord* records = mHitGroupRecordBuf.cpu_ptr();
    const auto add = [&](const MetalGPUPrimitiveGroup* group) {
        // Preserve the record order used by MetalGPUPrimitiveGroup.
        const size_t fixed = group->mTriMeshes.size();
        for (size_t i = 0; i < fixed + group->mTriMeshesMB.size(); ++i) {
            const uint32_t record = group->mAccelStructBaseID + i;
            const MetalGPUTriMesh& mesh = *(i < fixed ? group->mTriMeshes[i] : group->mTriMeshesMB[i - fixed]);
            if (kNativeMediaQualified && mesh.mVolume) continue;
            meshes.push_back({record, uint32_t(mesh.mIndices.count() / 3), &records[record].mData,
                              mesh.mAssignmentIds.cpu_ptr(), mesh.mIndices.cpu_ptr(),
                              reinterpret_cast<const float*>(mesh.mVertices.cpu_ptr()), mesh.mStructure});
        }
    };
    add(mRootGroup);
    for (const auto& entry : mSharedGroups) add(entry.second);
    return meshes;
}

bool
MetalGPUAccelerator::createShaderBindingTable(std::string* errorMsg)
{
    {
        std::vector<HitGroupRecord> hitgroupRecs;
        mRootGroup->getSBTRecords(hitgroupRecs, mUsedIndirectResources);
        for (auto& groupEntry : mSharedGroups) {
            MetalGPUPrimitiveGroup *group = groupEntry.second;
            group->getSBTRecords(hitgroupRecs, mUsedIndirectResources);
        }

        mUsedIndirectResources.erase(
                    std::remove_if(begin(mUsedIndirectResources), end(mUsedIndirectResources),
                                   [](id<MTLBuffer> b) { return b == nil; }),
                    end(mUsedIndirectResources));

        // Upload the hitgroup records to the GPU
        if (mHitGroupRecordBuf.allocAndUpload(hitgroupRecs) != cudaSuccess) {
            *errorMsg = "GPU: Error allocating HitGroup SBT record buffer";
            return false;
        }
        
        [mHitGroupRecordBuf.deviceptr() setLabel:@"HitGroupRec Buffer"];

        // Buffer bindings to intersect functions
        [mIntersectFuncTable setBuffer:mHitGroupRecordBuf.deviceptr()
                                offset:0
                               atIndex:0];
    }

    return true;
}

void
MetalGPUAccelerator::discardEncoder(CommandEncodingState& state)
{
    [state.encoder endEncoding];
    [state.encoder release];
    state.encoder = nil;
    [state.commandBuffer release];
    state.commandBuffer = nil;
}

void
MetalGPUAccelerator::prepareEncoder(const uint32_t queueIdx) const
{
    MNRY_ASSERT_REQUIRE(queueIdx < mEncoderStates.size());

    if (!mEncoderStates[queueIdx].mQueue) {
        mEncoderStates[queueIdx].mQueue = [mContext newCommandQueue];
    }
    id<MTLCommandBuffer> commandBuffer = [mEncoderStates[queueIdx].mQueue commandBuffer];
    id<MTLComputeCommandEncoder> encoder =
        [commandBuffer computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if (!encoder) return;

    // Setup the parameters
    [encoder setComputePipelineState:mRayGenPSO];
    [encoder setBuffer:mParamsBuf[queueIdx].deviceptr()
                offset:0
               atIndex:0];
    [encoder setAccelerationStructure:mRootGroup->mTopLevelIAS
                        atBufferIndex:1];
    [encoder setIntersectionFunctionTable:mIntersectFuncTable
                            atBufferIndex:2];
    [encoder setBuffer:mHitGroupRecordBuf.deviceptr()
                offset:0
               atIndex:3];
    [encoder setBuffer:mDebugBuf.deviceptr()
                offset:0
               atIndex:4];

    // Mark all the resources that are used
    [encoder useResource:mRaysBuf[queueIdx].deviceptr()
                   usage:MTLResourceUsageRead];
    [encoder useResource:mIsOccludedBuf[queueIdx].deviceptr()
                   usage:MTLResourceUsageWrite];
    [encoder useResource:mEncoderStates[queueIdx].cpuBuffer
                   usage:MTLResourceUsageRead];
    if (mEncoderStates[queueIdx].regular) {
        [encoder useResource:mEncoderStates[queueIdx].regular
                       usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    }
    [encoder useResources:mBottomLevelAS.data()
                    count:mBottomLevelAS.size()
                    usage:MTLResourceUsageRead];
    [encoder useResources:mUsedIndirectResources.data()
                    count:mUsedIndirectResources.size()
                    usage:MTLResourceUsageRead];

    mEncoderStates[queueIdx].commandBuffer = [commandBuffer retain];
    mEncoderStates[queueIdx].encoder = [encoder retain];
}

size_t
MetalGPUAccelerator::getCPUMemoryUsed() const
{
    // Shared dispatch storage only. Driver allocations and BVHs are separate.
    size_t bytes = 0;
    for (const auto& buf : mRaysBuf) bytes += buf.sizeInBytes();
    for (const auto& buf : mIsOccludedBuf) bytes += buf.sizeInBytes();
    for (const auto& buf : mParamsBuf) bytes += buf.sizeInBytes();
    for (const auto& state : mEncoderStates) {
        // RenderContext already counts the bundled UMA queue.
        bytes += [state.regular length];
        if (state.hits) bytes += mRaysBufSize / 2;
    }
    return bytes;
}

void*
MetalGPUAccelerator::getBundledOcclRaysBufUMA(const uint32_t queueIdx,
                                              const uint32_t numRays,
                                              const size_t stride) const
{
    MNRY_ASSERT_REQUIRE(queueIdx < mEncoderStates.size());

    CommandEncodingState& state = mEncoderStates[queueIdx];
    if (!state.cpuBuffer || [state.cpuBuffer length] < numRays * stride) {
        // a prepared encoder refers to the old buffer
        discardEncoder(state);
        [state.cpuBuffer release];
        state.cpuBuffer = [mContext newBufferWithLength:numRays * stride
                                                options:MTLResourceStorageModeShared];
    }
    
    if (!state.cpuBuffer.contents) {
        scene_rdl2::logging::Logger::error("Metal shared buffer unavailable. Using CPU for this worker.");
        return nullptr;
    }
    [mEncoderStates[queueIdx].cpuBuffer setLabel:[NSString stringWithFormat:@"CPU Occl Ray  [%u]", queueIdx]];
    
    if (mPeer && !state.hits) state.hits.reset(new unsigned char[mRaysBufSize / 2]);
    return [state.cpuBuffer contents];
}

GPURegularRay*
MetalGPUAccelerator::regularRayBuffer(uint32_t index, uint32_t count) const
{
    if (index >= mEncoderStates.size() || count > mRaysBufSize ||
        !mReady.load(std::memory_order_acquire) || !mSupportsRegular) return nullptr;
    auto& slot = mEncoderStates[index];
    if (!slot.cpuBuffer || !mRootGroup->mTopLevelIAS) return nullptr;
    if (!slot.regular) {
        discardEncoder(slot);
        slot.regular = [mContext newBufferWithLength:mRaysBufSize * (sizeof(GPURegularRay) + sizeof(GPURayIsect) +
                                                           sizeof(MetalGPUHitInstancePath))
                                            options:MTLResourceStorageModeShared];
        if (!slot.regular) {
            scene_rdl2::logging::Logger::error("Metal closest-hit buffer unavailable. Using CPU.");
            return nullptr;
        }
    }
    return static_cast<GPURegularRay*>(slot.regular.contents);
}

GPURayIsect*
MetalGPUAccelerator::getOutputIsectBuf(uint32_t index) const
{
    auto* rays = static_cast<GPURegularRay*>(mEncoderStates[index].regular.contents);
    return rays ? reinterpret_cast<GPURayIsect*>(rays + mRaysBufSize) : nullptr;
}

bool
MetalGPUAccelerator::intersect(uint32_t index, uint32_t count, const GPURegularRay* rays) const
{
    if (!rays || rays != regularRayBuffer(index, count)) return false;
    auto& slot = mEncoderStates[index];
    slot.tail = 0;
    auto& params = *mParamsBuf[index].cpu_ptr();
    params.mRegular = true;
    params.mCPURays = slot.regular.gpuAddress;
    params.mCPURayStride = sizeof(GPURegularRay);
    params.mNumRays = count;
    params.mIsOccludedBuf = reinterpret_cast<unsigned char*>(slot.regular.gpuAddress +
                                                            mRaysBufSize * sizeof(GPURegularRay));
    const auto pathOffset = mRaysBufSize * (sizeof(GPURegularRay) + sizeof(GPURayIsect));
    params.mRegularInstancePaths = reinterpret_cast<MetalGPUHitInstancePath*>(slot.regular.gpuAddress + pathOffset);
    params.mHitGroupCount = mHitGroupRecordBuf.count();
    if (!dispatchRays(index)) return false;

    const auto* paths = reinterpret_cast<const MetalGPUHitInstancePath*>(
        static_cast<const char*>(slot.regular.contents) + pathOffset);
    auto* hits = getOutputIsectBuf(index);
    for (uint32_t i = 0; i < count; ++i) {
        const auto& path = paths[i];
        if (path.mCount > kMaxSceneInstanceDepth) return false;
        if (!path.mCount) continue;

        const auto* group = mRootGroup;
        unsigned int instanceIDs[geom::internal::Instance::sMaxInstanceAttributesDepth] = {};
        unsigned int attributeDepth = 0;
        for (unsigned int j = 0; j < path.mCount; ++j) {
            const unsigned int id = path.mUserIDs[j];
            if (id < group->mFirstSceneInstanceID ||
                id - group->mFirstSceneInstanceID >= group->mInstances.size()) return false;

            const auto* inst = mInstanceByUserID[id];
            if (!(inst->mVisibility & rays[i].mMask)) return false;
            group = inst->mGroup;
            if (attributeDepth < geom::internal::Instance::sMaxInstanceAttributesDepth &&
                (j == 0 || inst->mInstance->getAttributes())) {
                // Zero is the shader-facing null ID. Raw SBT IDs are zero-based.
                instanceIDs[attributeDepth++] = id + 1;
            }
        }

        // Match Embree's recursion: evaluate with the original ray time and
        // compose from the deepest instance back towards render space.
        scene_rdl2::math::Xform3f l2r(scene_rdl2::math::one);
        for (unsigned int j = path.mCount; j > 0; --j) {
            const auto& xform = mInstanceByUserID[path.mUserIDs[j - 1]]->mInstance->getLocal2Parent();
            l2r *= xform.isStatic() ? xform.getStaticXform() : xform.eval(rays[i].mTime);
        }
        auto& hit = hits[i];
        // A grazing ray magnifies local-coordinate error along the
        // surface. Limit that amplification to five on instanced hits.
        using scene_rdl2::math::Vec3f;
        const Vec3f n(hit.mNgX, hit.mNgY, hit.mNgZ);
        const Vec3f dir(rays[i].mDirX, rays[i].mDirY, rays[i].mDirZ);
        const auto local = transformVector(l2r.inverse(), dir);
        const float cosineNumerator = dot(n, local);
        if (!(cosineNumerator * cosineNumerator > .04f * dot(n,n) * dot(local,local))) {
            hit.mPrimID = ~0u;
        }
        hit.mInstance0IdOrLight = instanceIDs[0];
        hit.mInstance1Id = instanceIDs[1];
        hit.mInstance2Id = instanceIDs[2];
        hit.mInstance3Id = instanceIDs[3];
        for (unsigned int axis = 0; axis < 3; ++axis) {
            hit.mL2R[0][axis] = l2r.l.vx[axis];
            hit.mL2R[1][axis] = l2r.l.vy[axis];
            hit.mL2R[2][axis] = l2r.l.vz[axis];
            hit.mL2R[3][axis] = l2r.p[axis];
        }
    }
    return true;
}

#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
void
MetalGPUAccelerator::releaseMetal4(CommandEncodingState& slot)
{
    [slot.queue4 release];
    [slot.allocator release];
    [slot.commands release];
    [slot.arguments release];
    [slot.residency release];
    slot.queue4 = nil;
    slot.allocator = nil;
    slot.commands = nil;
    slot.arguments = nil;
    slot.residency = nil;
}

bool
MetalGPUAccelerator::dispatchMetal4(uint32_t index, uint32_t count) const
{
    auto& slot = mEncoderStates[index];
    if (!slot.queue4) {
        slot.queue4 = [mContext newMTL4CommandQueue];
        slot.allocator = [mContext newCommandAllocator];
        slot.commands = [mContext newCommandBuffer];
        auto* desc = [[MTL4ArgumentTableDescriptor alloc] init];
        desc.maxBufferBindCount = 5;
        slot.arguments = [mContext newArgumentTableWithDescriptor:desc error:nullptr];
        [desc release];
        auto* resources = [[MTLResidencySetDescriptor alloc] init];
        slot.residency = [mContext newResidencySetWithDescriptor:resources error:nullptr];
        [resources release];
        if (!slot.queue4 || !slot.allocator || !slot.commands || !slot.arguments || !slot.residency) {
            releaseMetal4(slot);
            scene_rdl2::logging::Logger::error("GPU: Metal 4 queue initialization failed");
            return false;
        }
        for (auto object : mBottomLevelAS) [slot.residency addAllocation:object];
        for (auto object : mUsedIndirectResources) [slot.residency addAllocation:object];
        [slot.residency addAllocation:mRootGroup->mTopLevelIAS];
        [slot.residency addAllocation:mIntersectFuncTable];
        [slot.residency addAllocation:mHitGroupRecordBuf.deviceptr()];
        [slot.residency addAllocation:mParamsBuf[index].deviceptr()];
        [slot.residency addAllocation:mRaysBuf[index].deviceptr()];
        [slot.residency addAllocation:mIsOccludedBuf[index].deviceptr()];
        [slot.queue4 addResidencySet:slot.residency];
    }
    if (slot.regular && ![slot.residency containsAllocation:slot.regular]) {
        [slot.residency addAllocation:slot.regular];
        [slot.residency commit];
    }
    if (![slot.residency containsAllocation:slot.cpuBuffer]) {
        [slot.residency addAllocation:slot.cpuBuffer];
        [slot.residency commit];
    }
    // Only the owning render worker can reuse this allocator after completion.
    [slot.allocator reset];
    [slot.commands beginCommandBufferWithAllocator:slot.allocator];
    auto encoder = [slot.commands computeCommandEncoder];
    if (!encoder) {
        [slot.commands endCommandBuffer];
        return false;
    }
    [slot.arguments setAddress:[mParamsBuf[index].deviceptr() gpuAddress] atIndex:0];
    [slot.arguments setResource:[mRootGroup->mTopLevelIAS gpuResourceID] atBufferIndex:1];
    [slot.arguments setResource:[mIntersectFuncTable gpuResourceID] atBufferIndex:2];
    [slot.arguments setAddress:[mHitGroupRecordBuf.deviceptr() gpuAddress] atIndex:3];
    [slot.arguments setAddress:0 atIndex:4];
    [encoder setComputePipelineState:mRayGenPSO];
    [encoder setArgumentTable:slot.arguments];
    [encoder dispatchThreadgroups:MTLSizeMake((count + 127) / 128, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [encoder endEncoding];
    [slot.commands endCommandBuffer];

    __block bool success = false;
    auto done = dispatch_semaphore_create(0);
    auto* options = [[MTL4CommitOptions alloc] init];
    if (!options || !done) {
        [options release];
        if (done) dispatch_release(done);
        return false;
    }
    [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
        success = feedback.error == nil;
        if (!success) {
            scene_rdl2::logging::Logger::error("GPU: Metal 4 dispatch failed: ",
                [[feedback.error localizedDescription] UTF8String]);
        }
        dispatch_semaphore_signal(done);
    }];
    [slot.queue4 commit:&slot.commands count:1 options:options];
    [options release];
    traceTail(index);
    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    dispatch_release(done);
    return success;
}
#endif

static double
monotonicSeconds()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Trace a disjoint suffix on the submitting worker while Metal consumes the
// prefix. Only read the immutable inputs. Publish the suffix after completion.
void
MetalGPUAccelerator::traceTail(uint32_t index) const
{
    auto& slot = mEncoderStates[index];
    if (!slot.tail) return;
    const auto& params = *mParamsBuf[index].cpu_ptr();
    const auto* input = static_cast<const char*>([slot.cpuBuffer contents]);
    const auto* extra = mRaysBuf[index].cpu_ptr();
    slot.submitted = monotonicSeconds();
    for (uint32_t j = 0; j < slot.tail; ++j) {
        const auto i = params.mNumRays + j;
        const auto* f = reinterpret_cast<const float*>(input + i * params.mCPURayStride);
        mcrt_common::Ray ray({f[0], f[1], f[2]}, {f[3], f[4], f[5]}, f[6], f[7], f[8],
                             0, scene_rdl2::rdl2::SHADOW);
        ray.ext.instance0OrLight = reinterpret_cast<void*>(extra[i].mLightId);
        ray.ext.shadowReceiverId = extra[i].mShadowReceiverId;
        ray.ext.volumeInstanceState = 0;
        slot.hits[j] = mPeer->occluded(ray);
    }
    slot.traced = monotonicSeconds();
}

void
MetalGPUAccelerator::finishTail(uint32_t index) const
{
    auto& slot = mEncoderStates[index];
    if (!slot.tail) return;
    const double cpu = slot.traced - slot.submitted;
    const double elapsed = monotonicSeconds() - slot.submitted;
    // Increase the CPU share only while the host still has idle time.
    const float step = cpu < 0.90 * elapsed ? 0.025f : -0.025f;
    slot.cpuShare = std::clamp(slot.cpuShare + step, 0.05f, 0.5f);
    memcpy(mIsOccludedBuf[index].cpu_ptr() + mParamsBuf[index].cpu_ptr()->mNumRays,
           slot.hits.get(), slot.tail);
}

bool
MetalGPUAccelerator::occluded(const uint32_t queueIdx,
                              const uint32_t numRays,
                              const GPURay* rays,
                              const void* cpuRays,
                              const size_t cpuRayStride) const
{
    // std::cout << "occluded(): " << numRays << std::endl;

    MNRY_ASSERT_REQUIRE(queueIdx < mEncoderStates.size());
    if (numRays > mRaysBufSize) return false;
    // Ensure getBundledOcclRaysBufUMA was called to allocate the cpuRays pointer for this queue
    MNRY_ASSERT_REQUIRE(cpuRays == [mEncoderStates[queueIdx].cpuBuffer contents]);

    mEncoderStates[queueIdx].tail = 0;
    if (!mReady.load(std::memory_order_acquire)) return false;
    if (!mRootGroup->mTopLevelIAS) {
        // nothing casts a shadow
        memset(mIsOccludedBuf[queueIdx].cpu_ptr(), 0, numRays);
        return true;
    }

    // CPU threads don't have an autorelease pool of their own
    @autoreleasepool {

    // Setup the global GPU parameters
    MetalGPUParams &params(*mParamsBuf[queueIdx].cpu_ptr());
    params.mCPURays = [mEncoderStates[queueIdx].cpuBuffer gpuAddress];
    params.mRegular = false;
    params.mCPURayStride = cpuRayStride;
    auto& slot = mEncoderStates[queueIdx];
    slot.tail = mPeer && slot.hits && numRays >= 4096 ? uint32_t(slot.cpuShare * numRays) : 0;
    params.mNumRays = numRays - slot.tail;
    params.mRaysBuf = mRaysBuf[queueIdx].ptr();
    params.mIsOccludedBuf = mIsOccludedBuf[queueIdx].ptr();
    return dispatchRays(queueIdx);
    }
}

bool
MetalGPUAccelerator::dispatchRays(uint32_t queueIdx) const
{
    @autoreleasepool {
    const auto& params = *mParamsBuf[queueIdx].cpu_ptr();
    auto& slot = mEncoderStates[queueIdx];

#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        if (mUseMetal4) {
            const bool ok = dispatchMetal4(queueIdx, params.mNumRays);
            if (ok) finishTail(queueIdx);
            return ok;
        }
    }
#endif
    if (!mEncoderStates[queueIdx].encoder) {
        prepareEncoder(queueIdx);
    }

    if (!slot.encoder) {
        discardEncoder(slot);
        scene_rdl2::logging::Logger::error("Metal encoder unavailable. Using CPU for this batch.");
        return false;
    }

    // Dispatch the kernel
    const int executionWidth = 128;
    MTLSize threadsPerThreadgroup = MTLSizeMake(executionWidth, 1, 1);
    MTLSize threadgroupsPerDispatch = MTLSizeMake((params.mNumRays + executionWidth - 1) / executionWidth, 1, 1);
    [mEncoderStates[queueIdx].encoder dispatchThreadgroups:threadgroupsPerDispatch
                                    threadsPerThreadgroup:threadsPerThreadgroup];

    // Commit the GPU work
    id<MTLCommandBuffer> commandBuffer = [mEncoderStates[queueIdx].commandBuffer retain];
    discardEncoder(mEncoderStates[queueIdx]);
    [commandBuffer commit];

    // Before waiting for the GPU to complete, use the time to set up the next
    // encoder
    prepareEncoder(queueIdx);

    // Now block until the GPU is done
    traceTail(queueIdx);
    [commandBuffer waitUntilCompleted];
    const bool succeeded = commandBuffer.status == MTLCommandBufferStatusCompleted;
    if (!succeeded) {
        scene_rdl2::logging::Logger::error("GPU: Occlusion query failed: ",
            commandBuffer.error ? [[commandBuffer.error localizedDescription] UTF8String] : "unknown error");
    }
    [commandBuffer release];
    if (succeeded) finishTail(queueIdx);
    return succeeded;

    } // @autoreleasepool
}

void*
MetalGPUAccelerator::instanceIdToInstancePtr(unsigned int instanceId) const
{
    if (!instanceId || instanceId > mInstanceByUserID.size()) return nullptr;
    const auto* inst = mInstanceByUserID[instanceId - 1];
    return inst ? const_cast<geom::internal::Instance*>(inst->mInstance) : nullptr;
}

} // namespace rt
} // namespace moonray

