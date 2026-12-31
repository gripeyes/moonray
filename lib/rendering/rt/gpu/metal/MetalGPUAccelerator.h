// Copyright 2023-2024 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <moonray/rendering/geom/prim/Instance.h>

#include "MetalGPUMath.h"
#include "MetalGPUParams.h"
#include "MetalGPUSBTRecord.h"
#include "MetalGPUPrimitive.h"
#include "MetalGPUPrimitiveGroup.h"
#include "MetalGPUUtils.h"
#include "NativeVolumeBox.h"

#include <moonray/rendering/geom/Types.h>
#include <moonray/rendering/geom/prim/Primitive.h>
#include <scene_rdl2/scene/rdl2/RootShader.h>

#include <atomic>
#include <thread>
#include <tbb/concurrent_unordered_map.h>

namespace moonray {
namespace rt {

// Also in EmbreeAccelerator.cc
typedef tbb::concurrent_unordered_map<std::shared_ptr<geom::SharedPrimitive>,
        std::atomic<MetalGPUPrimitiveGroup*>, geom::SharedPtrHash> SharedGroupMap;


class EmbreeAccelerator;

class MetalGPUAccelerator
{
public:
    MetalGPUAccelerator(bool allowUnsupportedFeatures,
                       const uint32_t numCPUThreads,
                       const scene_rdl2::rdl2::Layer *layer,
                       const scene_rdl2::rdl2::SceneContext::GeometrySetVector& geometrySets,
                       const scene_rdl2::rdl2::Layer::GeometryToRootShadersMap* g2s,
                       std::vector<std::string>& warningMsgs,
                       std::string* errorMsg);
    ~MetalGPUAccelerator();

    std::string getGPUDeviceName() const;

    GPURegularRay* regularRayBuffer(uint32_t index, uint32_t count) const;
    bool intersect(const uint32_t queueIdx,
                   const uint32_t numRays,
                   const GPURegularRay* rays) const;

    GPURayIsect* getOutputIsectBuf(const uint32_t queueIdx) const;

    unsigned char* getOutputOcclusionBuf(const uint32_t queueIdx) const {
        return mIsOccludedBuf[queueIdx].cpu_ptr();
    }
    GPURay* getGPURaysBufUMA(const uint32_t queueIdx) const {
        return mRaysBuf[queueIdx].cpu_ptr();
    }
    void* getBundledOcclRaysBufUMA(const uint32_t queueIdx,
                                   const uint32_t numRays,
                                   const size_t stride) const;

    // Returns false if the GPU failed. The output isn't valid then.
    bool occluded(const uint32_t queueIdx,
                  const uint32_t numRays,
                  const GPURay* rays,
                  const void* bundledOcclRaysUMA,
                  const size_t bundledOcclRayStride) const;

    std::shared_ptr<void> keepStructures() const;

    // False requests a fresh accelerator when worker count or policy changes.
    bool refresh(bool allowUnsupportedFeatures, uint32_t numCPUThreads,
                 const scene_rdl2::rdl2::Layer* layer,
                 const scene_rdl2::rdl2::SceneContext::GeometrySetVector& geometrySets,
                 const scene_rdl2::rdl2::Layer::GeometryToRootShadersMap* g2s,
                 std::vector<std::string>& warnings, std::string* error);
    void setOcclusionPeer(const EmbreeAccelerator* peer) { mPeer = peer; }
    uint32_t cpuRayCount(uint32_t index) const { return mEncoderStates[index].tail; }
    size_t getCPUMemoryUsed() const;

    static uint32_t getRaysBufSize() { return mRaysBufSize; }

    void* instanceIdToInstancePtr(unsigned int instanceId) const;

    // The scene as the native renderer needs it. Kernels that trace rays must be
    // linked with this accelerator's intersection functions.
    struct NativeMesh
    {
        uint32_t record;            // index of its hit record
        uint32_t triangles;
        const HitGroupData* data;   // on the CPU, but its pointers are the GPU's
        const int* assignments;
        const unsigned* indices;
        const float* vertices;      // 4 floats each
        std::shared_ptr<void> structure;    // the same one while the points are the same
    };
    bool waitUntilReady() const;    // false when the scene did not reach the GPU
    uint64_t getGeneration() const { return mGeneration; }  // changes with the geometry
    // Empty unless something here cannot be drawn by the native renderer
    std::string findNativeObstacle(const std::vector<int>& attributes,
                                   bool& customMotion, bool& analytic, uint32_t& curveCount,
                                   std::vector<NativeVolumeBox>& boxes) const;
    std::vector<NativeMesh> getNativeMeshes() const;
    const HitGroupRecord* getNativeHitRecords() const { return mHitGroupRecordBuf.cpu_ptr(); }
    uint32_t getRecordCount() const { return mHitGroupRecordBuf.count(); }
    // Object to world, three rows of four. The identity where there is no instance.
    uint32_t nativeMotion() const { return mHasMotionBlur; }
    void getInstanceRows(uint32_t record, float* rows, float& shadowEpsilon,
                    const std::vector<int>& keys, std::vector<float>& values, uint32_t& first,
                    uint32_t& motion, uint32_t& keyCount) const;
    id<MTLDevice> getDevice() const { return mContext; }
    id<MTLLibrary> getLibrary() const { return mModule; }
    // Makes a native kernel for materials with these native::Features, or only loads one that was
    // made before. It may be called later than the accelerator lives and from any thread.
    using NativePipelineMaker = std::function<bool(uint64_t features, bool onlySaved,
                                                   id<MTLComputePipelineState>* pipeline,
                                                   id<MTLIntersectionFunctionTable>* table, std::string* errorMsg)>;
    NativePipelineMaker getNativePipelineMaker(const char* kernel, std::string* errorMsg) const;
    // Buffers 1 to 3 of the kernel
    void bindNative(id<MTLComputeCommandEncoder> encoder, id<MTLIntersectionFunctionTable> table) const;

private:
    NSArray* linkedFunctions(std::string* errorMsg) const;
    uint64_t mGeneration = 0;

    bool build(const scene_rdl2::rdl2::Layer *layer,
               const scene_rdl2::rdl2::SceneContext::GeometrySetVector& geometrySets,
               const scene_rdl2::rdl2::Layer::GeometryToRootShadersMap* g2s,
               std::vector<std::string>& warningMsgs,
               std::string* errorMsg);

    bool createPipeline(std::string* errorMsg);

    bool createShaderBindingTable(std::string* errorMsg);
    
    bool mAllowUnsupportedFeatures;

    void prepareEncoder(const uint32_t queueIdx) const;

    const EmbreeAccelerator* mPeer = nullptr;
    void traceTail(uint32_t index) const;
    void finishTail(uint32_t index) const;
    std::string mGPUDeviceName;

    id<MTLDevice> mContext;

    // The module corresponds to one .ptx file of compiled CUDA code.  Everything is in
    // one .metalLib source file so there is only one module.
    id<MTLLibrary> mModule;
    
    id<MTLComputePipelineState> mRayGenPSO = nil;
    id<MTLIntersectionFunctionTable> mIntersectFuncTable = nil;

    // Geometry is contained in primitive groups.  The root group is the root (non-shared/instanced)
    // geometry.  The shared groups are the same as the shared "scenes" in the CPU-side
    // EmbreeAccelerator.  These are referenced by GPUInstances.
    // For instancing/multi-level instancing, a primitive group may contain instances
    // that reference other primitive groups.
    MetalGPUPrimitiveGroup* mRootGroup;
    std::thread mUpdate;
    std::atomic<bool> mReady{true};
    std::atomic<bool> mFailed{false};
    void releaseScene();
    bool finishStructure(std::string* error);
    SharedGroupMap mSharedGroups;
    std::vector<const MetalGPUInstance*> mInstanceByUserID;
    std::vector<id<MTLAccelerationStructure>> mBottomLevelAS;

    // The Shader Binding Table provides data (records) for each of the GPUPrimitives that is
    // used in the various programs (intersection, closest hit, any hit.)  It maps 1:1
    // to the GPUPrimitives in the GAS objects above.  If you get these out of sync, you will
    // have a bad day.
//    OptixShaderBindingTable mSBT;

    // Buffers for the records in the Shader Binding Table.  Note how these match the
    // program groups.
    MetalGPUBuffer<HitGroupRecord> mHitGroupRecordBuf;
    std::vector<id<MTLBuffer>> mUsedIndirectResources;

    // Buffers needed to pass rays to the GPU and read back intersection results.
    // The rays buffer size is the same as the ray queue size in RenderDriver::createXPUQueue()
    // and was determined empirically through performance testing.
    static const unsigned int mRaysBufSize = 32768;

    mutable std::vector<MetalGPUBuffer<GPURay>> mRaysBuf;
    mutable std::vector<MetalGPUBuffer<unsigned char>> mIsOccludedBuf;

    // A parameters object that is globally available on the GPU side.
    mutable std::vector<MetalGPUBuffer<MetalGPUParams>> mParamsBuf;

    uint32_t mHasMotionBlur;

    mutable MetalGPUBuffer<float> mDebugBuf;
    
    struct CommandEncodingState {
        // Per-worker state. No handles survive the call to occluded().
        float cpuShare = 0.25f;
        uint32_t tail = 0;
        double submitted = 0;
        double traced = 0;
        std::unique_ptr<unsigned char[]> hits;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        id<MTL4CommandQueue> queue4 = nil;
        id<MTL4CommandAllocator> allocator = nil;
        id<MTL4CommandBuffer> commands = nil;
        id<MTL4ArgumentTable> arguments = nil;
        id<MTLResidencySet> residency = nil;
#endif
        id<MTLCommandQueue> mQueue = nil;
        id<MTLCommandBuffer> commandBuffer = nil;
        id<MTLComputeCommandEncoder> encoder = nil;
        id<MTLBuffer> cpuBuffer = nil;
        id<MTLBuffer> regular = nil;
    };

#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    static void releaseMetal4(CommandEncodingState& slot) API_AVAILABLE(macos(26.0));
    bool mUseMetal4 = false;
    bool dispatchMetal4(uint32_t index, uint32_t count) const API_AVAILABLE(macos(26.0));
#endif
    bool mSupportsRegular = false;
    bool mSupportsNative = false;
    std::string mNativeObstacle;
    bool mHasRoundLinear = false;
    bool dispatchRays(uint32_t queueIdx) const;
    static void discardEncoder(CommandEncodingState& state);
    
    // This is stores a GPU state for each CPU thread, allowning a lockless and
    // fully parallel 
    mutable std::vector<CommandEncodingState> mEncoderStates;
};

} // namespace rt
} // namespace moonray

