// Copyright 2023-2024 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>



#if defined(MOONRAY_USE_OPTIX) || defined(MOONRAY_USE_METAL)

#ifdef MOONRAY_USE_OPTIX
    #include "optix/OptixGPUAccelerator.h"
#define GPUAcceleratorType OptixGPUAccelerator
#endif 

#ifdef MOONRAY_USE_METAL
    #include "metal/MetalGPUAccelerator.h"
#define GPUAcceleratorType MetalGPUAccelerator
#endif 

#include "GPUAccelerator.h"

#ifndef __APPLE__
// This header must be included in exactly one .cc file for the link to succeed
#include <optix_function_table_definition.h>
#endif

namespace moonray {
namespace rt {

GPUAccelerator::GPUAccelerator(bool allowUnsupportedFeatures,
                               const uint32_t numCPUThreads,
                               const scene_rdl2::rdl2::Layer *layer,
                               const scene_rdl2::rdl2::SceneContext::GeometrySetVector& geometrySets,
                               const scene_rdl2::rdl2::Layer::GeometryToRootShadersMap* g2s,
                               std::vector<std::string>& warningMsgs,
                               std::string* errorMsg)
{
    mImpl.reset(new GPUAcceleratorType(
        allowUnsupportedFeatures, numCPUThreads, layer, geometrySets, g2s, warningMsgs, errorMsg));
    if (!errorMsg->empty()) {
        // Something went wrong so free everything
        // Output the error to Logger::error so we are guaranteed to see it
        scene_rdl2::logging::Logger::error("GPU: " + *errorMsg + "   ...falling back to CPU vectorized mode");
        mImpl.reset();
    }
}

GPUAccelerator::~GPUAccelerator()
{
}

std::string
GPUAccelerator::getGPUDeviceName() const
{
    return mImpl->getGPUDeviceName();
}

#ifdef __APPLE__
GPURegularRay*
GPUAccelerator::regularRayBuffer(uint32_t queueIdx, uint32_t count) const
{
#ifdef MOONRAY_USE_METAL
    return mImpl->regularRayBuffer(queueIdx, count);
#else
    return nullptr;
#endif
}
#endif

bool
GPUAccelerator::intersect(const uint32_t queueIdx,
                          const uint32_t numRays,
                          const GPURegularRay* rays) const
{
#ifdef MOONRAY_USE_METAL
    return mImpl->intersect(queueIdx, numRays, rays);
#else
    mImpl->intersect(queueIdx, numRays, rays);
    return true;
#endif
}

GPURayIsect*
GPUAccelerator::getOutputIsectBuf(const uint32_t queueIdx) const
{
    return mImpl->getOutputIsectBuf(queueIdx);
}

GPURay*
GPUAccelerator::getGPURaysBufUMA(const uint32_t queueIdx) const
{
    return mImpl->getGPURaysBufUMA(queueIdx);
}

void*
GPUAccelerator::getBundledOcclRaysBufUMA(const uint32_t queueIdx, uint32_t numRays, size_t stride) const
{
    return mImpl->getBundledOcclRaysBufUMA(queueIdx, numRays, stride);
}

#if MOONRAY_USE_METAL
std::shared_ptr<void>
GPUAccelerator::keepStructures() const
{
    return mImpl->keepStructures();
}

bool
GPUAccelerator::refresh(bool allowUnsupportedFeatures, uint32_t numCPUThreads,
                 const scene_rdl2::rdl2::Layer* layer,
                 const scene_rdl2::rdl2::SceneContext::GeometrySetVector& geometrySets,
                 const scene_rdl2::rdl2::Layer::GeometryToRootShadersMap* g2s,
                 std::vector<std::string>& warnings, std::string* error)
{
    return mImpl->refresh(allowUnsupportedFeatures, numCPUThreads, layer, geometrySets,
                          g2s, warnings, error);
}

void
GPUAccelerator::setOcclusionPeer(const EmbreeAccelerator* peer)
{
    mImpl->setOcclusionPeer(peer);
}
#endif

bool
GPUAccelerator::occluded(const uint32_t queueIdx,
                         const uint32_t numRays,
                         const GPURay* rays,
                         const void* bundledOcclRaysUMA,
                         size_t bundledOcclRayStride) const
{
#ifdef MOONRAY_USE_METAL
    return mImpl->occluded(queueIdx, numRays, rays, bundledOcclRaysUMA, bundledOcclRayStride);
#else
    mImpl->occluded(queueIdx, numRays, rays, bundledOcclRaysUMA, bundledOcclRayStride);
    return true;
#endif
}

unsigned char*
GPUAccelerator::getOutputOcclusionBuf(const uint32_t queueIdx) const
{
    return mImpl->getOutputOcclusionBuf(queueIdx);
}

size_t
GPUAccelerator::getCPUMemoryUsed() const
{
    return mImpl->getCPUMemoryUsed();
}

uint32_t
GPUAccelerator::getRaysBufSize()
{
    return GPUAcceleratorType::getRaysBufSize();
}

void*
GPUAccelerator::instanceIdToInstancePtr(unsigned int instanceId) const
{
    return mImpl->instanceIdToInstancePtr(instanceId);
}

} // namespace rt
} // namespace moonray

#else // not MOONRAY_USE_OPTIX nor MOONRAY_USE_METAL

#include "GPUAccelerator.h"

namespace moonray {
namespace rt {

GPUAccelerator::GPUAccelerator(bool /*allowUnsupportedFeatures*/,
                               const uint32_t numCPUThreads,
                               const scene_rdl2::rdl2::Layer* /*layer*/,
                               const scene_rdl2::rdl2::SceneContext::GeometrySetVector& /*geometrySets*/,
                               const scene_rdl2::rdl2::Layer::GeometryToRootShadersMap* /*g2s*/,
                               std::vector<std::string>& /*warningMsgs*/,
                               std::string* errorMsg)
{
   *errorMsg = "GPU mode not enabled in this build";
   scene_rdl2::logging::Logger::error("GPU: " + *errorMsg + "   ...falling back to CPU vectorized mode");
}

GPUAccelerator::~GPUAccelerator()
{
}

std::string
GPUAccelerator::getGPUDeviceName() const
{
    return "";
}

#ifdef __APPLE__
GPURegularRay*
GPUAccelerator::regularRayBuffer(uint32_t queueIdx, uint32_t count) const
{
#ifdef MOONRAY_USE_METAL
    return mImpl->regularRayBuffer(queueIdx, count);
#else
    return nullptr;
#endif
}
#endif

bool
GPUAccelerator::intersect(const uint32_t /*queueIdx*/,
                          const uint32_t /*numRays*/,
                          const GPURegularRay* /*rays*/) const
{
    return false;
}

GPURayIsect*
GPUAccelerator::getOutputIsectBuf(const uint32_t /*queueIdx*/) const
{
    return nullptr;
}

GPURay*
GPUAccelerator::getGPURaysBufUMA(const uint32_t /* queueIdx */) const
{
    return nullptr;
}

void*
GPUAccelerator::getBundledOcclRaysBufUMA(const uint32_t /* queueIdx */,
                                         const uint32_t /* numRays */,
                                         const size_t /* stride */) const
{
    return nullptr;
}

bool
GPUAccelerator::occluded(const uint32_t /* queueIdx */,
                         const uint32_t /* numRays */,
                         const GPURay* /* rays */,
                         const void* /* bundledOcclRaysUMA */,
                         const size_t /* bundledOcclRayStride */) const
{
    return false;
}

unsigned char*
GPUAccelerator::getOutputOcclusionBuf(const uint32_t /*queueIdx*/) const
{
    return nullptr;
}

size_t
GPUAccelerator::getCPUMemoryUsed() const
{
    return 0;
}

uint32_t
GPUAccelerator::getRaysBufSize()
{
    return 0;
}

void*
GPUAccelerator::instanceIdToInstancePtr(unsigned int instanceId) const
{
    return nullptr;
}

} // namespace rt
} // namespace moonray

#endif // not MOONRAY_USE_OPTIX || MOONRAY_USE_METAL


uint32_t
moonray::rt::GPUAccelerator::cpuRayCount(uint32_t queueIdx) const
{
#if MOONRAY_USE_METAL
    return mImpl->cpuRayCount(queueIdx);
#else
    (void)queueIdx;
    return 0;
#endif
}
