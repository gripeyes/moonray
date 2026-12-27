// Copyright 2023-2024 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "RayHandlers.h"
#include <moonray/rendering/rt/gpu/GPURay.h>
#include <atomic>

namespace moonray {
namespace pbr {

// False means no ray or statistic has been committed.
bool xpuRayBundleHandler(mcrt_common::ThreadLocalState *tls,
                         unsigned numRayStates,
                         RayState **rayStates,
                         const rt::GPURegularRay *gpuRays,
                         std::atomic<int>& threadsUsingGPU);

// Returns false if the CPU handler must process the batch.
bool xpuOcclusionQueryBundleHandler(mcrt_common::ThreadLocalState *tls,
                                    unsigned numRays,
                                    BundledOcclRay *rays,
                                    const rt::GPURay *gpuRays,
                                    std::atomic<int>& threadsUsingGPU);

} // namespace pbr
} // namespace moonray
