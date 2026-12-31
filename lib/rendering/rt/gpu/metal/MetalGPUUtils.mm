// Copyright 2023-2024 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#include "MetalGPUUtils.h"

#include <algorithm>
#include <sys/stat.h>
#include <utility>

#include <scene_rdl2/render/logging/logging.h>

#include "MetalGPUBuffer.h"
#include "MetalGPUPrimitive.h"

// #undef min  // or compile error with std::min in optix_stack_size.h
// #undef max
// #include <optix_stack_size.h>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>

// These utility functions all follow the same pattern: fill in Optix struct(s),
// call optix API function, handle errors.  The functions condense Optix's
// verbose low-level API into something much easier to read in the main GPUAccelerator
// code.

#define MAX_LOGSTRING_SIZE 2048

namespace moonray {
namespace rt {

id<MTLDevice>
createMetalContext()
{
    id<MTLDevice> device = nil;
    if (@available(macos 13.0, *)) {
        NSArray<id<MTLDevice>> *allDevices = MTLCopyAllDevices();
        for (id<MTLDevice> d in allDevices) {
            const char *device_name = [d.name UTF8String];
            if (strstr(device_name, "Apple")) {
                [device release];
                device = [d retain];
            }
        }
        [allDevices release];
    }

    return device;
}

bool
validateMetalContext(id<MTLDevice> device,
                     std::string* deviceName,
                     std::string* errorMsg)
{
    *errorMsg = "";

    int old_os = true;
    if (@available(macos 14.0, *)) {
        old_os = false;
    }

    if (old_os) {
        *errorMsg = "macOS is too old, must be 14.0 or greater";
        return false;
    }

    if (device == nil) {
        *errorMsg = "Only Apple Silicon GPU devices are supported";
        return false;
    }
    *deviceName = [device.name UTF8String];

    return true;
}

bool
createMetalLibrary(id<MTLDevice> device,
                  const std::string& metalLibPath,
                  id<MTLLibrary>* library,
                  std::string* errorMsg)
{
    std::ifstream metalLibFile(metalLibPath);
    if (metalLibFile.fail()) {
        *errorMsg = "Unable to load metallib file: " + metalLibPath;
        return false;
    }

    std::string lib = std::string((std::istreambuf_iterator<char>(metalLibFile)),
                      std::istreambuf_iterator<char>());

    char logString[MAX_LOGSTRING_SIZE];
    size_t logStringSize = sizeof(logString);
    
    NSURL *url = [NSURL fileURLWithPath:@(metalLibPath.c_str())];
    NSError *error = nil;

    *library = [device newLibraryWithURL:url
                                   error:&error];
    if (!*library) {
        const char *api_err = error ? [[error localizedDescription] UTF8String] : nullptr;
        *errorMsg = "Unable to load Metal Library.  Log: " + std::string(api_err?api_err:"nil");
        return false;
    }

    return true;
}

namespace {

NSURL*
savedPrograms(const char* name)
{
    NSURL* caches = [[NSFileManager defaultManager] URLsForDirectory:NSCachesDirectory
                                                           inDomains:NSUserDomainMask].firstObject;
    return [[caches URLByAppendingPathComponent:@"MoonRay" isDirectory:YES]
        URLByAppendingPathComponent:[@(name) stringByAppendingString:@".metalarchive"]];
}

id<MTLComputePipelineState>
loadPrograms(id<MTLDevice> device, MTLComputePipelineDescriptor* pipeline, NSURL* url)
{
    if (![url checkResourceIsReachableAndReturnError:nil]) return nil;
    MTLBinaryArchiveDescriptor* desc = [[MTLBinaryArchiveDescriptor alloc] init];
    desc.url = url;
    id<MTLBinaryArchive> archive = [device newBinaryArchiveWithDescriptor:desc error:nil];
    [desc release];
    if (!archive) return nil;
    pipeline.binaryArchives = @[archive];
    id<MTLComputePipelineState> state =
        [device newComputePipelineStateWithDescriptor:pipeline
                                              options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                           reflection:nullptr
                                                error:nil];
    pipeline.binaryArchives = nil;
    [archive release];
    return state;
}

// Without a place to save them they are only made again next time
void
savePrograms(id<MTLDevice> device, MTLComputePipelineDescriptor* pipeline, NSURL* url)
{
    MTLBinaryArchiveDescriptor* desc = [[MTLBinaryArchiveDescriptor alloc] init];
    id<MTLBinaryArchive> archive = [device newBinaryArchiveWithDescriptor:desc error:nil];
    [desc release];
    if (!archive) return;
    NSFileManager* files = [NSFileManager defaultManager];
    [files createDirectoryAtURL:url.URLByDeletingLastPathComponent
        withIntermediateDirectories:YES attributes:nil error:nil];
    // Other processes may read or write it at the same time
    NSURL* fresh = [url URLByAppendingPathExtension:[NSUUID UUID].UUIDString];
    NSError* error = nil;
    if ([archive addComputePipelineFunctionsWithDescriptor:pipeline error:&error] &&
        [archive serializeToURL:fresh error:&error]) {
        if (rename(fresh.fileSystemRepresentation, url.fileSystemRepresentation) != 0) {
            [files removeItemAtURL:fresh error:nil];
        }
    }
    if (error) {
        scene_rdl2::logging::Logger::info("GPU programs were not saved: ", [[error localizedDescription] UTF8String]);
    }
    [archive release];
}

} // anonymous namespace

std::vector<std::string>
getSavedPrograms(const std::string& prefix)
{
    std::vector<std::pair<time_t, std::string>> found;
    @autoreleasepool {
        NSURL* folder = savedPrograms("").URLByDeletingLastPathComponent;
        for (NSString* file in [[NSFileManager defaultManager] contentsOfDirectoryAtPath:folder.path error:nil]) {
            if (![file.pathExtension isEqualToString:@"metalarchive"]) continue;
            const std::string name = file.stringByDeletingPathExtension.UTF8String;
            struct stat info;
            if (name.compare(0, prefix.size(), prefix) != 0 ||
                stat([folder URLByAppendingPathComponent:file].fileSystemRepresentation, &info) != 0) continue;
            found.emplace_back(info.st_mtime, name);
        }
    }
    std::sort(found.rbegin(), found.rend());
    std::vector<std::string> names;
    for (auto& entry : found) names.push_back(std::move(entry.second));
    return names;
}

bool
createMetalRaygenKernel(id<MTLDevice> device,
                        id<MTLLibrary> library,
                        NSArray* linkedFunctions,
                        const char* functionName,
                        id<MTLComputePipelineState>* pso,
                        std::string* errorMsg,
                        MTLFunctionConstantValues* constants,
                        const char* savedAs,
                        bool onlySaved)
{
    NSString *entryPointName = [@(functionName) copy];

    NSError *error = nil;
    MTLFunctionDescriptor *desc = [MTLFunctionDescriptor functionDescriptor];
    desc.name = entryPointName;
    if (constants) desc.constantValues = constants;
    id<MTLFunction> function = [library newFunctionWithDescriptor:desc
                                                            error:&error];

    if (function == nil) {
        [entryPointName release];
        *errorMsg = "Error getting function \"" + std::string(functionName) + "\": " +
            (error ? [[error localizedDescription] UTF8String] : "not found");
        return false;
    }

    function.label = [entryPointName copy];
    [entryPointName release];
    error = nil;
    
    MTLPipelineOption pipelineOptions = MTLPipelineOptionNone;
    MTLComputePipelineDescriptor *computePipelineStateDescriptor =
        [[MTLComputePipelineDescriptor alloc] init];
    
    computePipelineStateDescriptor.linkedFunctions = [MTLLinkedFunctions linkedFunctions];
    computePipelineStateDescriptor.linkedFunctions.functions = linkedFunctions;
    computePipelineStateDescriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = true;
    computePipelineStateDescriptor.computeFunction = function;

    // Large programs take the driver many seconds. Every process of this user shares
    // the finished ones. Metal ignores those of other versions.
    NSURL* saved = savedAs ? savedPrograms(savedAs) : nil;
    if (saved) {
        *pso = loadPrograms(device, computePipelineStateDescriptor, saved);
        if (*pso != nil) {
            [function release];
            [computePipelineStateDescriptor release];
            return true;
        }
    }
    if (onlySaved) {
        *errorMsg = "not saved";
        [function release];
        [computePipelineStateDescriptor release];
        return false;
    }

    *pso = [device newComputePipelineStateWithDescriptor:computePipelineStateDescriptor
                                                 options:pipelineOptions
                                              reflection:nullptr
                                                   error:&error];
    if (*pso == nil) {
        *errorMsg = "Error creating pipeline \"" + std::string(functionName) + "\": " +
            (error ? [[error localizedDescription] UTF8String] : "unknown");
    }
    
    if (*pso != nil && saved) savePrograms(device, computePipelineStateDescriptor, saved);

    [function release];
    [computePipelineStateDescriptor release];
    computePipelineStateDescriptor = nil;
    return *pso != nil;
}

bool
createIntersectionFunctionTables(NSArray* linkedFunctions,
                                 id<MTLComputePipelineState> pso,
                                 id<MTLIntersectionFunctionTable>* intersectFuncTable,
                                 std::string* errorMsg)
{
    MTLIntersectionFunctionTableDescriptor *ift_desc =
        [[MTLIntersectionFunctionTableDescriptor alloc] init];
    
    ift_desc.functionCount = linkedFunctions.count;
    *intersectFuncTable = [pso newIntersectionFunctionTableWithDescriptor:ift_desc];
    if (*intersectFuncTable == nil) {
        [ift_desc release];
        *errorMsg = "Error creating intersection function table";
        return false;
    }
    
    // write the function handles into the table
    for (int i = 0; i < ift_desc.functionCount; i++) {
        id<MTLFunctionHandle> handle = [pso functionHandleWithFunction:linkedFunctions[i]];
        [*intersectFuncTable setFunction:handle atIndex:i];
    }

    [ift_desc release];
    ift_desc = nil;

    return true;
}

bool
createMetalAccel(id<MTLDevice> context,
                 id<MTLCommandQueue> queue,
                 std::atomic<int> &structuresBuilding,
                 MTLAccelerationStructureDescriptor* input,
                 NSString * aLabel,
                 bool compact,
                 id<MTLAccelerationStructure>* accelHandle,
                 id<MTLBuffer> tempBufferToFree,
                 std::string* errorMsg,
                 id<MTLAccelerationStructure> moved)
{
    MTLAccelerationStructureSizes accelSizes = [context
                                                accelerationStructureSizesWithDescriptor:input];
    // The GPU shares the Mac's memory. Let running builds release theirs first, and
    // leave the scene to the CPU when even a build on its own would take too much.
    const uint64_t needed = accelSizes.accelerationStructureSize + accelSizes.buildScratchBufferSize;
    const uint64_t budget = std::min<uint64_t>(context.recommendedMaxWorkingSetSize,
                                               NSProcessInfo.processInfo.physicalMemory / 5 * 2);
    while (structuresBuilding != 0 && context.currentAllocatedSize + needed > budget) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (context.currentAllocatedSize + needed > budget) {
        [tempBufferToFree release];
        *errorMsg = "The scene needs too much GPU memory (" +
            std::to_string((context.currentAllocatedSize + needed) >> 20) + " MB, limit " +
            std::to_string(budget >> 20) + " MB). Lower the subdivision level to use the GPU.";
        return false;
    }
    id<MTLAccelerationStructure> accel_uncompressed = [context
                                                       newAccelerationStructureWithSize:accelSizes.accelerationStructureSize];
    [accel_uncompressed setLabel:[NSString stringWithFormat:@"%@ - Uncompressed", aLabel]];
    id<MTLBuffer> scratchBuf = [context newBufferWithLength:std::max<NSUInteger>(16,
                                                    moved ? accelSizes.refitScratchBufferSize : accelSizes.buildScratchBufferSize)
                                                    options:MTLResourceStorageModePrivate];
    [scratchBuf setLabel:[NSString stringWithFormat:@"%@ - Scratch Buffer", aLabel]];
    id<MTLBuffer> sizeBuf = [context newBufferWithLength:8 options:MTLResourceStorageModeShared];
    [sizeBuf setLabel:[NSString stringWithFormat:@"%@ - Size Buffer", aLabel]];
    id<MTLCommandBuffer> accelCommands = [queue commandBuffer];
    id<MTLAccelerationStructureCommandEncoder> accelEnc =
        [accelCommands accelerationStructureCommandEncoder];
    if (!accel_uncompressed || !scratchBuf || !sizeBuf || !accelEnc) {
        [accelEnc endEncoding];
        [scratchBuf release];
        [tempBufferToFree release];
        [sizeBuf release];
        [accel_uncompressed release];
        *errorMsg = "Metal acceleration structure allocation or encoding failed";
        return false;
    }
    if (moved) {
        [accelEnc refitAccelerationStructure:moved
                                  descriptor:input
                                 destination:accel_uncompressed
                               scratchBuffer:scratchBuf
                         scratchBufferOffset:0];
    } else {
        [accelEnc buildAccelerationStructure:accel_uncompressed
                                  descriptor:input
                               scratchBuffer:scratchBuf
                         scratchBufferOffset:0];
    }
    if (compact) {
        [accelEnc writeCompactedAccelerationStructureSize:accel_uncompressed
                                                 toBuffer:sizeBuf
                                                   offset:0
                                             sizeDataType:MTLDataTypeULong];
    }
    [accelEnc endEncoding];
    [accelCommands addCompletedHandler:^(id<MTLCommandBuffer> command_buffer) {
        /* free temp resources */
        [scratchBuf release];
        [tempBufferToFree release];

        if (command_buffer.status == MTLCommandBufferStatusError) {
            // leave the handle nil, the caller checks it
            [sizeBuf release];
            [accel_uncompressed release];
            structuresBuilding--;
            return;
        }
        
        /* Compact the accel structure */
        uint64_t compressed_size = *(uint64_t*)sizeBuf.contents;
        if (!compact) {
            [sizeBuf release];
            *accelHandle = accel_uncompressed;
            structuresBuilding--;
            return;
        }
        [sizeBuf release];
        
        dispatch_async(dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0), ^{
            id<MTLCommandBuffer> accelCommands = [queue commandBuffer];
            id<MTLAccelerationStructureCommandEncoder> accelEnc =
                [accelCommands accelerationStructureCommandEncoder];
            id<MTLAccelerationStructure> accel = [context
                                                  newAccelerationStructureWithSize:compressed_size];
            if (!accelEnc || !accel) {
                [accelEnc endEncoding];
                [accel release];
                [accel_uncompressed release];
                structuresBuilding--;
                return;
            }
            [accel setLabel:[NSString stringWithFormat:@"%@ - Compressed", aLabel]];
            [accelEnc copyAndCompactAccelerationStructure:accel_uncompressed
                                  toAccelerationStructure:accel];
            [accelEnc endEncoding];

            [accelCommands addCompletedHandler:^(id<MTLCommandBuffer> command_buffer) {
                if (command_buffer.status == MTLCommandBufferStatusError) {
                    [accel release];
                } else {
                    *accelHandle = accel;
                }
                [accel_uncompressed release];
                structuresBuilding--;
            }];
            [accelCommands commit];
        });
    }];
    
    structuresBuilding++;
    [accelCommands commit];

    return true;

}

bool
createTrianglesGAS(id<MTLDevice> context,
                   id<MTLCommandQueue> queue,
                   std::atomic<int> &structuresBuilding,
                   const std::vector<MetalGPUTriMesh*>& triMeshes,
                   std::vector<id<MTLAccelerationStructure>>& accels,
                   std::string* errorMsg)
{
    bool enableMotionBlur = false;
    for (auto& tm : triMeshes) {
        if (tm->mEnableMotionBlur) {
            enableMotionBlur = true;
            break;
        }
    }

    accels.reserve(triMeshes.size());
    int accelIndex = 0;
    for (auto& tm : triMeshes) {
        
        bool edited = false;
        std::shared_ptr<MetalGPUTriangleStructure> moved;
        tm->mStructurePoints.clear();
        if (!enableMotionBlur) {
            const auto key = tm->getKey();
            if ((tm->mStructure = MetalGPUTriangleStructure::find(key))) {
                accels.push_back([tm->mStructure->mAccel retain]);
                ++accelIndex;
                continue;
            }
            // The next edit replaces it again, so making it small is not worth the wait
            moved = MetalGPUTriangleStructure::findShape(key);
            edited = moved != nullptr;
            if (edited) {
                tm->mStructurePoints = MetalGPUTriangleStructure::samplePoints(tm->mVertices.cpu_ptr(), tm->mNumVertices);
                if (moved->canMoveTo(tm->mStructurePoints)) tm->mStructurePoints = moved->mPoints;
                else moved = nullptr;
            }
        }
        scene_rdl2::logging::Logger::info("GPU: Creating AccelStruct for GPUMesh: ", tm->mName.c_str());
        MTLAccelerationStructureGeometryDescriptor *geomDesc;
        
        if (enableMotionBlur) {
            std::vector<MTLMotionKeyframeData*> verticesPtrs;
            verticesPtrs.reserve(2);
            for (int i = 0; i < 2; i++) {
                MTLMotionKeyframeData *keyFrame = [MTLMotionKeyframeData data];
                keyFrame.buffer = tm->mVertices.deviceptr();
                keyFrame.offset = tm->mVerticesPtrs[i];
                verticesPtrs.push_back(keyFrame);
            }
            
            MTLAccelerationStructureMotionTriangleGeometryDescriptor *geomDescMotion =
                [MTLAccelerationStructureMotionTriangleGeometryDescriptor descriptor];
            geomDescMotion.vertexBuffers = [NSArray arrayWithObjects:verticesPtrs.data()
                                                               count:verticesPtrs.size()];
            geomDescMotion.vertexStride = sizeof(*tm->mVertices.ptr());
            geomDescMotion.indexBuffer = tm->mIndices.deviceptr();
            geomDescMotion.indexBufferOffset = 0;
            geomDescMotion.indexType = MTLIndexTypeUInt32;
            geomDescMotion.triangleCount = tm->mNumFaces;
            geomDescMotion.intersectionFunctionTableOffset = 0;
            
            geomDesc = geomDescMotion;
        }
        else {
            MTLAccelerationStructureTriangleGeometryDescriptor *geomDescNoMotion =
                [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
            
            geomDescNoMotion.vertexBuffer = tm->mVertices.deviceptr();
            geomDescNoMotion.vertexBufferOffset = 0;
            geomDescNoMotion.vertexStride = sizeof(*tm->mVertices.ptr());
            geomDescNoMotion.indexBuffer = tm->mIndices.deviceptr();
            geomDescNoMotion.indexBufferOffset = 0;
            geomDescNoMotion.indexType = MTLIndexTypeUInt32;
            geomDescNoMotion.triangleCount = tm->mNumFaces;
            geomDescNoMotion.intersectionFunctionTableOffset = 0;
            
            geomDesc = geomDescNoMotion;
        }
        MTLPrimitiveAccelerationStructureDescriptor *accelDesc =
            [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        accelDesc.geometryDescriptors = @[geomDesc];

        if (enableMotionBlur) {
            accelDesc.motionStartTime = 0.0f;
            accelDesc.motionEndTime = 1.0f;
            accelDesc.motionStartBorderMode = MTLMotionBorderModeClamp;
            accelDesc.motionEndBorderMode = MTLMotionBorderModeClamp;
            accelDesc.motionKeyframeCount = 2;
        }
        if (edited) accelDesc.usage = MTLAccelerationStructureUsageRefit;
        accels.push_back(nil);
        if (!createMetalAccel(context,
                              queue,
                              structuresBuilding,
                              accelDesc,
                              @"GPUMesh: Accel Struct",
                              !edited,
                              &accels[accelIndex++],
                              nil,
                              errorMsg,
                              moved ? moved->mAccel : nil)) {
            return false;
        }
    }

    return true;

}

bool
createRoundCurvesGAS(id<MTLDevice> context,
                     id<MTLCommandQueue> queue,
                     std::atomic<int> &structuresBuilding,
                     const std::vector<MetalGPURoundCurves*>& roundCurves,
                     std::vector<id<MTLAccelerationStructure>>& accels,
                     std::string* errorMsg)
{
    accels.reserve(roundCurves.size());
    int accelIndex = 0;

    for (const auto& shape : roundCurves) {
        
        scene_rdl2::logging::Logger::info("GPU: Creating AccelStruct for GPUCurve: ", shape->mName.c_str());

        const bool enableMotionBlur = shape->mMotionSamplesCount > 1;
        const NSUInteger segmentControlPointCount = shape->mType == MTLCurveBasisLinear ? 2 : 4;
        // Embree's round linear curves are swept spheres, the other types are open
        const MTLCurveEndCaps endCaps =
            shape->mType == MTLCurveBasisLinear && shape->mSubType == MTLCurveTypeRound ?
            MTLCurveEndCapsSphere : MTLCurveEndCapsNone;
        
        MTLAccelerationStructureGeometryDescriptor *geomDesc;

        if (enableMotionBlur) {
            NSMutableArray<MTLMotionKeyframeData*> *controlPoints = [NSMutableArray arrayWithCapacity:2];
            NSMutableArray<MTLMotionKeyframeData*> *radii = [NSMutableArray arrayWithCapacity:2];
            for (int i = 0; i < 2; i++) {
                MTLMotionKeyframeData *controlPointFrame = [MTLMotionKeyframeData data];
                controlPointFrame.buffer = shape->mVertices.deviceptr();
                controlPointFrame.offset = shape->mVerticesPtrs[i];
                [controlPoints addObject:controlPointFrame];
                MTLMotionKeyframeData *radiusFrame = [MTLMotionKeyframeData data];
                radiusFrame.buffer = shape->mWidths.deviceptr();
                radiusFrame.offset = shape->mWidthsPtrs[i];
                [radii addObject:radiusFrame];
            }

            MTLAccelerationStructureMotionCurveGeometryDescriptor *geomDescMotion =
                [MTLAccelerationStructureMotionCurveGeometryDescriptor descriptor];
            geomDescMotion.curveType = shape->mSubType;
            geomDescMotion.curveBasis = shape->mType;
            geomDescMotion.curveEndCaps = endCaps;
            geomDescMotion.controlPointBuffers = controlPoints;
            geomDescMotion.controlPointCount = shape->mNumControlPoints;
            geomDescMotion.controlPointStride = sizeof(float3);
            geomDescMotion.controlPointFormat = MTLAttributeFormatFloat3;
            geomDescMotion.segmentCount = shape->mIndices.count();
            geomDescMotion.segmentControlPointCount = segmentControlPointCount;
            geomDescMotion.indexBuffer = shape->mIndices.deviceptr();
            geomDescMotion.indexType = MTLIndexTypeUInt32;
            geomDescMotion.radiusBuffers = radii;
            geomDescMotion.radiusStride = sizeof(float);
            geomDesc = geomDescMotion;
        } else {
            MTLAccelerationStructureCurveGeometryDescriptor *geomDescNoMotion =
                [MTLAccelerationStructureCurveGeometryDescriptor descriptor];
            geomDescNoMotion.curveType = shape->mSubType;
            geomDescNoMotion.curveBasis = shape->mType;
            geomDescNoMotion.curveEndCaps = endCaps;
            geomDescNoMotion.controlPointBuffer = shape->mVertices.deviceptr();
            geomDescNoMotion.controlPointCount = shape->mNumControlPoints;
            geomDescNoMotion.controlPointStride = sizeof(float3);
            geomDescNoMotion.controlPointFormat = MTLAttributeFormatFloat3;
            geomDescNoMotion.segmentCount = shape->mIndices.count();
            geomDescNoMotion.segmentControlPointCount = segmentControlPointCount;
            geomDescNoMotion.indexBuffer = shape->mIndices.deviceptr();
            geomDescNoMotion.indexType = MTLIndexTypeUInt32;
            geomDescNoMotion.radiusBuffer = shape->mWidths.deviceptr();
            geomDescNoMotion.radiusStride = sizeof(float);
            geomDesc = geomDescNoMotion;
        }

        MTLPrimitiveAccelerationStructureDescriptor *accelDesc =
            [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        accelDesc.geometryDescriptors = @[geomDesc];

        if (enableMotionBlur) {
            accelDesc.motionStartTime = 0.0f;
            accelDesc.motionEndTime = 1.0f;
            accelDesc.motionStartBorderMode = MTLMotionBorderModeClamp;
            accelDesc.motionEndBorderMode = MTLMotionBorderModeClamp;
            accelDesc.motionKeyframeCount = 2;
        }

        accels.push_back(nil);
        
        if (!createMetalAccel(context,
                              queue,
                              structuresBuilding,
                              accelDesc,
                              @"GPUCurve: Accel Struct",
                              true,
                              &accels[accelIndex++],
                              nil,
                              errorMsg)) {
            return false;
        }

    }

    return true;
}

bool
createCustomPrimitivesGAS(id<MTLDevice> context,
                          id<MTLCommandQueue> queue,
                          std::atomic<int> &structuresBuilding,
                          const std::vector<MetalGPUCustomPrimitive*>& primitives,
                          std::vector<id<MTLAccelerationStructure>>& accels,
                          std::string* errorMsg)
{
    accels.reserve(primitives.size());
    int accelIndex = 0;

    // OptixAabb should be the same size and layout as MTLAxisAlignedBoundingBox
    static_assert(sizeof(MTLAxisAlignedBoundingBox) == sizeof(OptixAabb));

    for (const auto& primitive : primitives) {
        std::vector<OptixAabb> aabbs;
        primitive->getPrimitiveAabbs(&aabbs);

        // released by createMetalAccel() when the build has finished
        id<MTLBuffer> aabbsBuf = [context newBufferWithBytes:aabbs.data()
                                                      length:aabbs.size() * sizeof(OptixAabb)
                                                     options:MTLResourceStorageModeShared];
        if (!aabbsBuf) {
            *errorMsg = "Metal bounding box allocation failed";
            return false;
        }
        [aabbsBuf setLabel:@"Axis Aligned Bounding Box Buffer"];

        MTLAccelerationStructureBoundingBoxGeometryDescriptor *geomDesc =
            [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
        geomDesc.boundingBoxBuffer = aabbsBuf;
        geomDesc.boundingBoxBufferOffset = 0;
        geomDesc.boundingBoxCount = aabbs.size();
        geomDesc.boundingBoxStride = sizeof(OptixAabb);
        geomDesc.intersectionFunctionTableOffset = primitive->getFuncTableOffset();
        
        MTLPrimitiveAccelerationStructureDescriptor *accelDesc =
            [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        accelDesc.geometryDescriptors = @[geomDesc];

        accels.push_back(nil);
        if (!createMetalAccel(context,
                              queue,
                              structuresBuilding,
                              accelDesc,
                              @"CustomPrim: Accel Struct",
                              true,
                              &accels[accelIndex++],
                              aabbsBuf,
                              errorMsg)) {
            return false;
        }
    }
    
    return true;
}

} // namespace rt
} // namespace moonray


