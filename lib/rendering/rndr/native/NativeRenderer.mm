// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#include "NativeCameraPipeline.h"
#include "NativeRenderer.h"
#include "NativeOutputSampleMap.h"
#include "NativeOutputCryptomatte.h"
#include "NativeOutputDeep.h"
#include "NativeOutputDeepVolume.h"
#include "NativeOutputHeatMap.h"
#include "NativeScene.h"

#include <moonray/rendering/geom/prim/BVHUserData.h>
#include <moonray/rendering/pbr/core/Aov.h>
#include <moonray/rendering/pbr/core/Scene.h>
#include <moonray/rendering/pbr/camera/Camera.h>
#include <moonray/rendering/pbr/core/Cryptomatte.h>
#include <moonray/rendering/pbr/core/Distribution.h>
#include <moonray/rendering/pbr/integrator/WalkAlbedo.h>
#include <moonray/rendering/rndr/Film.h>
#include <moonray/rendering/rndr/rndr.h>
#include <moonray/rendering/rt/GeometryManager.h>
#include <moonray/rendering/rt/gpu/GPUAccelerator.h>
#include <moonray/rendering/rt/gpu/metal/MetalGPUAccelerator.h>
#include <moonray/rendering/rt/gpu/metal/MetalGPUUtils.h>
#include "NativePointCoordinatePacking.h"
#include <moonray/rendering/shading/TextureColorManagement.h>
#include <moonray/rendering/shading/bsdf/cook_torrance/energy_compensation/ReflectionAlbedo.h>
#include <moonray/rendering/shading/bsdf/cook_torrance/energy_compensation/TransmissionAlbedo.h>
#include <moonray/rendering/shading/bsdf/fabric/VelvetAlbedo.h>
#include <scene_rdl2/render/logging/logging.h>
#include <scene_rdl2/render/util/GetEnv.h>

#include <OpenImageIO/imagebuf.h>
#include <OpenImageIO/imageio.h>

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#import <Metal/Metal.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <cstdlib>
#include <cstdio>
#include <map>
#include <mutex>
#include <pthread.h>
#include <string_view>
#include <sys/stat.h>
#include <thread>

namespace moonray {
namespace rndr {

using scene_rdl2::logging::Logger;

namespace {

constexpr uint32_t sMaxPaths = 1u << 18;

/// Releases what it holds. These files are compiled without ARC.
template <typename T>
class Held
{
public:
    Held() = default;
    explicit Held(T object) : mObject(object) {}
    Held(Held&& other) noexcept : mObject(other.mObject) { other.mObject = nil; }
    Held& operator=(Held&& other) noexcept { std::swap(mObject, other.mObject); return *this; }
    Held(const Held&) = delete;
    Held& operator=(const Held&) = delete;
    ~Held() { [mObject release]; }
    operator T() const { return mObject; }
    T get() const { return mObject; }
private:
    T mObject = nil;
};

using Buffer = Held<id<MTLBuffer>>;

struct LoadedTile
{
    Held<id<MTLTexture>> mTexture;
    time_t mModified = 0;
    bool mUsed = false;
    bool mPostFilterGamma = false;
};

time_t
modified(const std::string& file)
{
    struct stat info;
    return stat(file.c_str(), &info) == 0 ? info.st_mtime : 0;
}

} // anonymous namespace

struct NativeRenderer::Impl
{
    std::string mObstacle;
    bool mFailed = false;
    std::string mSteps;                 // time of each preparation step
    double mPrepSeconds = 0;

    id<MTLDevice> mDevice = nil;                // the accelerator's
    Held<id<MTLCommandQueue>> mQueue;
    Held<id<MTLComputePipelineState>> mClear, mBegin, mPrepare, mStep;
    Held<id<MTLIntersectionFunctionTable>> mTable;
    const rt::MetalGPUAccelerator* mAccelerator = nullptr;
    // Separate the intersection ABI from the two shader feature words.
    uint32_t mMotion = 0;                    // selects the intersection kernel
    uint64_t mFeatures = 0;                 // pipeline key for mStep
    uint64_t mWanted = 0;                   // pipeline key for the scene
    // The program for just the features in use, made while a more general one draws
    struct Making
    {
        uint64_t features = 0;
        uint32_t motion = 0;
        std::string error;
        Held<id<MTLComputePipelineState>> step;
        Held<id<MTLIntersectionFunctionTable>> table;
        std::atomic<bool> done{false};
    };
    std::shared_ptr<Making> mMaking;
    bool mPreparing = false;                // nothing can draw yet
    uint64_t mGeneration = 0;
    bool mAttributeMotion = false;
    std::vector<int> mBakedAttributes;
    std::vector<float> mBakedMissing;
    struct BakedMesh
    {
        uint64_t serial;
        std::shared_ptr<void> structure;
        size_t assignments;
        uint32_t triangles;
        bool quad;
        native::Mesh mesh;
    };
    std::vector<BakedMesh> mBakedMeshes;

    NativeScene mScene;
    Buffer mFrame, mMeshes, mCorners, mAttributes, mAssignments, mMaterials, mTextures, mMapInstructions,
           mLights, mLightLists, mMedia, mVolumeGrids,
        mDistributions, mInstances, mLayers, mTables, mTileTable, mFilters, mCurves,
        mPhysicalLayers, mCorrections, mAdjustments, mToonData, mGlitterData;
    Buffer mPaths, mWalks, mSignedRays, mLive[2], mCounts, mArguments, mPixels, mLayerValues, mPixelList;
    Buffer mDeepVolumeRays;
    uint32_t mPixelCapacity = 0, mLayerFloats = 0;
    std::map<std::string, LoadedTile> mTiles;
    std::vector<Held<id<MTLTexture>>> mLightTextures;
    std::vector<id<MTLTexture>> mTileOrder;     // borrowed from the two above

    bool stop(const std::string& why)
    {
        mObstacle = why;
        return false;
    }

    bool fail(const std::string& why)
    {
        mFailed = true;
        Logger::error("Native Metal: ", why);
        return stop(why);
    }

    template <typename T>
    bool upload(Buffer& buffer, const std::vector<T>& data)
    {
        // The GPU may not read a buffer of no length
        const size_t bytes = std::max<size_t>(data.size() * sizeof(T), 16);
        if ([buffer.get() length] < bytes || [buffer.get() length] > 4 * bytes + 65536) {
            buffer = Buffer([mDevice newBufferWithLength:bytes options:MTLResourceStorageModeShared]);
            if (!buffer) return fail("not enough GPU memory");
        }
        if (!data.empty()) memcpy([buffer.get() contents], data.data(), data.size() * sizeof(T));
        return true;
    }

    bool preparePipelines(const rt::MetalGPUAccelerator& accelerator, bool interactive);
    void make(uint64_t features, const rt::MetalGPUAccelerator::NativePipelineMaker& maker, bool wanted = false);
    void takeMade();
    id<MTLTexture> loadTile(const NativeImage& image, const std::string& file, uint32_t largest,
                           bool& postFilterGamma);
    bool loadTextures(const std::function<bool()>& cancelled);
    void loadLightImages();
    bool prepareGeometry(const FrameState& fs, const rt::MetalGPUAccelerator& accelerator,
                         const std::function<bool()>& cancelled);
    void bindScene(id<MTLComputeCommandEncoder> encoder) const;
};

void
NativeRenderer::Impl::make(uint64_t features, const rt::MetalGPUAccelerator::NativePipelineMaker& maker, bool wanted)
{
    // It takes seconds, and nobody waits for it: not a closed viewport and not the end of the program
    static std::atomic<bool> leaving{false};
    static const int registered = std::atexit([] { leaving = true; });
    (void)registered;
    // Edits and other viewports ask again while it runs. One thread is enough.
    static std::mutex mutex;
    static std::map<std::pair<uint32_t, uint64_t>, std::weak_ptr<Making>> running;
    std::lock_guard<std::mutex> guard(mutex);
    auto& entry = running[{mMotion, features}];
    if (const auto other = entry.lock(); other && !other->done) {
        mMaking = other;
        return;
    }
    auto making = std::make_shared<Making>();
    making->features = features;
    making->motion = mMotion;
    mMaking = making;
    entry = making;
    std::thread([making, maker, wanted] {
        pthread_set_qos_class_self_np(wanted ? QOS_CLASS_USER_INITIATED : QOS_CLASS_UTILITY, 0);
        @autoreleasepool {
            id<MTLComputePipelineState> step = nil;
            id<MTLIntersectionFunctionTable> table = nil;
            std::string error;
            const bool made = maker(making->features, false, &step, &table, &error);
            if (leaving) return;
            making->step = Held<id<MTLComputePipelineState>>(made ? step : nil);
            making->table = Held<id<MTLIntersectionFunctionTable>>(made ? table : nil);
            making->error = error;
            making->done = true;
        }
    }).detach();
}

// Both programs give the same picture
void
NativeRenderer::Impl::takeMade()
{
    if (!mMaking || !mMaking->done || !mMaking->step.get() || mMaking->features != mWanted) return;
    // Another viewport may use them too
    mStep = Held<id<MTLComputePipelineState>>([mMaking->step.get() retain]);
    mTable = Held<id<MTLIntersectionFunctionTable>>([mMaking->table.get() retain]);
    mFeatures = mMaking->features;
    mMaking.reset();
}

bool
NativeRenderer::Impl::preparePipelines(const rt::MetalGPUAccelerator& accelerator, bool interactive)
{
    // Scenes do not pay for what their materials and lights do not use
    // A different intersection signature can never reuse the previous
    // pipeline, even when its material specialization is a superset.
    const uint32_t motion = accelerator.nativeMotion();
    const uint32_t curveFeatures = mScene.mFrame.curveCount ? native::EXTRA_CURVES : 0u;
    const uint64_t extra = uint64_t{mScene.extraFeatures() | curveFeatures} << 32;
    const uint64_t full = native::FEATURE_ALL | extra;
    mWanted = mScene.features() | extra | (mScene.mFrame.analytic ? native::FEATURE_ANALYTIC : 0);
    const bool same = sameNativeCameraPipeline(mMotion, mFeatures, motion, extra) && mStep.get() &&
                      mDevice == accelerator.getDevice() && mAccelerator == &accelerator;
    if (same) takeMade();
    if (same && mFeatures == mWanted) return true;
    if (same && (mFeatures & mWanted) == mWanted && mMaking && mMaking->features == mWanted) return true;

    std::string error;
    const auto maker = accelerator.getNativePipelineMaker(nativeStepKernel(motion), &error);
    if (!maker) return fail(error);
    const auto use = [&](uint64_t features, bool onlySaved) {
        id<MTLComputePipelineState> step = nil;
        id<MTLIntersectionFunctionTable> table = nil;
        if (!maker(features, onlySaved, &step, &table, &error)) return false;
        mStep = Held<id<MTLComputePipelineState>>(step);
        mTable = Held<id<MTLIntersectionFunctionTable>>(table);
        mFeatures = features;
        return true;
    };

    const auto waited = std::move(mMaking);
    if (same) mMaking = waited;
    else {
        mStep = {};
        mTable = {};
        mMotion = motion;
        mDevice = accelerator.getDevice();
        mAccelerator = &accelerator;
        mGeneration = 0;
        mQueue = Held<id<MTLCommandQueue>>([mDevice newCommandQueue]);
        mQueue.get().label = @"MoonRay native";
        const auto simple = [&](NSString* name, Held<id<MTLComputePipelineState>>& pipeline) {
            NSError* error = nil;
            Held<id<MTLFunction>> function;
            if ([name isEqualToString:@"nativeBegin"] || [name isEqualToString:@"nativeClear"]) {
                const uint32_t extraFeatures = uint32_t(extra >> 32);
                MTLFunctionConstantValues* constants = [[MTLFunctionConstantValues alloc] init];
                [constants setConstantValue:&extraFeatures type:MTLDataTypeUInt atIndex:1];
                function = Held<id<MTLFunction>>([accelerator.getLibrary() newFunctionWithName:name
                                                          constantValues:constants error:&error]);
                [constants release];
            } else {
                function = Held<id<MTLFunction>>([accelerator.getLibrary() newFunctionWithName:name]);
            }
            if (function) {
                pipeline = Held<id<MTLComputePipelineState>>(
                    [mDevice newComputePipelineStateWithFunction:function error:&error]);
            }
            return pipeline.get() != nil;
        };
        if (!simple(@"nativeClear", mClear) || !simple(@"nativeBegin", mBegin) || !simple(@"nativePrepare", mPrepare)) {
            return fail("the GPU programs are missing");
        }
    }

    const bool waitedForThis = waited && waited->features == mWanted && waited->motion == motion;
    // precompile_gpu.sh makes programs for common scenes ahead of time, given as feature keys
    if (const char* keys = std::getenv("MOONRAY_NATIVE_PRECOMPILE")) {
        for (char* next = nullptr; *keys; keys = next) {
            const uint64_t features = std::strtoull(keys, &next, 10);
            if (next == keys) break;
            if (*next == ',') ++next;
            const double start = scene_rdl2::util::getSeconds();
            const bool made = use(features, false);
            Logger::info("Native Metal: GPU programs ", features, made ? " ready after " : " failed after ",
                         int(scene_rdl2::util::getSeconds() - start), " s", made ? "" : ": ", made ? "" : error);
        }
    }

    if (use(mWanted, true)) return true;
    if ((same && (mFeatures & mWanted) == mWanted) || use(full, true)) {
        make(mWanted, maker);
        return true;
    }
    // Another scene may have left a program that can do more than this one needs
    const std::string prefix = std::string("native-") + nativeStepKernel(motion) + "-";
    int tries = 0;
    for (const std::string& name : rt::getSavedPrograms(prefix)) {
        const uint64_t features = std::strtoull(name.c_str() + prefix.size(), nullptr, 10);
        if ((features >> 32) != (mWanted >> 32) || (features & mWanted) != mWanted) continue;
        if (use(features, true)) {
            make(mWanted, maker);
            return true;
        }
        if (++tries == 4) break;
    }
    if (interactive && drawsWhilePreparing()) {
        if (waitedForThis && waited->done && !waited->step.get()) return fail(waited->error);
        // Without a place to save them they are made once more, below
        if (!waitedForThis || !waited->done) {
            make(mWanted, maker, true);
            mPreparing = true;
            return stop("the GPU programs are being made");
        }
    }
    Logger::info("Native Metal: making the GPU programs. This takes a while the first time in a new version.");
    if (!use(mWanted, false)) return fail(error);
    // The next edit may use more
    if (interactive && mWanted != full) make(full, maker);
    return true;
}

/// Reads one image with its smaller versions. 8 bit files stay 8 bit: colour is
/// kept as sRGB, which the GPU decodes before it filters.
id<MTLTexture>
NativeRenderer::Impl::loadTile(const NativeImage& image, const std::string& file, uint32_t largest,
                           bool& postFilterGamma)
{
    auto input = OIIO::ImageInput::open(file);
    if (!input) return nil;
    int level = 0;
    OIIO::ImageSpec spec = input->spec();
    while (uint32_t(std::max(spec.width, spec.height)) > largest && input->seek_subimage(0, level + 1)) {
        spec = input->spec();
        ++level;
    }

    const bool moments = image.mChannelCount != 0;
    const int channels = moments ? image.mChannelCount : std::min(spec.nchannels, 4);
    const int endChannel = image.mFirstChannel + channels;
    if (endChannel > spec.nchannels) return nil;
    const bool bytes = !moments && spec.format == OIIO::TypeDesc::UINT8;
    OCIO::ConstCPUProcessorRcPtr processor;
    bool gamma = false;
    if (!image.mRaw) {
        auto made = shading::texture_color_management::createTextureProcessor(
            file, image.mColorSpace, shading::texture_color_management::bakedColorSpace(spec));
        processor = made.mProcessor;
        gamma = made.mUseLegacyFallback && bytes &&
            (image.mGammaMode == 1 || (image.mGammaMode == 2 && spec.nchannels >= 3));
    }
    postFilterGamma = gamma && image.mPostFilterGamma;
    gamma = gamma && !postFilterGamma;
    const bool converted = processor || gamma;
    MTLPixelFormat format = bytes ? MTLPixelFormatRGBA8Unorm : MTLPixelFormatRGBA16Float;
    if (bytes && converted) format = MTLPixelFormatRGBA8Unorm_sRGB;
    else if (channels == 1) format = bytes ? MTLPixelFormatR8Unorm : MTLPixelFormatR16Float;
    if (moments) format = MTLPixelFormatRGBA32Float;

    MTLTextureDescriptor* descriptor =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:spec.width height:spec.height mipmapped:YES];
    descriptor.usage = MTLTextureUsageShaderRead;
    descriptor.storageMode = MTLStorageModeShared;
    if (channels == 1 && !converted) {
        // MoonRay reads missing channels as 0
        descriptor.swizzle = MTLTextureSwizzleChannelsMake(MTLTextureSwizzleRed, MTLTextureSwizzleZero,
                                                           MTLTextureSwizzleZero, MTLTextureSwizzleZero);
    }
    id<MTLTexture> texture = [mDevice newTextureWithDescriptor:descriptor];
    if (!texture) return nil;

    const bool one = format == MTLPixelFormatR8Unorm || format == MTLPixelFormatR16Float;
    const int stored = one ? 1 : 4;
    bool complete = true;
    std::vector<uint8_t> out;
    const auto upload = [&](const float* pixels, NSUInteger m, int width, int y, int rows) {
        if (moments) {
            [texture replaceRegion:MTLRegionMake2D(0, y, width, rows)
                       mipmapLevel:m withBytes:pixels bytesPerRow:size_t(width) * 4 * sizeof(float)];
            return;
        }
        const size_t values = size_t(width) * rows * stored;
        const auto value = [&](size_t i) { return one ? pixels[4 * i] : pixels[i]; };
        if (bytes) {
            out.resize(values);
            for (size_t i = 0; i < values; ++i) {
                float v = std::min(std::max(value(i), 0.f), 1.f);
                if (converted && i % 4 != 3) v = v <= .0031308f ? 12.92f * v : 1.055f * powf(v, 1.f / 2.4f) - .055f;
                out[i] = uint8_t(v * 255.f + .5f);
            }
        } else {
            out.resize(values * sizeof(__fp16));
            auto* half = reinterpret_cast<__fp16*>(out.data());
            for (size_t i = 0; i < values; ++i) half[i] = __fp16(std::min(std::max(value(i), -65504.f), 65504.f));
        }
        [texture replaceRegion:MTLRegionMake2D(0, y, width, rows)
                   mipmapLevel:m
                     withBytes:out.data()
                   bytesPerRow:out.size() / rows];
    };
    // Adds rows of one size, starting at an even one, to the next smaller size
    const auto shrink = [](const float* pixels, int width, int height, int y, int rows, std::vector<float>& smaller) {
        const int w = std::max(1, width / 2), h = std::max(1, height / 2);
        smaller.resize(size_t(w) * h * 4);
        for (int sy = y / 2; sy < h && 2 * sy < y + rows; ++sy) {
            for (int x = 0; x < w; ++x) {
                const int x0 = std::min(2 * x, width - 1), x1 = std::min(2 * x + 1, width - 1);
                const int y0 = 2 * sy - y, y1 = std::min(2 * sy + 1, height - 1) - y;
                for (int c = 0; c < 4; ++c) {
                    const auto at = [&](int px, int py) { return pixels[4 * (size_t(py) * width + px) + c]; };
                    smaller[4 * (size_t(sy) * w + x) + c] = .25f * (at(x0, y0) + at(x1, y0) + at(x0, y1) + at(x1, y1));
                }
            }
        }
    };

    // A whole image as float would take many times its size, so files are read in strips
    std::vector<float> row, strip, pixels, smaller;
    int width = spec.width, height = spec.height;
    NSUInteger m = 0;
    for (bool more = true; more && complete; ++m) {
        const int w = std::max(1, width / 2), h = std::max(1, height / 2);
        OIIO::ImageSpec next;
        more = m + 1 < texture.mipmapLevelCount && input->seek_subimage(0, level + int(m) + 1);
        if (more) {
            next = input->spec();
            more = next.width == w && next.height == h;
        }
        if (endChannel > spec.nchannels) return nil;
        const int n = moments ? channels : spec.nchannels;
        const int last = moments ? endChannel : n;
        const int tile = std::max(1, spec.tile_height);
        const int step = tile * std::max(2, (64 + tile - 1) / tile / 2 * 2);
        for (int y = 0; y < height && complete; y += step) {
            const int rows = std::min(step, height - y);
            const size_t count = size_t(width) * rows;
            row.resize(count * n);
            const int top = spec.y + y;
            complete = spec.tile_width
                ? input->read_tiles(0, level + int(m), spec.x, spec.x + width, top, top + rows, spec.z, spec.z + 1,
                                    image.mFirstChannel, last, OIIO::TypeDesc::FLOAT, row.data())
                : input->read_scanlines(0, level + int(m), top, top + rows, spec.z, image.mFirstChannel, last,
                                        OIIO::TypeDesc::FLOAT, row.data());
            if (!complete) break;
            strip.assign(count * 4, 0.f);
            for (size_t i = 0; i < count; ++i) {
                float* p = &strip[4 * i];
                for (int c = 0; c < channels; ++c) p[c] = row[i * n + c];
                if (gamma) {
                    for (int c = 0; c < 3; ++c) p[c] = p[c] > 0.f ? powf(p[c], 2.2f) : 0.f;
                }
            }
            if (processor) {
                OCIO::PackedImageDesc view(strip.data(), width, rows, 4);
                processor->apply(view);
            }
            upload(strip.data(), m, width, y, rows);
            if (!more && m + 1 < texture.mipmapLevelCount) shrink(strip.data(), width, height, y, rows, pixels);
        }
        width = w;
        height = h;
        if (more) spec = next;
    }
    // The file has no smaller versions from here on
    for (; m < texture.mipmapLevelCount && complete; ++m) {
        upload(pixels.data(), m, width, 0, height);
        if (m + 1 < texture.mipmapLevelCount) shrink(pixels.data(), width, height, 0, height, smaller);
        pixels.swap(smaller);
        width = std::max(1, width / 2);
        height = std::max(1, height / 2);
    }
    if (!complete) {
        [texture release];
        return nil;
    }
    return texture;
}

bool
NativeRenderer::Impl::loadTextures(const std::function<bool()>& cancelled)
{
    for (auto& tile : mTiles) tile.second.mUsed = false;

    struct Wanted { size_t texture; int cell; std::string file; };
    std::vector<Wanted> wanted;
    uint64_t texels = 0;
    for (size_t i = 0; i < mScene.mImages.size(); ++i) {
        const NativeImage& image = mScene.mImages[i];
        if (image.mChannelCount != 0 && !mDevice.supports32BitFloatFiltering) {
            return stop("normal variance textures require 32-bit float filtering");
        }
        const size_t mark = image.mFile.find("<UDIM>");
        if (mark == std::string::npos) {
            wanted.push_back({i, -1, image.mFile});
            continue;
        }
        for (int cell = 0; cell < 100; ++cell) {
            std::string file = image.mFile;
            file.replace(mark, 6, std::to_string(1001 + cell));
            if (modified(file)) wanted.push_back({i, cell, file});
        }
    }
    for (const auto& w : wanted) {
        if (auto input = OIIO::ImageInput::open(w.file)) {
            const auto& spec = input->spec();
            const bool moments = mScene.mImages[w.texture].mChannelCount != 0;
            const int bytesPerTexel = moments ? 16 :
                (spec.format == OIIO::TypeDesc::UINT8 ? 1 : 2) * (spec.nchannels == 1 ? 1 : 4);
            texels += uint64_t(spec.width) * spec.height * bytesPerTexel;
        } else {
            return stop("an image that is missing: " + w.file);
        }
    }
    // Images may take a quarter of what the GPU can hold at once
    uint32_t largest = 16384;
    for (uint64_t bytes = texels * 4 / 3; bytes > mDevice.recommendedMaxWorkingSetSize / 4 && largest > 512; bytes /= 4) {
        largest /= 2;
    }
    if (largest < 16384) Logger::warn("Native Metal: images are limited to ", largest, " pixels to fit in memory");

    const auto keyOf = [&](const Wanted& w) {
        const NativeImage& image = mScene.mImages[w.texture];
        return w.file + '\n' + image.mColorSpace + '\n' + std::to_string(image.mGammaMode) + (image.mRaw ? "r" : "") +
            (image.mPostFilterGamma ? "p" : "") +
            '\n' + std::to_string(image.mFirstChannel) + ':' + std::to_string(image.mChannelCount) +
            '\n' + std::to_string(largest);
    };
    std::map<std::string, size_t> missing;
    for (size_t i = 0; i < wanted.size(); ++i) {
        const auto known = mTiles.find(keyOf(wanted[i]));
        if (known != mTiles.end() && known->second.mModified == modified(wanted[i].file)) known->second.mUsed = true;
        else missing[keyOf(wanted[i])] = i;
    }
    for (auto tile = mTiles.begin(); tile != mTiles.end();) {
        tile = tile->second.mUsed ? std::next(tile) : mTiles.erase(tile);
    }
    std::vector<std::pair<std::string, size_t>> list(missing.begin(), missing.end());
    std::vector<id<MTLTexture>> loaded(list.size(), nil);
    std::vector<uint8_t> postFilter(list.size(), 0);
    tbb::parallel_for(size_t(0), list.size(), [&](size_t i) {
        @autoreleasepool {
            const Wanted& w = wanted[list[i].second];
            bool gamma = false;
            if (!cancelled()) loaded[i] = loadTile(mScene.mImages[w.texture], w.file, largest, gamma);
            postFilter[i] = gamma;
        }
    });
    bool complete = true;
    for (size_t i = 0; i < list.size(); ++i) {
        complete = complete && loaded[i];
        LoadedTile& tile = mTiles[list[i].first];
        tile.mTexture = Held<id<MTLTexture>>(loaded[i]);
        tile.mModified = loaded[i] ? modified(wanted[list[i].second].file) : 0;
        tile.mUsed = true;
        tile.mPostFilterGamma = postFilter[i];
    }
    if (cancelled()) return stop("cancelled");
    if (!complete) return stop("an image that cannot be read");

    // The table has 100 places for a <UDIM> set
    mTileOrder.clear();
    size_t next = 0;
    for (size_t i = 0; i < mScene.mTextures.size(); ++i) {
        native::Texture& texture = mScene.mTextures[i];
        texture.firstTile = int(mTileOrder.size());
        const bool set = mScene.mImages[i].mFile.find("<UDIM>") != std::string::npos;
        texture.tileCount = set ? 100 : 0;
        mTileOrder.resize(mTileOrder.size() + (set ? 100 : 1), nil);
        for (; next < wanted.size() && wanted[next].texture == i; ++next) {
            const auto& cached = mTiles[keyOf(wanted[next])];
            if (cached.mPostFilterGamma) texture.flags |= native::TEXTURE_POST_FILTER_GAMMA;
            id<MTLTexture> tile = cached.mTexture;
            mTileOrder[texture.firstTile + std::max(0, wanted[next].cell)] = tile;
            texture.width = std::max(texture.width, float(tile.width));
            texture.height = std::max(texture.height, float(tile.height));
        }
        if (texture.width == 0.f) return stop("an image that is missing: " + mScene.mImages[i].mFile);
    }
    return true;
}

void
NativeRenderer::Impl::loadLightImages()
{
    mLightTextures.clear();
    std::vector<float> table;
    for (size_t i = 0; i < mScene.mLights.size(); ++i) {
        const pbr::ImageDistribution* image = mScene.mLightImages[i];
        if (!image) continue;
        native::Light& light = mScene.mLights[i];
        const int w = std::min(image->getWidth(), 2048), h = std::min(image->getHeight(), 1024);
        const bool dome = light.type == native::LIGHT_ENV;
        std::vector<float> pixels(size_t(w) * h * 4, 1.f);
        light.imageWidth = w;
        light.imageHeight = h;
        light.image = int(mTileOrder.size());
        light.distribution = int(table.size());
        table.resize(table.size() + h + 1 + size_t(h) * (w + 1));
        float* rows = &table[light.distribution];
        std::vector<double> weights(h);
        // The picture is averaged down when it is larger than the table
        const int sx = std::max(1, image->getWidth() / w), sy = std::max(1, image->getHeight() / h);
        tbb::parallel_for(0, h, [&](int y) {
            float* line = rows + h + 1 + size_t(y) * (w + 1);
            const float sine = dome ? sinf(float(M_PI) * (y + .5f) / h) : 1.f;
            const bool lit = !(light.flags & native::LIGHT_HEMISPHERE) || y >= h / 2;
            double sum = 0;
            line[0] = 0.f;
            for (int x = 0; x < w; ++x) {
                scene_rdl2::math::Color color(0.f);
                for (int j = 0; j < sy && lit; ++j) {
                    for (int k = 0; k < sx; ++k) {
                        color += image->eval((x + (k + .5f) / sx) / w, (y + (j + .5f) / sy) / h, 0.f,
                                             pbr::TEXTURE_FILTER_NEAREST);
                    }
                }
                color *= 1.f / (sx * sy);
                float* p = &pixels[4 * (size_t(y) * w + x)];
                p[0] = color.r; p[1] = color.g; p[2] = color.b;
                sum += std::max(0.f, scene_rdl2::math::luminance(color));
                line[x + 1] = float(sum);
            }
            for (int x = 1; x <= w; ++x) line[x] = sum > 0 ? float(line[x] / sum) : float(x) / w;
            weights[y] = sum * sine;
        });
        double total = 0;
        for (double weight : weights) total += weight;
        double sum = 0;
        rows[0] = 0.f;
        for (int y = 0; y < h; ++y) {
            sum += weights[y];
            rows[y + 1] = total > 0 ? float(sum / total) : float(y + 1) / h;
        }
        MTLTextureDescriptor* descriptor =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                               width:w height:h mipmapped:NO];
        descriptor.storageMode = MTLStorageModeShared;
        mLightTextures.emplace_back([mDevice newTextureWithDescriptor:descriptor]);
        [mLightTextures.back().get() replaceRegion:MTLRegionMake2D(0, 0, w, h)
                                       mipmapLevel:0
                                         withBytes:pixels.data()
                                       bytesPerRow:size_t(w) * 16];
        mTileOrder.push_back(mLightTextures.back());
    }
    upload(mDistributions, table);
}

bool
NativeRenderer::Impl::prepareGeometry(const FrameState& fs, const rt::MetalGPUAccelerator& accelerator,
                                      const std::function<bool()>& cancelled)
{
    const auto& instanceKeys = mScene.instanceAttributeKeys();
    // Moving things and materials leaves the meshes alone
    if (mGeneration && mGeneration == accelerator.getGeneration() && mBakedAttributes == instanceKeys &&
        mBakedMissing == mScene.mAttributeMissing && mScene.mGlitterData.empty()) {
        return true;
    }
    mGeneration = 0;
    std::vector<NativeMeshInput> inputs;
    std::vector<BakedMesh> baked;
    std::vector<uint32_t> records;
    const bool sameAttributes = mBakedAttributes == instanceKeys && mBakedMissing == mScene.mAttributeMissing;
    for (const auto& mesh : accelerator.getNativeMeshes()) {
        NativeMeshInput input;
        input.mRecord = mesh.record;
        input.mTriangles = mesh.triangles;
        input.mUserData = reinterpret_cast<void*>(mesh.data->mUserData);
        input.mGeomID = mesh.data->mGeomID;
        input.mQuad = mesh.data->mQuad;
        input.mAssignments = mesh.assignments;
        input.mIndices = mesh.indices;
        input.mVertices = mesh.vertices;
        input.mKeyStride = mesh.data->mMeshVertexKeyStride;
        const auto* user = static_cast<const geom::internal::BVHUserData*>(input.mUserData);
        const uint64_t serial = user && mesh.structure && !input.mKeyStride ? rt::getTessellationSerial(user->mPrimitive) : 0;
        if (serial) {
            const size_t assignments = std::hash<std::string_view>()(
                { reinterpret_cast<const char*>(mesh.assignments), mesh.triangles * sizeof(int) });
            baked.push_back({serial, mesh.structure, assignments, mesh.triangles, input.mQuad, {}});
            records.push_back(mesh.record);
            for (const BakedMesh& old : mBakedMeshes) {
                if (old.mesh.attributeStep || !sameAttributes || old.serial != serial || old.structure != mesh.structure ||
                    old.assignments != assignments || old.triangles != mesh.triangles || old.quad != input.mQuad) continue;
                input.mOldCorners = static_cast<const native::Corner*>([mCorners.get() contents]) + old.mesh.firstCorner;
                input.mOldAttributes = static_cast<const float*>([mAttributes.get() contents]) + old.mesh.firstAttribute;
                input.mOldStride = old.mesh.attributeStride;
                break;
            }
        }
        inputs.push_back(input);
    }
    if (!mScene.bake(fs, inputs, accelerator.getRecordCount(), cancelled)) {
        return stop(mScene.mObstacles.empty() ? "cancelled" : *mScene.mObstacles.begin());
    }
    if (const char* problem = packNativeAnalyticPrimvars(mScene, accelerator)) return stop(problem);
    bool animatedPointCoordinates = false;
    if (const char* problem = packNativePointCoordinates(mScene, accelerator, animatedPointCoordinates)) return stop(problem);
    std::vector<native::InstanceTransform> instances(accelerator.getRecordCount());
    for (uint32_t i = 0; i < instances.size(); ++i) {
        auto& instance = instances[i];
        accelerator.getInstanceRows(i, instance.rows, instance.shadowEpsilon, instanceKeys,
                                    mScene.mAttributes, instance.firstOverride, instance.motion, instance.keyCount);
        if (mScene.mAttributes.size() >= ~0u) return stop("too many instance attributes");
    }
    if (!upload(mMeshes, mScene.mMeshes) || !upload(mCorners, mScene.mCorners) ||
        !upload(mAttributes, mScene.mAttributes) || !upload(mInstances, instances)) return false;
    for (size_t i = 0; i < baked.size(); ++i) baked[i].mesh = mScene.mMeshes[records[i]];
    mAttributeMotion = animatedPointCoordinates || std::any_of(mScene.mMeshes.begin(), mScene.mMeshes.end(),
                                  [](const native::Mesh& mesh) { return mesh.attributeStep != 0; });
    mBakedMeshes.swap(baked);
    // Shared memory: the GPU has its copy
    std::vector<native::Corner>().swap(mScene.mCorners);
    std::vector<float>().swap(mScene.mAttributes);
    mBakedAttributes = instanceKeys;
    mBakedMissing = mScene.mAttributeMissing;
    mGeneration = accelerator.getGeneration();
    return true;
}

void
NativeRenderer::Impl::bindScene(id<MTLComputeCommandEncoder> encoder) const
{
    [encoder setBuffer:mFrame offset:0 atIndex:0];
    mAccelerator->bindNative(encoder, mTable);
    [encoder setBuffer:mTileTable offset:0 atIndex:4];
    const id<MTLResource> resources[] = {
        mMeshes, mCorners, mAttributes, mAssignments, mMaterials, mTextures, mMapInstructions, mLights, mLightLists,
        mDistributions, mInstances, mLayers, mTables, mFilters, mCurves, mPhysicalLayers, mCorrections, mAdjustments, mMedia, mVolumeGrids, mToonData, mGlitterData
    };
    [encoder useResources:resources count:std::size(resources) usage:MTLResourceUsageRead];
    std::vector<id<MTLResource>> tiles;
    for (id<MTLTexture> tile : mTileOrder) {
        if (tile) tiles.push_back(tile);
    }
    if (!tiles.empty()) [encoder useResources:tiles.data() count:tiles.size() usage:MTLResourceUsageRead];
}

NativeRenderer::NativeRenderer() : mImpl(new Impl) {}
NativeRenderer::~NativeRenderer() = default;

const std::string& NativeRenderer::getObstacle() const { return mImpl->mObstacle; }
bool NativeRenderer::hasFailed() const { return mImpl->mFailed; }
bool NativeRenderer::isPreparing() const { return mImpl->mPreparing; }

std::string
NativeRenderer::getSummary() const
{
    size_t bytes = 0;
    for (const Buffer* b : { &mImpl->mCorners, &mImpl->mAttributes, &mImpl->mPaths, &mImpl->mPixels,
                             &mImpl->mLayerValues, &mImpl->mDistributions }) bytes += [b->get() length];
    size_t images = 0;
    for (const auto& tile : mImpl->mTiles) images += tile.second.mTexture.get().allocatedSize;
    return logging_util::buildString("prepared in ", int(mImpl->mPrepSeconds * 1000), " ms", mImpl->mSteps, ", ",
                                         bytes >> 20, " MB for the scene and paths, ", images >> 20, " MB of images");
}

bool
NativeRenderer::begin(const FrameState& fs, const std::function<bool()>& cancelled)
{
    Impl& m = *mImpl;
    m.mObstacle.clear();
    m.mPreparing = false;
    if (m.mFailed) return m.stop("an earlier GPU error");
    const double start = scene_rdl2::util::getSeconds();
    double last = start;
    m.mSteps.clear();
    const auto step = [&](const char* name) {
        const double now = scene_rdl2::util::getSeconds();
        const int ms = int((now - last) * 1000);
        if (ms) m.mSteps += logging_util::buildString(m.mSteps.empty() ? " (" : ", ", name, " ", ms);
        last = now;
    };
    @autoreleasepool {
        const rt::MetalGPUAccelerator& accelerator = *fs.mGPUAccel->metal();
        if (!m.mScene.update(fs)) {
            std::string all;
            for (const auto& what : m.mScene.mObstacles) all += (all.empty() ? "" : ", ") + what;
            return m.stop(all);
        }
        step("reading the scene");
        if (!accelerator.waitUntilReady()) return m.stop("the scene is not on the GPU");
        step("ray structure");
        bool analytic = false, customMotion = false;
        std::vector<rt::NativeVolumeBox> boxes;
        uint32_t curveCount = 0;
        const std::string obstacle = accelerator.findNativeObstacle(m.mScene.instanceAttributeKeys(),
            customMotion, analytic, curveCount, boxes);
        m.mScene.mFrame.curveCount = curveCount;
        m.mScene.mFrame.analytic = analytic;
        if (!obstacle.empty()) return m.stop(obstacle);
        if (!m.mScene.addMedia(fs, boxes)) return m.stop(*m.mScene.mObstacles.begin());
        if (curveCount && m.mScene.mFrame.wire) return m.stop("wire output on curves");
        m.mScene.mFrame.geometryMotion = accelerator.nativeMotion() || customMotion;
        if (!m.preparePipelines(accelerator, fs.mRenderMode != RenderMode::BATCH)) return false;
        step("programs");
        if (!m.loadTextures(cancelled)) return false;
        step("images");
        if (!m.prepareGeometry(fs, accelerator, cancelled)) return false;
        if (m.mAttributeMotion && fs.mScene->getCamera()->getMotionBlur()) m.mScene.mFrame.geometryMotion = 1;
        step("meshes");
        m.loadLightImages();
        step("light images");

        m.mTileTable = Buffer([m.mDevice newBufferWithLength:std::max<size_t>(m.mTileOrder.size(), 2) * 8
                                                     options:MTLResourceStorageModeShared]);
        auto* handles = static_cast<MTLResourceID*>([m.mTileTable.get() contents]);
        for (size_t i = 0; i < m.mTileOrder.size(); ++i) {
            handles[i] = m.mTileOrder[i] ? m.mTileOrder[i].gpuResourceID : MTLResourceID{0};
        }
        if (!m.mTables) {
            std::vector<float> table(native::TABLE_END);
            shading::ReflectionAlbedo::copyTo(table.data() + native::TABLE_GGX);
            shading::TransmissionAlbedo::copyTo(table.data() + native::TABLE_GLASS_ENTER);
            shading::VelvetAlbedo::copyTo(table.data() + native::TABLE_VELVET);
            std::copy_n(&pbr::walkRoot[0][0], 14 * 33, table.data() + native::TABLE_WALK);
            m.upload(m.mTables, table);
        }
        if (!m.upload(m.mAssignments, m.mScene.mAssignments) || !m.upload(m.mMaterials, m.mScene.mMaterials) ||
            !m.upload(m.mTextures, m.mScene.mTextures) || !m.upload(m.mMapInstructions, m.mScene.mMapInstructions) ||
            !m.upload(m.mLights, m.mScene.mLights) || !m.upload(m.mMedia, m.mScene.mMedia) ||
            !m.upload(m.mVolumeGrids, m.mScene.mVolumeGrids) ||
            !m.upload(m.mLightLists, m.mScene.mLightLists) || !m.upload(m.mLayers, m.mScene.mLayers) ||
            !m.upload(m.mFilters, m.mScene.mFilters) || !m.upload(m.mCurves, m.mScene.mCurves) ||
            !m.upload(m.mAdjustments, m.mScene.mAdjustments) ||
            !m.upload(m.mToonData, m.mScene.mToonData) ||
            !m.upload(m.mGlitterData, m.mScene.mGlitterData) ||
            !m.upload(m.mCorrections, m.mScene.mCorrections) ||
            !m.upload(m.mPhysicalLayers, m.mScene.mPhysicalLayers)) return false;

        native::Frame& frame = m.mScene.mFrame;
        frame.hitGroupCount = accelerator.getRecordCount();
        frame.meshes = [m.mMeshes.get() gpuAddress];
        frame.corners = [m.mCorners.get() gpuAddress];
        frame.attributes = [m.mAttributes.get() gpuAddress];
        frame.assignments = [m.mAssignments.get() gpuAddress];
        frame.materials = [m.mMaterials.get() gpuAddress];
        frame.toonData = [m.mToonData.get() gpuAddress];
        frame.glitterData = [m.mGlitterData.get() gpuAddress];
        frame.toonCount = m.mScene.mToonData.size();
        frame.textures = [m.mTextures.get() gpuAddress];
        frame.mapInstructions = [m.mMapInstructions.get() gpuAddress];
        frame.lights = [m.mLights.get() gpuAddress];
        frame.lightLists = [m.mLightLists.get() gpuAddress];
        frame.media = [m.mMedia.get() gpuAddress];
        frame.volumeGrids = [m.mVolumeGrids.get() gpuAddress];
        frame.distributions = [m.mDistributions.get() gpuAddress];
        frame.instances = [m.mInstances.get() gpuAddress];
        frame.layers = [m.mLayers.get() gpuAddress];
        frame.tables = [m.mTables.get() gpuAddress];
        frame.filters = [m.mFilters.get() gpuAddress];
        frame.curves = [m.mCurves.get() gpuAddress];
        frame.adjustments = [m.mAdjustments.get() gpuAddress];
        frame.corrections = [m.mCorrections.get() gpuAddress];
        frame.physicalLayers = [m.mPhysicalLayers.get() gpuAddress];
        if (!m.upload(m.mFrame, std::vector<native::Frame>{frame})) return false;

        // Room for every pixel, and for as many paths as run at once
        const uint32_t pixels = fs.mWidth * fs.mHeight, paths = std::min(pixels, sMaxPaths);
        const auto allocate = [&](Buffer& buffer, size_t bytes) {
            if ([buffer.get() length] == bytes) return;
            buffer = Buffer([m.mDevice newBufferWithLength:bytes options:MTLResourceStorageModeShared]);
        };
        allocate(m.mPaths, paths * sizeof(native::Path));
        const size_t walkBytes = sizeof(native::Walk) + (frame.walkEntry ? sizeof(native::WalkEntry) : 0);
        allocate(m.mWalks, m.mScene.mWalkWaves ? paths * walkBytes : sizeof(native::Walk));
        const bool signedRays = m.mScene.extraFeatures() & native::EXTRA_GLITTER;
        allocate(m.mSignedRays, (signedRays ? paths : 1) * sizeof(native::SignedRayDifferentials));
        allocate(m.mLive[0], paths * sizeof(uint32_t));
        allocate(m.mLive[1], paths * sizeof(uint32_t));
        allocate(m.mCounts, 4 * sizeof(uint32_t));
        allocate(m.mArguments, 4 * sizeof(uint32_t));
        allocate(m.mPixels, pixels * sizeof(native::Pixel));
        allocate(m.mPixelList, pixels * 2 * sizeof(uint32_t));
        allocate(m.mLayerValues, std::max<size_t>(pixels * frame.layerFloats, 4) * sizeof(float));
        if (frame.deepVolumeEnabled) {
            allocate(m.mDeepVolumeRays, kDeepVolumeBatchPixels * sizeof(native::DeepVolumeRay));
            if (!m.mDeepVolumeRays) return m.fail("not enough GPU memory for deep volume events");
        }
        for (const Buffer* b : { &m.mPaths, &m.mWalks, &m.mSignedRays, &m.mLive[0], &m.mLive[1], &m.mCounts, &m.mArguments, &m.mPixels,
                                 &m.mPixelList, &m.mLayerValues }) {
            if (!b->get()) return m.fail("not enough GPU memory");
        }
    }
    step("buffers");
    if (!m.mSteps.empty()) m.mSteps += ")";
    m.mPrepSeconds = scene_rdl2::util::getSeconds() - start;
    return true;
}

struct NativeRenderer::DeepVolumePass
{
    NativeDeepVolumeSample* output;
    unsigned stride;
    bool replay;
};

bool
NativeRenderer::hasDeepVolume() const
{
    return mImpl->mScene.mFrame.deepVolumeEnabled != 0;
}

bool
NativeRenderer::renderDeepVolume(const FrameState& fs, Film& film, const std::vector<Pixel>& pixels, unsigned samples,
                                 pbr::TLState* tls, const std::function<bool()>& cancelled)
{
    auto* deep = film.getDeepBuffer();
    if (!deep || samples == 0 || samples > kDeepVolumeBatchBytes / sizeof(NativeDeepVolumeSample)) {
        return mImpl->fail("deep volume sample storage exceeds its frame budget");
    }
    const size_t batchSize = std::min<size_t>(kDeepVolumeBatchPixels,
        kDeepVolumeBatchBytes / sizeof(NativeDeepVolumeSample) / samples);
    std::vector<Pixel> batch, replay;
    std::vector<NativeDeepVolumeSample> records(batchSize * samples);
    const DeepVolumePass hardSurfaces{nullptr, 0, true};
    for (size_t first = 0; first < pixels.size(); first += batchSize) {
        const size_t end = std::min(first + batchSize, pixels.size());
        batch.assign(pixels.begin() + first, pixels.begin() + end);
        for (unsigned sample = 0; sample < samples; ++sample) {
            const DeepVolumePass camera{records.data() + sample, samples, false};
            if (!renderPassImpl(fs, film, batch, 1, cancelled, 0, &camera)) return false;
            replay.clear();
            for (size_t i = 0; i < batch.size(); ++i) {
                if (nativeDeepVolumeHit(camera.output[i * camera.stride].ray)) replay.push_back(batch[i]);
                ++batch[i].samples;
            }
            if (!replay.empty() && !renderPassImpl(fs, film, replay, 1, cancelled, 0, &hardSurfaces)) return false;
        }
        for (size_t i = 0; i < batch.size(); ++i) {
            if (!nativeDeepVolumeCompressionFits(records.data() + i * samples, samples)) {
                return mImpl->fail("deep volume compression exceeds its pixel budget");
            }
        }
        for (size_t i = 0; i < batch.size(); ++i) {
            mergeNativeDeepVolume(*deep, tls, batch[i].x, batch[i].y, records.data() + i * samples, samples);
        }
    }
    return true;
}

bool
NativeRenderer::renderPass(const FrameState& fs, Film& film, const std::vector<Pixel>& pixels, unsigned samples,
                           const std::function<bool()>& cancelled, unsigned differentialSamples)
{
    return renderPassImpl(fs, film, pixels, samples, cancelled, differentialSamples, nullptr);
}

bool
NativeRenderer::renderPassImpl(const FrameState& fs, Film& film, const std::vector<Pixel>& pixels, unsigned samples,
                               const std::function<bool()>& cancelled, unsigned differentialSamples,
                               const DeepVolumePass* volumePass)
{
    if (pixels.empty()) return true;
    Impl& m = *mImpl;
    m.takeMade();
    const bool profile = std::getenv("MOONRAY_NATIVE_PROFILE") != nullptr;
    double gpuSeconds = 0.;
    unsigned buffers = 0;
    const native::Frame& frame = m.mScene.mFrame;
    const bool fastPreview = m.mScene.mFastPreview;
    const uint32_t stepCount = fastPreview ? 1u : frame.maxDepthOrPreviewMode + 2 + m.mScene.mWalkWaves;
    if (differentialSamples) {
        native::Frame sampledFrame = frame;
        const auto& variables = fs.mScene->getRdlSceneContext()->getSceneVariables();
        const float resolution = variables.get(scene_rdl2::rdl2::SceneVariables::sResKey);
        setNativeSampleDifferentials(sampledFrame, differentialSamples, fs.mTextureBlur, resolution);
        // Every previous pass has finished before the shared frame is updated.
        std::memcpy([m.mFrame.get() contents], &sampledFrame, sizeof(sampledFrame));
    }
    auto* list = static_cast<uint32_t*>([m.mPixelList.get() contents]);
    pbr::DeepBuffer* deep = frame.deepOffset ? film.getDeepBuffer() : nullptr;
    if (deep && samples != 1) return m.fail("one camera sample per deep record is required");
    if (frame.deepVolumeEnabled && (!volumePass || pixels.size() > kDeepVolumeBatchPixels)) {
        return m.fail("invalid deep volume render batch");
    }
    if (deep && (volumePass || deep->getFormat() == pbr::DeepFormat::OpenDCX2_0)) {
        const auto stereo = fs.mScene->getCamera()->getStereoView();
        const unsigned target = differentialSamples ? differentialSamples : fs.mMaxSamplesPerPixel;
        auto* values = static_cast<float*>([m.mLayerValues.get() contents]);
        tbb::parallel_for(tbb::blocked_range<size_t>(0, pixels.size(), 1024), [&](const auto& range) {
            for (size_t i = range.begin(); i < range.end(); ++i) {
                setNativeDeepRaster(fs, frame, values, i, pixels[i].x, pixels[i].y, pixels[i].samples, target, stereo);
            }
        });
    }
    for (size_t i = 0; i < pixels.size(); ++i) {
        list[2 * i] = pixels[i].x | pixels[i].y << 16;
        list[2 * i + 1] = pixels[i].samples;
    }

    if (frame.heatMapOffset && !film.getHeatMapBuffer()) return m.fail("the Film has no heat map buffer");
    const auto* layerValues = static_cast<const float*>([m.mLayerValues.get() contents]);
    NativeHeatMapTiming heatMap(frame, layerValues, pixels.size());
    @autoreleasepool {
        id<MTLCommandBuffer> waiting = nil;
        auto* drop = static_cast<volatile uint32_t*>([m.mArguments.get() contents]) + 3;
        *drop = 0;
        const auto finish = [&](id<MTLCommandBuffer> commands, double* elapsed = nullptr) {
            if (!commands) return true;
            while (commands.status < MTLCommandBufferStatusCompleted && !*drop) {
                if (cancelled()) *drop = 1;
                else std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
            [commands waitUntilCompleted];
            const bool good = commands.status == MTLCommandBufferStatusCompleted;
            if (good && (profile || elapsed)) {
                const double start = commands.GPUStartTime, end = commands.GPUEndTime;
                if (elapsed) *elapsed = start > 0. ? end - start : 0.;
                if (profile) {
                    gpuSeconds += end - start;
                    ++buffers;
                }
            }
            if (!good) {
                m.fail(commands.error ? [[commands.error localizedDescription] UTF8String] : "the GPU stopped");
            }
            [commands release];
            return good;
        };
        const auto compute = [](id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline, size_t count) {
            [encoder setComputePipelineState:pipeline];
            [encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        };

        const uint32_t batch = uint32_t([m.mLive[0].get() length] / sizeof(uint32_t));
        bool first = true;
        for (uint32_t begin = 0; begin < pixels.size(); begin += batch) {
            const uint32_t count = std::min<uint32_t>(batch, pixels.size() - begin);
            for (uint32_t sample = 0; sample < samples; ++sample) {
                for (uint32_t split = 0; split < frame.splits; ++split) {
                    if (*drop || cancelled()) {
                        *drop = 1;
                        finish(waiting);
                        return false;
                    }
                    id<MTLCommandBuffer> commands = [[m.mQueue.get() commandBuffer] retain];
                    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
                    if (first) {
                        [encoder setBuffer:m.mFrame offset:0 atIndex:0];
                        [encoder setBuffer:m.mPixels offset:0 atIndex:1];
                        [encoder setBuffer:m.mLayerValues offset:0 atIndex:2];
                        [encoder useResource:m.mLayers usage:MTLResourceUsageRead];
                        compute(encoder, m.mClear, pixels.size());
                        first = false;
                    }
                    const native::Wave wave = {begin, count, sample,
                        split | (volumePass && volumePass->replay ? native::kDeepVolumeReplay : 0u)};
                    [encoder setBuffer:m.mFrame offset:0 atIndex:0];
                    [encoder setBytes:&wave length:sizeof(wave) atIndex:1];
                    [encoder setBuffer:m.mPixelList offset:0 atIndex:2];
                    [encoder setBuffer:m.mPaths offset:0 atIndex:3];
                    [encoder setBuffer:m.mLive[0] offset:0 atIndex:4];
                    [encoder setBuffer:m.mCounts offset:0 atIndex:5];
                    [encoder setBuffer:m.mLayerValues offset:0 atIndex:6];
                    if (frame.deepOffset) [encoder useResource:m.mLayers usage:MTLResourceUsageRead];
                    [encoder useResource:m.mCurves usage:MTLResourceUsageRead];
                    compute(encoder, m.mBegin, count);

                    // One surface at a time. The last one only looks for lights.
                    for (uint32_t depth = 0; depth < stepCount; ++depth) {
                        const uint32_t reading = depth & 1, filling = 1 - reading;
                        [encoder setBuffer:m.mCounts offset:0 atIndex:0];
                        [encoder setBuffer:m.mArguments offset:0 atIndex:1];
                        [encoder setBytes:&reading length:sizeof(reading) atIndex:2];
                        compute(encoder, m.mPrepare, 1);

                        [encoder setComputePipelineState:m.mStep];
                        m.bindScene(encoder);
                        [encoder setBuffer:m.mPaths offset:0 atIndex:5];
                        [encoder setBuffer:m.mLive[reading] offset:0 atIndex:6];
                        [encoder setBuffer:m.mLive[filling] offset:0 atIndex:7];
                        [encoder setBuffer:m.mCounts offset:0 atIndex:8];
                        [encoder setBytes:&filling length:sizeof(filling) atIndex:9];
                        [encoder setBuffer:m.mPixels offset:0 atIndex:10];
                        [encoder setBuffer:m.mLayerValues offset:0 atIndex:11];
                        [encoder setBuffer:m.mPixelList offset:0 atIndex:12];
                        [encoder setBuffer:m.mWalks offset:0 atIndex:13];
                        [encoder setBuffer:m.mSignedRays offset:0 atIndex:14];
                        if (frame.mediumCount && (frame.deepOffset || frame.cryptomatteSettings)) {
                            [encoder setBuffer:frame.deepVolumeEnabled ? m.mDeepVolumeRays.get() : m.mLayerValues.get()
                                         offset:0 atIndex:15];
                        }
                        [encoder dispatchThreadgroupsWithIndirectBuffer:m.mArguments
                                                   indirectBufferOffset:0
                                                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                    [encoder endEncoding];
                    [commands commit];
                    if (frame.heatMapOffset) {
                        // This command owns the counters until its timing has been read.
                        double elapsed = 0.;
                        if (!finish(commands, &elapsed) || *drop) return false;
                        if (!heatMap.charge(begin, count, elapsed))
                            return m.fail("GPU timestamps or ray counts are unavailable for the heat map");
                        continue;
                    }
                    // Two at a time keep the GPU busy and a cancel quick
                    if (!finish(waiting)) {
                        finish(commands);
                        return false;
                    }
                    waiting = commands;
                }
            }
        }
        if (!finish(waiting) || *drop) return false;
        if (profile) {
            // The host can suppress info logs even when profiling was explicitly requested.
            std::fprintf(stderr, "Native Metal pass complete: pixels=%zu samples=%u buffers=%u "
                         "GPU seconds=%.6f features=%llu SIMD width=%zu threadgroup limit=%zu\n",
                         pixels.size(), samples, buffers, gpuSeconds, static_cast<unsigned long long>(m.mFeatures),
                         size_t([m.mStep.get() threadExecutionWidth]),
                         size_t([m.mStep.get() maxTotalThreadsPerThreadgroup]));
        }
    }

    const auto* results = static_cast<const native::Pixel*>([m.mPixels.get() contents]);
    const auto* values = static_cast<const float*>([m.mLayerValues.get() contents]);
    if (frame.cryptomatteSettings) {
        if (const char* reason = nativeCryptomatteFailure(frame, values, pixels.size())) return m.fail(reason);
    }
    const auto* volumeRays = static_cast<const native::DeepVolumeRay*>([m.mDeepVolumeRays.get() contents]);
    if (volumePass && !volumePass->replay) {
        for (size_t i = 0; i < pixels.size(); ++i) {
            const auto& ray = volumeRays[i];
            if (ray.overflow) return m.fail("a ray exceeds the deep volume event bound");
            auto& target = volumePass->output[i * volumePass->stride];
            target.ray.events = ray.events;
            target.ray.rayZ = ray.rayZ;
            std::copy_n(ray.records, ray.events, target.ray.records);
            const float* raster = values + i * frame.layerFloats + frame.deepOffset - 1 + native::kDeepSurfaceRaster;
            target.x = raster[0];
            target.y = raster[1];
        }
    }
    const pbr::AovSchema& schema = *fs.mAovSchema;
    const bool layers = !schema.empty();
    pbr::CryptomatteBuffer* cryptomatte = frame.cryptomatteAttribute >= 0 ? film.getCryptomatteBuffer() : nullptr;
    tbb::parallel_for(tbb::blocked_range<size_t>(0, pixels.size(), 1024), [&](const tbb::blocked_range<size_t>& range) {
        std::vector<float> aovs(schema.numChannels());
        for (size_t i = range.begin(); i < range.end(); ++i) {
            const native::Pixel& p = results[i];
            const float* own = values + i * frame.layerFloats;
            if (volumePass && volumePass->replay) {
                mergeNativeDeep(*deep, frame, p, own, pixels[i].x, pixels[i].y, true);
                continue;
            }
            using scene_rdl2::fb_util::RenderColor;
            const RenderColor sum(p.sum[0], p.sum[1], p.sum[2], p.sum[3]);
            const RenderColor odd = fastPreview ? RenderColor(0.f, 0.f, 0.f, 0.f)
                                               : RenderColor(p.odd[0], p.odd[1], p.odd[2], p.odd[3]);
            film.addSamplesToRenderBuffer(pixels[i].x, pixels[i].y, sum, float(samples), &odd);
            if (cryptomatte && frame.cryptomatteSettings) {
                mergeNativeCryptomatte(*cryptomatte, pixels[i].x, pixels[i].y, own + frame.cryptomatteOffset);
            } else if (cryptomatte) {
                using namespace scene_rdl2::math;
                const float* slot = own + frame.cryptomatteOffset;
                for (int k = 0; k < native::kCryptomatteIds && slot[2 * k + 1] > 0.f; ++k) {
                    cryptomatte->addSampleVector(pixels[i].x, pixels[i].y, slot[2 * k], slot[2 * k + 1], Vec3f(0.f),
                                                 Vec3f(0.f), Color4(0.f), Vec3f(0.f), Vec3f(0.f), Vec3f(0.f),
                                                 Vec2f(0.f), 0, true);
                }
            }
            if (frame.heatMapOffset) heatMap.merge(film, i, pixels[i].x, pixels[i].y);
            if (deep && (!volumePass || !nativeDeepVolumeHit(volumeRays[i]))) {
                mergeNativeDeep(*deep, frame, p, own, pixels[i].x, pixels[i].y);
            }
            if (!layers) continue;
            if (fastPreview) {
                schema.initFloatArray(aovs.data());
                film.addSamplesToAovBuffer(pixels[i].x, pixels[i].y, scene_rdl2::math::pos_inf, aovs.data());
                continue;
            }
            std::copy_n(own, aovs.size(), aovs.begin());
            size_t offset = 0;
            for (const auto& entry : schema) {
                if (entry.type() == pbr::AOV_TYPE_BEAUTY) std::copy_n(p.sum, 3, &aovs[offset]);
                if (entry.type() == pbr::AOV_TYPE_ALPHA) aovs[offset] = p.sum[3];
                offset += entry.numChannels();
            }
            film.addSamplesToAovBuffer(pixels[i].x, pixels[i].y,
                                       p.depth < 1e29f ? p.depth : scene_rdl2::math::pos_inf, aovs.data());
        }
    });
    return true;
}

} // namespace rndr
} // namespace moonray
