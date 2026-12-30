// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

/// @file NativeScene.h
/// Turns MoonRay's scene into the tables of the native Metal renderer. Anything
/// those tables cannot say exactly is named, and the frame runs in XPU mode.

#pragma once

#include <moonray/rendering/pbr/Types.h>
#include <moonray/rendering/rndr/FrameState.h>
#include <moonray/rendering/rt/gpu/metal/native/NativeTypes.h>
#include <moonray/rendering/rt/gpu/metal/NativeVolumeBox.h>

#include <functional>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace moonray {
namespace geom::internal { class Primitive; }
namespace pbr { class Light; class ImageDistribution; }
namespace rndr {

class MaterialReader;

/// An image file, or a <UDIM> set of them.
struct NativeImage
{
    std::string mFile;
    std::string mColorSpace;
    int mGammaMode = 0;
    bool mRaw = false;          // vectors, never converted
    bool mPostFilterGamma = false; // BasicTexture decodes legacy gamma after filtering
    int mFirstChannel = 0;
    int mChannelCount = 0;      // lossless slope moment channels, zero for ordinary images

    bool operator<(const NativeImage& o) const
    {
        return std::tie(mFile, mColorSpace, mGammaMode, mRaw, mPostFilterGamma, mFirstChannel, mChannelCount) <
               std::tie(o.mFile, o.mColorSpace, o.mGammaMode, o.mRaw, o.mPostFilterGamma, o.mFirstChannel, o.mChannelCount);
    }
};

struct NativeMeshInput
{
    uint32_t mRecord = 0;
    uint32_t mTriangles = 0;
    void* mUserData = nullptr;
    unsigned mGeomID = 0;
    bool mQuad = false;
    const int* mAssignments = nullptr;
    const unsigned* mIndices = nullptr;
    uint64_t mKeyStride = 0;             // vertex offset to shutter close
    const float* mVertices = nullptr;       // 4 floats each
    // From the last bake, when nothing about the mesh has changed
    const native::Corner* mOldCorners = nullptr;
    const float* mOldAttributes = nullptr;
    uint32_t mOldStride = 0;
};

class NativeScene
{
public:
    uint32_t extraFeatures() const;
    const std::vector<int>& instanceAttributeKeys() const;
    uint32_t features() const;              // native::Features of all materials
    /// Materials, lights, camera, layers and settings. Quick, done every frame.
    /// False when mObstacles has something in it.
    bool update(const FrameState& fs);
    /// Validate every volume assignment against the accelerator's export before rendering.
    bool addMedia(const FrameState& fs, const std::vector<rt::NativeVolumeBox>& boxes);
    bool addMedium(const FrameState& fs, const rt::NativeVolumeBox& box);

    /// Normals, texture coordinates and the attributes asked for by layers.
    /// False when cancelled or something cannot be drawn.
    bool bake(const FrameState& fs, const std::vector<NativeMeshInput>& meshes, uint32_t recordCount,
              const std::function<bool()>& cancelled);

    std::set<std::string> mObstacles;

    native::Frame mFrame = {};
    bool mFastPreview = false;
    std::vector<native::Material> mMaterials;
    std::vector<native::ToonData> mToonData;
    std::vector<native::GlitterData> mGlitterData;
    uint32_t mWalkWaves = 0;                // more dispatches for random walks. 0 without any
    std::vector<native::Texture> mTextures;
    std::vector<NativeImage> mImages;       // one per texture
    std::vector<native::MapInstruction> mMapInstructions;
    std::vector<native::Assignment> mAssignments;
    std::vector<native::Medium> mMedia;
    std::vector<float> mVolumeGrids;
    std::vector<native::Light> mLights;
    std::vector<const pbr::ImageDistribution*> mLightImages;    // one per light, may be null
    std::vector<uint32_t> mLightLists;
    std::vector<native::LightFilter> mFilters;
    std::vector<float> mCurves;             // of light filters and metals
    std::vector<native::PhysicalLayers> mPhysicalLayers;
    std::vector<native::ColorCorrection> mCorrections;
    std::vector<native::Adjustment> mAdjustments;
    std::vector<native::Layer> mLayers;
    std::vector<int> mAttributeKeys;        // what bake() stores for the layers
    std::vector<float> mAttributeMissing;   // where a mesh has none of it

    std::vector<native::Mesh> mMeshes;
    std::vector<native::Corner> mCorners;
    std::vector<float> mAttributes;

private:
    std::set<int> mVolumeAssignments;

    std::vector<int> mInstanceObjectAttributeKeys;
    int addChannelMap(const scene_rdl2::rdl2::SceneObject* map, native::MapInstruction& op,
                      unsigned depth, std::vector<native::MapInstruction>& program);
    int addInstanceObjectMap(const scene_rdl2::rdl2::SceneObject* map, native::MapInstruction& op,
                             unsigned depth, std::vector<native::MapInstruction>& program);
    void resolveInstanceMapAttributes(uint32_t offset);
    bool validateInstanceMapMesh(const geom::internal::Primitive* primitive);
    int addMetal(const scene_rdl2::rdl2::Material* material);
    int addBlend(const scene_rdl2::rdl2::Material* object, bool layer);
    int addHairWrapper(const scene_rdl2::rdl2::Material* object, bool layer);
    int addMaterial(const scene_rdl2::rdl2::Material* material);
    int addPhysicalLayers(const scene_rdl2::rdl2::Material* material, const native::Material& base);
    int addTriplanarMap(const scene_rdl2::rdl2::SceneObject* map, native::MapInstruction op,
                        unsigned depth, std::vector<native::MapInstruction>& program);
    int addTexture(const scene_rdl2::rdl2::SceneObject* map, bool normal);
    int addNormalVarianceTexture(const scene_rdl2::rdl2::SceneObject* map);
    friend class MaterialReader;
    friend class NativeFilters;
    native::Slot mapSlot(const scene_rdl2::rdl2::SceneObject* map, const scene_rdl2::math::Color& value);
    int addMapInstruction(const scene_rdl2::rdl2::SceneObject* map, const scene_rdl2::math::Color& value,
                          unsigned depth, std::vector<native::MapInstruction>& program);
    int appendMapInstruction(std::vector<native::MapInstruction>& program, native::MapInstruction op);
    int addMapOperand(const MaterialReader& read, const char* name, unsigned depth,
                      std::vector<native::MapInstruction>& program);
    int addMaterialXChannel(const scene_rdl2::rdl2::SceneObject* map, native::MapOperation operation,
                            native::MapInstruction& op, unsigned depth,
                            std::vector<native::MapInstruction>& program);
    int addMapReferencePosition(std::vector<native::MapInstruction>& program,
                                const scene_rdl2::math::Color& missingValue);
    void appendNoiseReferenceFallback(const scene_rdl2::rdl2::SceneObject* map);
    bool addNoiseDomain(const MaterialReader& read, unsigned depth, std::vector<native::MapInstruction>& program,
                        native::MapInstruction& op);
    bool addNoiseTransform(const MaterialReader& read, unsigned depth, std::vector<native::MapInstruction>& program,
                           native::MapInstruction& op, int transformOrder, int rotationOrder);
    bool qualifyNoiseLevelBinding(const MaterialReader& read);
    bool addNoiseFractal(const MaterialReader& read, unsigned depth, std::vector<native::MapInstruction>& program,
                         native::MapInstruction& op);
    bool addNoiseRemap(const MaterialReader& read, unsigned depth, std::vector<native::MapInstruction>& program,
                       native::MapInstruction& op);
    int addSwitchMap(const scene_rdl2::rdl2::SceneObject* map, native::MapInstruction& op,
                     const scene_rdl2::math::Color& value, unsigned depth,
                     std::vector<native::MapInstruction>& program);
    int addColorCorrection(const MaterialReader& read, const std::string& type, const scene_rdl2::math::Color& value,
                           unsigned depth, std::vector<native::MapInstruction>& program);
    int addUsdTexture(const scene_rdl2::rdl2::SceneObject* map);
    void addLights(const FrameState& fs);
    void addLight(const pbr::Light& light, const FrameState& fs);
    void addLayers(const FrameState& fs);
    void addLightPaths(const FrameState& fs, const std::vector<int>& expressions);
    void addCamera(const FrameState& fs);
    void addAssignments(const FrameState& fs);
    void refuse(const std::string& what) { mObstacles.insert(what); }

    std::map<const scene_rdl2::rdl2::SceneObject*, int> mMaterialIndices, mTextureIndices;
    std::map<const scene_rdl2::rdl2::SceneObject*, int> mMapPrograms;
    std::map<const pbr::Light*, uint32_t> mLightIndices;
    std::vector<int> mLightLabels;          // in light path expressions, one per light
};

} // namespace rndr
} // namespace moonray
