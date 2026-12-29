// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

// Scene description of the native Metal renderer. The host writes it once per
// scene edit and the kernels in Native.metal read it. Keep both sides in step.

#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#define NATIVE_PTR(type) const device type*
typedef packed_float3 NativeVec3;
#else
#include <cstdint>
#define NATIVE_PTR(type) uint64_t
struct NativeVec3 { float x = 0.f, y = 0.f, z = 0.f; };
using uint = unsigned int;
#endif

namespace moonray {
namespace native {

// A material setting: a constant, or an image multiplied by the constant.
struct Slot
{
    NativeVec3 value;
    int texture;                // -1 is a constant
};

enum MaterialFlags
{
    MATERIAL_EON            = 1 << 0,
    MATERIAL_NORMAL_MAP     = 1 << 1,
    MATERIAL_THIN           = 1 << 2,
    MATERIAL_NO_CAUSTICS    = 1 << 3,   // no highlights seen from diffuse
    MATERIAL_ADDITIVE_COAT  = 1 << 4
};

struct Material
{
    Slot albedo;
    Slot diffuseRoughness;
    Slot specular;
    Slot roughness;
    Slot secondarySpecular;
    Slot secondaryRoughness;
    Slot metallic;
    Slot metallicColor;
    Slot metallicEdgeColor;
    Slot coat;
    Slot coatRoughness;
    Slot normal;                // value.x is the dial
    Slot emission;
    float ior;
    float coatIor;
    uint flags;
    float normalScale;
};

struct Texture
{
    NativeVec3 gain;
    float rotationSin;
    NativeVec3 offset;
    float rotationCos;
    NativeVec3 exponent;
    float mipBias;
    NativeVec3 fallback;        // a missing UDIM tile
    int firstTile;              // first index in the tile table
    float scaleX, scaleY, offsetX, offsetY;
    float centerX, centerY;
    int tileCount;              // 0 is a plain image
    uint flags;
    float width, height;
    float pad0, pad1;
};

enum TextureFlags
{
    TEXTURE_WRAP        = 1 << 0,
    TEXTURE_COLOR       = 1 << 1,   // gain, offset or gamma
    TEXTURE_ALPHA_ONLY  = 1 << 2
};

enum LightType { LIGHT_RECT, LIGHT_DISK, LIGHT_SPHERE, LIGHT_DISTANT, LIGHT_ENV };

enum LightFlags
{
    LIGHT_IN_CAMERA     = 1 << 0,
    LIGHT_OPAQUE_ALPHA  = 1 << 1,
    LIGHT_REVERSE       = 1 << 2,
    LIGHT_TWO_SIDED     = 1 << 3,
    LIGHT_SHAPED        = 1 << 4,
    LIGHT_SPREAD        = 1 << 5,
    LIGHT_HEMISPHERE    = 1 << 6,
    LIGHT_NO_SHADOW     = 1 << 7,
    LIGHT_SAMPLED_ONLY  = 1 << 8    // its shadows let light through
};

struct Light
{
    NativeVec3 position;  uint type;
    NativeVec3 x;         float halfWidth;      // render space, unit length
    NativeVec3 y;         float halfHeight;     // disk and sphere: radius
    NativeVec3 z;         float area;
    NativeVec3 radiance;  uint flags;
    NativeVec3 focusTint; float focus;
    NativeVec3 shadowColor; float coneAngle;
    float coneSoftness, tanSpread, cosAngle, versine;
    float diffuseScale, specularScale;
    float minShadowDistance, maxShadowDistance;
    uint visibility;            // the ray masks of the lobes it lights
    int image;                  // tile table index of the emission image
    int distribution;           // first entry in the distribution table
    int imageWidth, imageHeight;
    uint pad0;
    uint64_t id;                // names the light in shadow links
};

// One corner of a triangle, in the order of the acceleration structure
struct Corner
{
    uint normal;                // octahedral, 2 x 16 bit
    float s, t;
};

struct Mesh
{
    uint firstCorner;
    uint firstAttribute;
    uint attributeStride;       // floats per corner, 0 when the mesh has one value
    uint flags;
};

// Which material and lights a layer assignment uses
struct Assignment
{
    int material;               // -1 is not renderable
    uint firstLight, lightCount;
    uint pad0;
};

struct InstanceTransform
{
    float rows[12];             // 3 rows of 4, instance to parent
};

enum LayerSource
{
    LAYER_BEAUTY, LAYER_ALPHA, LAYER_POSITION, LAYER_WORLD_POSITION,
    LAYER_NG, LAYER_N, LAYER_ST, LAYER_DEPTH, LAYER_ATTRIBUTE, LAYER_ALBEDO,
    LAYER_ZERO
};

enum LayerFilter
{
    FILTER_SUM, FILTER_MIN, FILTER_MAX, FILTER_CLOSEST, FILTER_FIRST_SAMPLES
};

struct Layer
{
    uint source, filter;
    uint channels;
    uint offset;                // first float in the pixel
    uint attribute;             // first float in the corner's attributes
    float fallback;             // value when nothing is hit
    uint pad0, pad1;
};

struct Frame
{
    // Camera. The direction is through + right * px + up * py
    NativeVec3 eye;       float lensRadius;
    NativeVec3 through;   float focusDistance;
    NativeVec3 right;     float pixelAngle;
    NativeVec3 up;        float nearPlane;
    NativeVec3 viewX;     float farPlane;
    NativeVec3 viewY;     uint cameraFlags;
    NativeVec3 viewZ;     uint pad0;
    float cameraToWorld[12];    // render to world, 3 rows of 4

    uint width, height;         // of the rendered region
    uint originX, originY;
    uint frameNumber;
    uint samplesPerPixel;

    uint filterType;            // 0 box, 1 cubic, 2 quadratic
    float filterWidth;

    uint maxDepth, maxDiffuse, maxGlossy, maxMirror;
    uint splits;                // paths averaged into one sample
    uint lightSamples;
    float roughnessClamp;
    float clampValue;
    uint clampDepth;
    float rouletteThreshold;
    uint shadowFix;
    uint lightCount;            // lights the camera may see come first
    uint layerCount;
    uint layerFloats;
    uint hitGroupCount;
    uint consistentSamples;

    // Tables, as GPU addresses
    NATIVE_PTR(Mesh) meshes;
    NATIVE_PTR(Corner) corners;
    NATIVE_PTR(float) attributes;
    NATIVE_PTR(Assignment) assignments;
    NATIVE_PTR(Material) materials;
    NATIVE_PTR(Texture) textures;
    NATIVE_PTR(Light) lights;
    NATIVE_PTR(uint) lightLists;
    NATIVE_PTR(float) distributions;
    NATIVE_PTR(InstanceTransform) instances;
    NATIVE_PTR(Layer) layers;
    NATIVE_PTR(float) ggx;      // 33 x 33 albedos, then 33 averages
};

// What one dispatch renders
struct Wave
{
    uint firstPixel;            // into the pixel list
    uint pixelCount;
    uint sample;
    uint split;
};

struct Path
{
    NativeVec3 origin;     uint pixel;
    NativeVec3 direction;  float lastPdf;       // negative: count lights in full
    NativeVec3 throughput; uint depths;         // 8 bits each: ray, diffuse, glossy, mirror
    NativeVec3 radiance;   uint flags;
    float distance;
    float spread;                               // angle of the ray footprint
    float width;                                // width of the footprint
    float minRoughness;
    float lightChoice;                          // probability of picking a light at the last hit
    uint sample;                                // sequence number
    uint shadowReceiver;
    float tMin;
};

enum PathFlags
{
    PATH_ALPHA          = 1 << 0,
    PATH_ONLY_LIGHTS    = 1 << 1,
    PATH_FROM_DIFFUSE   = 1 << 2,
    PATH_FROM_GLOSSY    = 1 << 3,
    PATH_FROM_MIRROR    = 1 << 4
};

struct Pixel
{
    float sum[4];
    float odd[4];
    float count;
    float depth;                // of the closest hit
};

} // namespace native
} // namespace moonray
