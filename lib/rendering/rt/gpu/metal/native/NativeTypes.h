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

// A material setting: a constant, or a map multiplied by the constant.
struct Slot
{
    NativeVec3 value;
    int texture;                // image index, -1 for a constant, or -2 minus the program offset
};

enum { kMapInstructions = 128, kMapRegisters = 16, kMapDestinationShift = 10 };

enum MapFlags
{
    MAP_CUBIC      = 1 << 0,
    MAP_END        = 1 << 1,
    MAP_AVERAGE    = 1 << 2,
    MAP_UNIT_CLAMP = 1 << 3,
    MAP_MIX_CLAMP  = 1 << 4,
    MAP_NOISE_RGB  = 1 << 5,
    MAP_NOISE_INVERT = 1 << 6,
    MAP_NOISE_SMOOTH = 1 << 7,
    MAP_VECTOR2 = 1 << 8,
    MAP_NOISE_DOMAIN = 1 << 9,
    MAP_DWA_HSV = MAP_NOISE_RGB,
    MAP_DWA_HSL = MAP_NOISE_INVERT,
    MAP_TRIPLANAR_HEX = MAP_NOISE_RGB
};

static_assert(MAP_NOISE_DOMAIN < (1u << kMapDestinationShift));

enum MapOperation : uint
{
    MAP_LEAF, MAP_BLEND, MAP_PASS, MAP_PACK, MAP_MIX, MAP_DWA_MIX,
    MAP_MX_CLAMP, MAP_GAIN_OFFSET, MAP_SATURATION, MAP_GAMMA,
    MAP_CONTRAST, MAP_HUE, MAP_TMI,
    MAP_ADD, MAP_SUBTRACT, MAP_MULTIPLY, MAP_DIVIDE, MAP_POWER,
    MAP_OP_DIVIDE, MAP_OP_POWER, MAP_MINIMUM, MAP_MAXIMUM,
    MAP_ABS, MAP_FLOOR, MAP_CEIL, MAP_MODULO, MAP_FRACTION,
    MAP_CROSS, MAP_DOT, MAP_NORMALIZE, MAP_OVERLAY, MAP_SCREEN,
    MAP_OP_MODULO, MAP_LENGTH, MAP_SINE, MAP_COSINE, MAP_ROUND,
    MAP_ACOS, MAP_LT, MAP_LE, MAP_GT, MAP_GE,
    MAP_EQ, MAP_NE, MAP_AND, MAP_OR, MAP_NOT,
    MAP_XOR, MAP_SHL, MAP_SHR, MAP_BIT_AND, MAP_BIT_OR,
    MAP_VECTOR_EQ, MAP_VECTOR_NE,
    MAP_MX_SIGN, MAP_MX_TAN, MAP_MX_ASIN, MAP_MX_ACOS, MAP_MX_SQRT, MAP_MX_LN, MAP_MX_EXP,
    MAP_MX_TEXCOORD, MAP_MX_RAMPLR, MAP_MX_RAMPTB, MAP_MX_RAMP4, MAP_MX_SPLITLR, MAP_MX_SPLITTB, MAP_MX_CHECKER,
    MAP_MX_CONSTANT, MAP_MX_CONTRAST, MAP_MX_SMOOTHSTEP, MAP_MX_LUMA, MAP_MX_SATURATE,
    MAP_MX_MIX, MAP_MX_PLUS, MAP_MX_MINUS, MAP_MX_DIFFERENCE, MAP_MX_OVERLAY, MAP_MX_SCREEN,
    MAP_MX_BURN, MAP_MX_DODGE,
    MAP_MX_ATAN2, MAP_MX_SAFEPOWER, MAP_MX_DISTANCE, MAP_MX_REFLECT,
    MAP_STATE, MAP_CHECKER, MAP_PRIMVAR, MAP_NOISE, MAP_RAMP, MAP_PROJECTED_IMAGE,
    MAP_NORMAL_DISPLACEMENT, MAP_VECTOR_DISPLACEMENT, MAP_COMBINE_DISPLACEMENT, MAP_SWITCH_DISPLACEMENT,
    MAP_TRIPLANAR,
    MAP_MX_REMAP, MAP_MX_IFEQUAL, MAP_MX_IFGREATER, MAP_MX_IFGREATEREQ, MAP_MULTI_CHANNEL,
    MAP_MX_COMBINE3 = 101, MAP_MX_EXTRACT, MAP_MX_RGB_TO_HSV, MAP_INSTANCE_OBJECT,
    MAP_CHANNEL_COLOR, MAP_MONO_COLOR, MAP_NOISE_TRANSFORM,
    MAP_HAIR_LENGTH = 160, MAP_HAIR_COLUMN, MAP_HAIR_GRADE, MAP_HAIR_CLAMP,
    MAP_HAIR_LAYER_RADIUS, MAP_HAIR_LAYER_WEIGHT,
    MAP_TOON_FEATURE = 192, MAP_TOON_COLOR
};

// RampMap types and interpolation modes follow RampControl.isph.
enum MapRampType
{
    RAMP_V, RAMP_U, RAMP_DIAGONAL, RAMP_RADIAL, RAMP_CIRCULAR, RAMP_BOX, RAMP_U_TIMES_V,
    RAMP_FOUR_CORNER, RAMP_INPUT
};
enum MapRampInterpolation
{
    RAMP_STEP, RAMP_LINEAR, RAMP_EXPONENTIAL_UP, RAMP_EXPONENTIAL_DOWN, RAMP_SMOOTH,
    RAMP_CATMULL_ROM, RAMP_MONOTONE_CUBIC
};
enum MapRampSpace { RAMP_RENDER = 0, RAMP_REFERENCE = 5, RAMP_TEXTURE = 6, RAMP_EXPLICIT = 7 };
enum MapRampParameter
{
    RAMP_REPEAT_X, RAMP_REPEAT_Y, RAMP_WAVE_X, RAMP_WAVE_Y, RAMP_CLAMP, RAMP_FIRST_POINT
};
enum MapRampPoint
{
    RAMP_POSITION, RAMP_RED, RAMP_GREEN, RAMP_BLUE, RAMP_INTERPOLATION,
    RAMP_SLOPE_RED, RAMP_SLOPE_GREEN, RAMP_SLOPE_BLUE, RAMP_POINT_SIZE
};

// NoiseMap_v2 coordinates and parameters in Frame::curves.
enum MapNoiseSpace {
    NOISE_RENDER = 0, NOISE_REFERENCE = 5, NOISE_TEXTURE = 6, NOISE_INPUT = 7,
    NOISE_TRANSFORMED, NOISE_TRANSFORMED_REFERENCE
};
enum MapNoiseParameter
{
    NOISE_BASIS_X = 0, NOISE_BASIS_Y = 3, NOISE_BASIS_Z = 6, NOISE_TRANSLATE = 9,
    NOISE_FREQUENCY = 12, NOISE_LEVEL, NOISE_PERSISTENCE, NOISE_LACUNARITY,
    NOISE_DISTORTION, NOISE_BIAS, NOISE_GAIN, NOISE_FIRST_TABLE
};
enum { kNoiseTableSize = 2048, kNoiseEntry = 4, kNoiseMaxLevels = 32 };

// Source operands use postorder instruction numbers until allocation, then
// register numbers. The destination occupies the upper bits of flags.
struct MapInstruction
{
    Slot input;
    union {
        float amount;
        int gammaInput; // MAP_MX_REMAP
        int noiseFractalInput; // MAP_NOISE with a remap packet
        int noiseScaleInput; // MAP_NOISE_TRANSFORM
    };
    union {
        float thresholdMin;
        int noiseEdgesInput; // MAP_NOISE with a remap packet
        int noiseTransformDomainInput; // MAP_NOISE_TRANSFORM
    };
    union {
        float thresholdMax;
        int noiseDomainInput; // MAP_NOISE_DOMAIN
    };
    int amountInput;            // -1 uses amount alone
    int colorA;
    int colorB;
    uint flags;
    MapOperation operation;
    int lowerInput, upperInput; // optional bound blend thresholds
};

// ProjectTriplanarMap_v2 uses two row-major affine matrices and one 2D
// affine transform per texture in Frame::curves.
enum MapTriplanarSource { TRIPLANAR_SURFACE = 0, TRIPLANAR_EXPLICIT = 2 };
enum MapTriplanarParameter
{
    TRIPLANAR_POINT = 0, TRIPLANAR_NORMAL = 12, TRIPLANAR_BLEND_POWER = 21,
    TRIPLANAR_HEX_ROTATION, TRIPLANAR_HEX_OFFSET, TRIPLANAR_HEX_FALLOFF,
    TRIPLANAR_FATAL_COLOR, TRIPLANAR_FIRST_FACE = TRIPLANAR_FATAL_COLOR + 3
};
enum { TRIPLANAR_FACE_TEXTURE = 6, TRIPLANAR_FACE_SIZE };

// What the materials of a scene use. The GPU program leaves the rest out.
enum Features
{
    FEATURE_LAYERS          = 1 << 0,   // physical ones
    FEATURE_GLASS           = 1 << 1,
    FEATURE_COAT            = 1 << 2,
    FEATURE_FUZZ            = 1 << 3,
    FEATURE_WALK            = 1 << 4,
    FEATURE_TRANSLUCENCY    = 1 << 5,
    FEATURE_SURFACE_EXTRAS  = 1 << 6,   // optical films, brushed metal, porous diffuse, presence
    FEATURE_LIGHT_EXTRAS    = 1 << 7,   // filters, shaping, spread, spots and cylinders
    FEATURE_LIGHT_PATHS     = 1 << 8,   // layers of light path expressions
    FEATURE_MAP_PROGRAMS    = 1 << 9,   // procedural maps on material slots
    FEATURE_OUTPUTS         = 1 << 10,
    FEATURE_LEGACY_LAYERS   = 1 << 11,
    FEATURE_SPATIAL_GRAPH   = 1 << 12,
    FEATURE_LOBE_LIGHT_SETS  = 1 << 13,
    FEATURE_MAP_NOISE       = 1 << 14,
    FEATURE_MATERIAL_SIDES  = 1 << 15,
    FEATURE_MAP_RAMP        = 1 << 16,
    FEATURE_COAT_RETURNS    = 1 << 17,
    FEATURE_FLAKES          = 1 << 18,
    FEATURE_PIGMENT         = 1 << 19,
    FEATURE_ANALYTIC        = 1 << 20,
    FEATURE_FACETS          = 1 << 21,
    FEATURE_LEGACY_WALK     = 1 << 22,
    FEATURE_DIFFUSION       = 1 << 23,
    FEATURE_IRIDESCENCE     = 1 << 24,
    FEATURE_COLOR_CORRECTION = 1 << 25,
    FEATURE_ADJUST          = 1 << 26,
    FEATURE_AUTOBUMP        = 1 << 27,
    FEATURE_CURVATURE       = 1 << 28,
    FEATURE_MESH_LIGHT      = 1 << 29,
    FEATURE_MATERIAL_AOV    = 1u << 30,
    FEATURE_ALL             = (1u << 31) - 1
};

enum ExtraFeatures : uint
{
    EXTRA_MEDIA = 1u << 0,
    EXTRA_VDB_MEDIUM = 1u << 2,
    EXTRA_MEDIA_OVERLAP = 1u << 3,
    EXTRA_CONVEX_MEDIA = 1u << 4,
    EXTRA_HAIR_MAPS = 1u << 5,
    EXTRA_CURVES = 1u << 6,
    EXTRA_HAIR_DIFFUSE = 1u << 7,
    EXTRA_HAIR_CORRECTION = 1u << 8,
    EXTRA_HAIR_LAYER = 1u << 9,
    EXTRA_GLITTER = 1u << 10, // Also gates ToonMap signed differentials.
    EXTRA_TOON = 1u << 11,
    EXTRA_COATED_GLASS = 1u << 12,
    EXTRA_USD_MAPPED_PARAMETERS = 1u << 13,
    EXTRA_USD_CONSTANT_NORMAL = 1u << 14,
    EXTRA_MAPPED_NORMAL_DIALS = 1u << 15,
    EXTRA_RAMP_COLOR = 1u << 16,
    EXTRA_NOISE_REMAP = 1u << 17,
    EXTRA_MX_CHANNEL = 1u << 18,
    EXTRA_NOISE_REFERENCE = 1u << 19,
    EXTRA_NOISE_DOMAIN = 1u << 20,
    EXTRA_PORTAL_LIGHT = 1u << 21,
    EXTRA_MESH_LIGHT_TREE = 1u << 22,
    EXTRA_DEEP_LIGHT_FILTERS = 1u << 23,
    EXTRA_SHADOW_FALLOFF = 1u << 24,
    EXTRA_MESH_LIGHT_VERTEX_DATA = 1u << 25,
    EXTRA_CAMERA_PROJECTION = 1u << 30,
    EXTRA_VDB_FILTER = 1u << 1,
    EXTRA_OUTPUT_SAMPLE_CUTOFF = 1u << 26,
    EXTRA_OUTPUT_PREVIEW = 1u << 27,
    EXTRA_OUTPUT_CRYPTOMATTE = 1u << 28,
    EXTRA_OUTPUT_DIFFUSE_ROUGHNESS = 1u << 29,
    EXTRA_OUTPUT_HEAT_MAP = EXTRA_OUTPUT_DIFFUSE_ROUGHNESS
};

enum FastPreviewMode : uint
{
    PREVIEW_NORMALS, PREVIEW_SHADING_NORMALS, PREVIEW_FACING_RATIO,
    PREVIEW_INVERSE_FACING_RATIO, PREVIEW_UVS, PREVIEW_INVALID
};

enum MaterialFlags
{
    MATERIAL_EON            = 1 << 0,
    MATERIAL_NORMAL_MAP     = 1 << 1,
    MATERIAL_THIN           = 1 << 2,
    MATERIAL_NO_CAUSTICS    = 1 << 3,   // only diffuse is seen from diffuse
    MATERIAL_LAYERED_COAT   = 1 << 4,   // the coat dims what is below it
    MATERIAL_BENDING_COAT   = 1 << 5,   // and refracts
    MATERIAL_BECKMANN       = 1 << 6,
    MATERIAL_BECKMANN_COAT  = 1 << 7,
    MATERIAL_LTC_FUZZ       = 1 << 8,
    MATERIAL_ABSORBING_FUZZ = 1 << 9,
    MATERIAL_OWN_GLASS_ROUGHNESS = 1 << 10,
    MATERIAL_COLOR_TRANSLUCENT = 1 << 11,   // translucency dims diffuse per channel
    MATERIAL_WALK           = 1 << 12,  // random walk below the surface
    MATERIAL_LEGACY_WALK    = 1 << 13,
    MATERIAL_WALK_SINGLE_ALBEDO = 1 << 14,
    MATERIAL_WALK_OVERLAPS  = 1 << 15,  // counts the surfaces it is inside of
    MATERIAL_WALK_NORMAL_MAP = 1 << 16,
    MATERIAL_PRESENCE       = 1 << 17,
    MATERIAL_COAT_NORMAL    = 1 << 18,  // maps of their own
    MATERIAL_FUZZ_NORMAL    = 1 << 19,
    MATERIAL_OPACITY        = 1 << 20,  // transmission holds its opposite
    MATERIAL_POROUS         = 1 << 21,  // with MATERIAL_EON, whose layering it shares
    MATERIAL_DIRECTIONAL_NORMAL = 1 << 22,
    MATERIAL_WALK_INTERIOR = 1 << 23,
    MATERIAL_WALK_SPATIAL = 1 << 24,
    MATERIAL_DWA_EMISSION = 1 << 25,
    MATERIAL_COAT_DARKEN = 1 << 26,
    MATERIAL_COAT_ROUGHEN = 1 << 27,
    MATERIAL_COAT_RETURNS = 1 << 28,
    MATERIAL_PIGMENT = 1 << 29,
    MATERIAL_FACETS = 1 << 30
};

enum {
    kSidedUniformFlags = MATERIAL_THIN | MATERIAL_BECKMANN | MATERIAL_BECKMANN_COAT | MATERIAL_BENDING_COAT
};

enum {
    kFilmTableSize = 198,
    kFilmKnotSize = kFilmTableSize + 1,
    kFilmStepNm = 5,
    kFilmMaxNm = 2000,
    kFilmBins = kFilmMaxNm / kFilmStepNm
};

struct ColorCorrection
{
    Slot amount, hue, saturation, gain, tmi;
    uint next;
};

struct Adjustment
{
    Slot amount, emission;
    int specular[3], roughness[7], presence[3], color[4];
    uint emissionMode, disableSpecular, disableCoat, disableDiffuse;
};

enum FabricFlags
{
    FABRIC_ENABLED = 1 << 0,
    FABRIC_UV_TANGENT = 1 << 1,
    FABRIC_INDEPENDENT_WEFT = 1 << 2
};

struct ToonData
{
    uint rampOffset, rampCount, version;
    uint extendRamp;
    Slot inputScale, terminatorShift, flatness, falloff;
};

#include "NativeGlitterData.h"

#include "NativeHairFields.h"

enum HairModel { HAIR_NONE, HAIR_DIFFUSE, HAIR_REFLECTION };

struct Material
{
    uint hairModel;
    Slot hairBack, hairSubsurface, hairTint, hairRoughness, hairShift;
    float hairIor;
    uint hairFresnel;
    HairScatteringSlots hairScattering;
    uint glitterIndex; // one-based, zero without glitter
    uint toonIndex; // one-based, zero for conventional diffuse
    uint adjustment;
    uint correction, correctionSource; // one-based. Source retains the original light sets
    uint iridescenceTarget, hueFlip, irisRamp, irisCount, irisHSV;
    Slot iridescence, irisPrimary, irisSecondary, irisThickness, irisExponent, irisNormal, irisGrazing;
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
    Slot normalVariance;        // covariance, or the first three slope moments
    Slot emission;
    Slot coatThickness;
    Slot coatColor;             // of the light that passes a unit of the coat
    Slot fuzz;
    Slot fuzzColor;
    Slot fuzzRoughness;
    Slot fuzzDensity, fuzzThreadAngle;
    uint fuzzStructure;
    uint fabric;
    Slot fabricDiffuse, warpColor, warpRoughness, weftColor, weftRoughness, warpElevation, warpDirection;
    float warpCoverage;
    Slot transmission;
    Slot transmissionColor;
    Slot transmissionRoughness;
    Slot translucency;
    Slot translucencyColor;
    Slot scatterDistance;       // of the random walk, in millimeters
    Slot anisotropy;
    Slot presence;
    Slot coatNormal;            // value.x is the dial
    Slot fuzzNormal;
    float ior;
    float coatIor;
    uint flags;
    float abbeNumber;           // primary-ray dispersion, zero disables
    float glassIor;             // for refraction
    Slot usdIor;                // shared index on a mapped USD Preview surface
    Slot usdOpacityThreshold;   // authored USD Preview cutout, evaluated before clamping opacity
    uint usdMappedOpacityThreshold;
    Slot walkColor, walkDensity, fiberDirection;
    float fiberRoughness, fiberExtinction;
    float walkAnisotropy;
    float walkExitIor;
    float walkExitRoughness;
    float walkExitFlux;
    Slot crease;
    uint diffusion;         // 1 normalized, 2 dipole, 0 for walks
    float meters;               // of a scene unit
    float presenceThreshold;    // above 0 makes presence all or nothing
    float normalFiltering;      // Toksvig, 0 is off
    Slot inputNormalDial, coatNormalDial, fuzzNormalDial;
    uint mappedNormalDials;     // corresponding MATERIAL_*_NORMAL bits
    float normalVarianceDial;   // AA dial, premultiplied by constant normal strength squared
    int normalVarianceMoments;  // remaining slope moments, -1 for a direct covariance
    int metalFilm;              // bare optical conductor, -1 is artist reflectivity
    int conductorFilm;          // filmed conductor table or thickness series in Frame::curves
    int dielectricFilm;         // filmed dielectric table or thickness series
    int filmTarget;             // 1 base, 2 clearcoat, 3..5 physical interfaces
    Slot filmThickness;         // in nanometres
    Slot shadingTangent;   // direction of the brushing
    int layers;                 // place in Frame::physicalLayers, -1 is none
    uint diffuseLightSet, specularLightSet; // one plus the membership mask offset in Frame::lightLists
    int frontMaterial, backMaterial;       // one-based indices for two-sided selection, zero for a leaf
};

// The physical layers of a material, outside to inside
enum { kPhysicalLayers = 3 };

struct PhysicalLayers
{
    struct
    {
        Slot mask, ior, roughness, anisotropy, normal;
        Slot thickness, absorption, phase, scattering, particleRoughness;
        int particles;          // 0 grains, 1 flakes, 2 threads
        int film[3];            // incident from air, layer 1 or layer 2
    } layer[kPhysicalLayers];
    uint accurate;             // request the layer walk when the base and optical depth permit
    uint mayUseFlux;           // scene specialization must retain the column solver
    uint complexBase;
    uint pad2;
};

// Where the energy tables start in Frame::tables
enum TableOffsets
{
    TABLE_GGX           = 0,                    // 33 x 33 albedos by roughness, 33 averages
    TABLE_BECKMANN      = TABLE_GGX + 33 * 34,
    TABLE_GLASS_ENTER   = TABLE_BECKMANN + 33 * 34,     // 33 x 33 x 33
    TABLE_GLASS_LEAVE   = TABLE_GLASS_ENTER + 33 * 33 * 33,
    TABLE_GLASS_ENTER_AVERAGE = TABLE_GLASS_LEAVE + 33 * 33 * 33,
    TABLE_GLASS_LEAVE_AVERAGE = TABLE_GLASS_ENTER_AVERAGE + 33 * 33,
    TABLE_VELVET        = TABLE_GLASS_LEAVE_AVERAGE + 33 * 33,  // 20 roughnesses x 100
    TABLE_VELVET_SCALE  = TABLE_VELVET + 2000,
    TABLE_WALK          = TABLE_VELVET_SCALE + 20,      // 14 anisotropies x 33 colors
    TABLE_END           = TABLE_WALK + 14 * 33
};

struct Texture
{
    NativeVec3 saturation, contrast;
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
    TEXTURE_ALPHA_ONLY  = 1 << 2,
    TEXTURE_ONE_CHANNEL = 1 << 3,   // of the number in bits 8 and 9
    TEXTURE_DECODED     = 1 << 4,   // a normal map whose gain and offset make vectors
    TEXTURE_ORIENT_NORMAL = 1 << 5, // ImageNormalMap with turned or mirrored bumps
    TEXTURE_SATURATION = 1 << 6,
    TEXTURE_CONTRAST = 1 << 7,
    TEXTURE_CHANNEL_SHIFT = 8,
    TEXTURE_USD_WRAP = 1 << 10,
    TEXTURE_S_SHIFT = 11,
    TEXTURE_T_SHIFT = 13,
    TEXTURE_POST_FILTER_GAMMA = 1 << 15
};

enum LightType { LIGHT_RECT, LIGHT_DISK, LIGHT_SPHERE, LIGHT_DISTANT, LIGHT_ENV, LIGHT_SPOT, LIGHT_CYLINDER, LIGHT_MESH };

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
    LIGHT_SAMPLED_ONLY  = 1 << 8,   // its shadows let light through
    LIGHT_PRESENCE_SHADOWS = 1 << 9,
    LIGHT_MOVING = 1 << 10,
    LIGHT_TERMINATOR = 1 << 11,
    LIGHT_PORTAL = 1 << 12,
    LIGHT_MESH_TREE = 1 << 13,
    LIGHT_MESH_VERTEX_DATA = 1 << 14,
    LIGHT_SCALE_MOTION = 1 << 15
};

struct Light
{
    NativeVec3 motionShift;
    NativeVec3 rotation; float motionCos;
    NativeVec3 position;  uint type;
    NativeVec3 x;         float halfWidth;      // render space, unit length
    NativeVec3 y;         float halfHeight;     // disk and sphere: radius
    NativeVec3 z;         float area;           // a spot light: of the lens
    NativeVec3 radiance;  uint flags;
    NativeVec3 focusTint; float focus;
    NativeVec3 shadowColor; float coneAngle;
    float coneSoftness, tanSpread, cosAngle, versine;
    float diffuseScale, specularScale;
    float minShadowDistance, maxShadowDistance;
    uint visibility;            // the ray masks of the lobes it lights
    int image;                  // tile table index of the emission image
    union { uint meshStart; uint portalReference; }; // triangle table offset or light index
    uint meshCount;
    union { int distribution; int meshMap; }; // distribution table or map-program slot
    int imageWidth, imageHeight;
    uint ies;                   // 1 + LM-63 table offset, or zero
    uint falloff;               // curve of a spot light, as in FalloffCurve
    union { float focalDistance; float motionEndScale; };
    float focalRadius, focalRadiusY;
    float falloffGradient, blackLevel;
    float shadowStart, shadowEnd;   // occluders only count in this range
    uint shadowCurve;           // PathIntegratorUtil clearRadiusFalloffType
    uint64_t id;                // names the light in shadow links
};

enum LightFilterType
{
    LIGHTFILTER_END, LIGHTFILTER_CONSTANT, LIGHTFILTER_DECAY, LIGHTFILTER_ROD,
    LIGHTFILTER_BARN_DOOR, LIGHTFILTER_RAMP, LIGHTFILTER_COMBINE, LIGHTFILTER_COOKIE, LIGHTFILTER_VDB
};

enum LightFilterFlags
{
    LIGHTFILTER_INVERT      = 1 << 0,
    LIGHTFILTER_NEAR        = 1 << 1,   // decay: which ends fall off
    LIGHTFILTER_FAR         = 1 << 2,
    LIGHTFILTER_PHYSICAL    = 1 << 3,   // barn doors that block rays
    LIGHTFILTER_TO_LIGHT    = 1 << 4,   // ramps: by distance to the light,
    LIGHTFILTER_RADIAL      = 1 << 5,   // or to the filter, or else along an axis
    LIGHTFILTER_MIRROR      = 1 << 6,
    LIGHTFILTER_FIRST       = 1 << 7,
    LIGHTFILTER_LAST        = 1 << 8,
    LIGHTFILTER_WIDE_STACK  = 1 << 9
};

enum { kCurveSteps = 512 };

// Every light of an assignment may have a chain of these, up to LIGHTFILTER_END
enum { kFilterRegisters = 16, kWideFilterRegisters = 64 };

struct LightFilter
{
    uint type;
    uint flags;
    float density;
    int motion;                 // curve storage offset, -1 static, -2 moving local emitter, -3 dome or distant
    int curve;                  // first of kCurveSteps + 1 colors in Frame::curves
    NativeVec3 color;
    uint mode;                  // combine: how. Barn doors: what is in front of them
    float toFilter[12];         // from render space, 3 rows of 4
    float toScreen[12];         // barn doors: the rows for x, y and w
    float corner[4];            // barn doors: opening. Rods: half the box
    float edges[4];             // barn doors: 1 / width of left, bottom, right, top
    float radius, edge, focalDistance, front;
    float range[4];             // decay: near start and end, far start and end. Ramps: start and scale
    float nearDistance;
    uint children;              // combine: how many of the next belong to it
    int cookieTexture;          // cookie map slot or offset of a packed VDB grid
    uint parent;                // enclosing group index + 1, zero for roots
};

// One corner of a triangle, in the order of the acceleration structure
struct Corner
{
    uint normal;                // octahedral, 2 x 16 bit
    float s, t;
};

struct Mesh
{
    uint glitterObjectTransform; // one-based offset to render-to-object rows in attributes
    uint bumpStart;            // one-based offset to pre-displacement P,N pairs
    uint bumpStep;             // floats to next shutter key
    uint bumpReference;        // reference mesh vertices live in prototype space
    uint firstCorner;
    uint firstAttribute;
    uint attributeStep;         // offset in floats to shutter-close values, zero for static attributes
    uint attributeStride;       // floats per corner, 0 when the mesh has one value
    uint cornerStride;          // second mesh normal/UV key, or 1 + second-key offset for authored point ST
};

// Which material and lights a layer assignment uses
struct Assignment
{
    int material;               // -1 is not renderable
    uint root, traceSet;         // original shader identity and one-based assignment mask
    uint firstLight, lightCount;
    Slot displacement;          // vector program evaluated on the smooth mesh
    uint fiberTransform;        // three basis vectors in curves when fibers are enabled
    uint filtered;              // the light list is followed by one chain of filters per light
};

struct InstanceTransform
{
    float rows[12];             // 3 rows of 4, instance to parent
    float shadowEpsilon;        // negative when no override is present
    uint motion, keyCount;      // row keys in frame.attributes, zero count for static instances
    uint firstOverride;         // one-based offset into frame.attributes, zero if absent
};

enum LayerSource
{
    LAYER_BEAUTY, LAYER_ALPHA, LAYER_POSITION, LAYER_WORLD_POSITION,
    LAYER_NG, LAYER_N, LAYER_ST, LAYER_DEPTH, LAYER_DPDS, LAYER_DPDT, LAYER_MOTION, LAYER_ATTRIBUTE, LAYER_ALBEDO,
    LAYER_LOBE_COLOR, LAYER_LOBE_NORMAL, LAYER_LOBE_ROUGHNESS, LAYER_LOBE_MATTE,
    LAYER_EMISSION, LAYER_SS_COLOR, LAYER_SS_NORMAL, LAYER_SS_RADIUS, LAYER_SS_MATTE,
    LAYER_DSDX, LAYER_DSDY, LAYER_DTDX, LAYER_DTDY, LAYER_WIRE,
    LAYER_ZERO,
    LAYER_VISIBILITY,
    LAYER_LIGHT_PATH            // the bit of its light path expression is in attribute
};

enum LayerFilter
{
    FILTER_SUM, FILTER_MIN, FILTER_MAX, FILTER_CLOSEST, FILTER_FIRST_SAMPLES
};

// Light path expressions: what a path did so far is a state. The table has a row for each, with
// the state after every event, then the layers that a hit of every light and emission go to.
// State 0 is of no use to any layer.
enum {
    LIGHT_PATH_DIFFUSE, LIGHT_PATH_GLOSSY, LIGHT_PATH_MIRROR,   // the same three below
    LIGHT_PATH_BELOW,                                           // and into the surface
    LIGHT_PATH_STRAIGHT = 6, LIGHT_PATH_EVENTS
};

// Cryptomatte: ids and how many samples hit them, after the layers of a pixel
enum { kCryptomatteIds = 8, kCryptomatteFragmentFloats = 10,
       kCryptomatteFragmentBufferFloats = 1 + kCryptomatteIds * kCryptomatteFragmentFloats };
enum CryptomatteFailure { CRYPTO_FRAGMENT_CAPACITY = 1, CRYPTO_STOCHASTIC_PRESENCE, CRYPTO_NONFINITE_ID };

enum { kDeepSurfaceIdLimit = 6, kDeepSurfaceHitFloats = 5,
       kDeepSurfaceRaster = kDeepSurfaceHitFloats + kDeepSurfaceIdLimit,
       kDeepSurfaceFloats = kDeepSurfaceRaster + 2 };

struct Layer
{
    uint source, filter;
    uint channels;
    uint offset;                // first float in the pixel
    uint attribute;             // first float in the corner's attributes
    float fallback;             // value when nothing is hit
    uint assignmentMask;        // 1 + offset in lightLists, or 0 for no label filter
    uint pad1;
};

enum { kMaxNativeMedia = 4 };
enum NativeVolumeOverlapMode { VOLUME_SUM = 0, VOLUME_MAX = 1, VOLUME_RND = 2 };

struct Medium
{
    float toLocal[12];
    NativeVec3 halfSize, extinction, albedo, emission;
    float g;
    uint visibility, assignment;
    int grid, temperatureGrid, extinctionGrid;
    uint gridInterpolation;
    NativeVec3 gridCenter;
    float step, shadowStep;
    uint planeOffset, planeCount;
};
enum CameraProjection { CAMERA_PROJECTIVE, CAMERA_SPHERICAL, CAMERA_FISHEYE, CAMERA_DOME, CAMERA_BAKE };
enum BakeCameraFlags { CAMERA_BAKE_MODE_MASK = 3, CAMERA_BAKE_RELATIVE_BIAS = 4,
                       CAMERA_BAKE_HAS_NORMALS = 8 };
enum CameraProjectionFlags { CAMERA_ZENITH = 1, CAMERA_FLIP_X = 2, CAMERA_FLIP_Y = 4,
                             CAMERA_INSIDE_OUT = 8, CAMERA_STEREO = 16, CAMERA_LARGE_APERTURE = 32 };

struct Frame
{
    NATIVE_PTR(ToonData) toonData;
    NATIVE_PTR(GlitterData) glitterData;
    int glitterRefP, glitterRefN;
    uint toonCount;
    uint walkEntry; // append entry frame and primitive coordinates to spatial walks
    // Camera. The direction is through + right * px + up * py
    NativeVec3 eye;       float lensRadius;
    NativeVec3 through;   float focusDistance;
    NativeVec3 right;     float pixelAngle;
    NativeVec3 up;        float nearPlane;
    NativeVec3 viewX;     float farPlane;
    NativeVec3 viewY;     uint cameraFlags;
    NativeVec3 viewZ;     uint maxPresence;     // cutouts in a row, 0 when nothing is cut out
    NativeVec3 cameraRotation; float cameraCos;
    NativeVec3 cameraShift; float shutterBias;
    NativeVec3 inverseShift; float shutterDuration;
    NativeVec3 cameraCenter; uint orthographic;
    NativeVec3 closeThrough; uint animatedProjection;
    NativeVec3 closeRight; float closePixelAngle;
    NativeVec3 closeUp;
    float projectionDelta[12];
    float projection[12]; // screen x, y and homogeneous denominator
    uint cameraProjection, cameraProjectionFlags;
    float cameraParameters[6];
    uint motionOutput, geometryMotion, lightMotion, analytic;
    uint curveCount;
    uint wire;
    float primaryDifferential, differentialScale;
    float textureScale, primaryTextureScale;
    float cameraToWorld[12];    // render to world, 3 rows of 4
    float worldToRender[12];    // displacement shader transform for reference meshes

    uint width, height;         // of the rendered region
    uint originX, originY;
    uint frameNumber;
    uint samplesPerPixel; // fixed normalization count of consistent-sampling AOVs

    uint filterType;            // 0 box, 1 cubic, 2 quadratic, 3 tabulated
    uint filterCdf, filterBins;
    uint apertureOffset, apertureSides, apertureWidth, apertureHeight;
    float filterWidth;

    uint maxDepthOrPreviewMode; // FastPreviewMode when EXTRA_OUTPUT_PREVIEW is enabled
    uint maxDiffuse, maxGlossy, maxMirror, maxHair;
    uint splits;                // paths averaged into one sample
    uint lightSamples;
    float roughnessClamp;
    float clampValue;
    uint clampDepth;
    float rouletteThreshold;
    uint shadowFix;
    uint lightCount;            // lights the camera may see come first
    uint layerCount;
    uint layerFloats;           // per pixel, with the Cryptomatte
    int cryptomatteAttribute;   // place of the id among the attributes, -1 is none
    uint cryptomatteOffset;
    uint lightPathStart;        // state of camera rays, 0 without expressions
    uint hitGroupCount;
    uint legacyTrials;          // CPU primary BSSRDF sample count
    uint maxSubsurface;         // walks in one path
    uint lightPathTable;        // place in lightLists
    uint lightPathRow;
    uint visibilityMask;
    uint unoccludedMask;        // LPEs that accumulate before shadow attenuation

    uint mediumCount, volumeSamples, volumeOverlapMode;
    float volumeSurface;        // distance into an even volume where depth outputs see it, or 0
    uint cryptomatteSettings;   // 1 + offset in curves, or 0 for ID-only accumulation
    uint deepOffset;            // 1 + offset in pixel output floats, or 0 for flat output
    uint heatMapOffset;         // 1 + offset of per-wave ray count in pixel output floats
    uint deepVolumeEnabled;

    // Tables, as GPU addresses
    NATIVE_PTR(Mesh) meshes;
    NATIVE_PTR(Corner) corners;
    NATIVE_PTR(float) attributes;
    NATIVE_PTR(Assignment) assignments;
    NATIVE_PTR(Material) materials;
    NATIVE_PTR(Texture) textures;
    NATIVE_PTR(MapInstruction) mapInstructions;
    NATIVE_PTR(Light) lights;
    NATIVE_PTR(uint) lightLists;
    NATIVE_PTR(float) distributions;
    NATIVE_PTR(InstanceTransform) instances;
    NATIVE_PTR(Layer) layers;
    NATIVE_PTR(float) tables;   // of TableOffsets
    NATIVE_PTR(LightFilter) filters;
    NATIVE_PTR(float) curves;   // light filter, film, transform and noise data
    NATIVE_PTR(PhysicalLayers) physicalLayers;
    NATIVE_PTR(ColorCorrection) corrections;
    NATIVE_PTR(Adjustment) adjustments;
    NATIVE_PTR(Medium) media;
    NATIVE_PTR(float) volumeGrids;
};

// What one dispatch renders
struct Wave
{
    uint firstPixel;            // into the pixel list
    uint pixelCount;
    uint sample;
    uint split;
};

// Same inherited-set limit as the CPU's Rdl2LightSetList.
enum { kParentLightSets = 8 };

struct SignedRayDifferentials
{
    NativeVec3 px, py, dx, dy;
    uint valid;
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
    uint lightNormal;                           // octahedral normal used by the last rectangle proposal
    uint sample;                                // sequence number
    uint shadowReceiver;
    float tMin;
    float time;
    NativeVec3 lightPathScale;  // share of the throughput that is of the lobes in lightPath
    uint lightPath;             // state
    uint lobeLightSet;          // the previous lobe, tested in addition to the inherited sets
    uint parentLightSets[kParentLightSets];
    uint hairDepth;
    float curveStart;           // where the indirect ray leaves a curve, 0 elsewhere
};

enum PathFlags
{
    PATH_ALPHA          = 1 << 0,
    PATH_ONLY_LIGHTS    = 1 << 1,
    PATH_FROM_DIFFUSE   = 1 << 2,
    PATH_FROM_GLOSSY    = 1 << 3,
    PATH_FROM_MIRROR    = 1 << 4,
    PATH_TRANSMITTED    = 1 << 5,
    PATH_WALKING        = 1 << 6,   // below the surface
    PATH_EXIT           = 1 << 7,   // the walk ended here, direction is the normal
    PATH_LEGACY_BOUNCE  = 1 << 8,   // indirect from the entry, lighting at the exit
    PATH_VOLUME         = 1 << 9,   // direct volume scattering depth consumed
    PATH_WALK_ENTERED   = 1 << 10,  // came from the front of the surface
    PATH_IGNORE_MEDIA   = 1 << 11,  // replay hard surfaces without media
    PATH_INVALID_CAMERA = 1 << 12,
    PATH_WALKS_SHIFT    = 24        // walks so far
};

static_assert((PATH_INVALID_CAMERA &
               (0x1ffu | (1u << 9) | PATH_WALK_ENTERED | (1u << 11) | (~0u << PATH_WALKS_SHIFT))) == 0,
              "Invalid camera rays must not overlap surface, volume, or walk state");

// A random walk that is under way
struct Walk
{
    NativeVec3 color;      float footprint;
    NativeVec3 distance;   uint shell;          // surfaces around the point
    NativeVec3 normal;     uint material;
    uint importanceFlight;      // legacy Dwivedi proposal across dispatches
    NativeVec3 start;      uint count;          // flights so far
    float epsilon;
    float shadowEpsilon;
    // A legacy retry never has a spatial interior. Reuse its entry storage.
    union {
        struct { float entryS, entryT, entryWidthS, entryWidthT; };
        struct { NativeVec3 creaseX; float creaseY; };
    };
    NativeVec3 interiorColor;
    NativeVec3 fiber;
    float density;
};

// Appended only for scenes combining collision P with surface attributes.
// Keep the interpolants, never pointers into transient intersection storage.
struct WalkEntry
{
    NativeVec3 ng, dpds, dpdt, wo, weights, dnds, dndt;
    uint mesh, corner, overrideCount;
    uint overrides[16];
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
