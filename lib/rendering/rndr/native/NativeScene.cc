// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#include <moonray/rendering/rt/gpu/metal/NativeMediaPolicy.h>

#include "NativeScene.h"
#include "NativePortals.h"
#include "NativeMeshMotion.h"
#include "NativeLightMotion.h"
#include "NativeCameras.h"
#include "NativeLargeAperture.h"
#include "NativeOutputSampleMap.h"
#include "NativeOutputPreview.h"
#include "NativeOutputCryptomatte.h"
#include "NativeOutputDeep.h"
#include "NativeOutputDeepVolume.h"
#include "NativeFilters.h"
#include "NativeVdbVolume.h"
#include "NativeDisjointMedia.h"
#include "NativeMapTrials.h"

#include <moonray/common/noise/Perlin.h>
#include <moonray/common/noise/Worley.h>
#include <moonray/rendering/rndr/RenderOutputDriver.h>
#include <moonray/rendering/geom/IntersectionInit.h>
#include <moonray/rendering/geom/prim/BVHUserData.h>
#include <moonray/rendering/geom/prim/Primitive.h>
#include <moonray/rendering/geom/prim/Mesh.h>
#include <moonray/rendering/shading/RampControl.h>
#include <moonray/rendering/shading/ColorCorrect.h>
#include <moonray/rendering/mcrt_common/ThreadLocalState.h>
#include <moonray/rendering/pbr/camera/ProjectiveCamera.h>
#include <moonray/rendering/pbr/core/Aov.h>
#include <moonray/rendering/pbr/core/Constants.h>
#include <moonray/rendering/pbr/core/Scene.h>
#include <moonray/rendering/pbr/integrator/PathIntegrator.h>
#include <moonray/rendering/pbr/integrator/WalkMedium.h>
#include <moonray/rendering/pbr/light/Light.h>
#include <moonray/rendering/pbr/light/MeshLight.h>
#include <moonray/rendering/pbr/light/SpotLight.h>
#include <moonray/rendering/pbr/lightfilter/LightFilter.h>
#include <moonray/rendering/pbr/sampler/PixelFilter.h>
#include <moonray/rendering/shading/Intersection.h>
#include <moonray/rendering/shading/Ior.h>
#include <moonray/rendering/shading/WalkInterior.h>
#include <moonray/rendering/shading/TextureColorManagement.h>
#include <moonray/rendering/shading/bsdf/FilmOptics.h>
#include <moonray/rendering/shading/bsdf/Fresnel.h>

#include <scene_rdl2/scene/rdl2/RenderOutput.h>
#include <scene_rdl2/scene/rdl2/rdl2.h>
#include <scene_rdl2/render/util/Random.h>

#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <utility>

namespace moonray {
namespace rndr {

using namespace scene_rdl2::math;
namespace rdl2 = scene_rdl2::rdl2;

namespace {

NativeVec3 toNative(const Vec3f& v) { return {v.x, v.y, v.z}; }
NativeVec3 toNative(const Color& c) { return {c.r, c.g, c.b}; }

void
toRows(const Mat4f& m, float* rows)
{
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) rows[4 * r + c] = m[c][r];
    }
}

} // anonymous namespace

/// Reads settings of a shader by name. Whatever is set to something the tables
/// cannot hold is reported.
class MaterialReader
{
public:
    MaterialReader(NativeScene& scene, const rdl2::SceneObject* object) :
        mScene(scene), mObject(object), mClass(object->getSceneClass()) {}

    bool has(const char* name) const { return mClass.hasAttribute(name); }
    auto attributeType(const char* name) const { return mClass.getAttribute(name)->getType(); }
    bool isScalar(const char* name) const { return mClass.getAttribute(name)->getType() == rdl2::TYPE_FLOAT; }

    template <typename T>
    T get(const char* name, T missing) const
    { return has(name) ? mObject->get(mClass.getAttributeKey<T>(name)) : missing; }

    const rdl2::SceneObject* binding(const char* name) const
    {
        if (!has(name)) return nullptr;
        const rdl2::Attribute& attribute = *mClass.getAttribute(name);
        return attribute.isBindable() ? mObject->getBinding(attribute) : nullptr;
    }

    /// A switch or amount that has to be off
    void requireOff(const char* name, const char* what) const
    {
        if (!has(name)) return;
        const auto* attribute = mClass.getAttribute(name);
        bool on = false;
        switch (attribute->getType()) {
        case rdl2::TYPE_BOOL: on = get<rdl2::Bool>(name, false); break;
        case rdl2::TYPE_INT: on = get<rdl2::Int>(name, 0) != 0; break;
        case rdl2::TYPE_FLOAT: on = get<rdl2::Float>(name, 0.f) != 0.f; break;
        case rdl2::TYPE_RGB: on = !isBlack(get<rdl2::Rgb>(name, sBlack)); break;
        case rdl2::TYPE_STRING: on = !get<rdl2::String>(name, "").empty(); break;
        case rdl2::TYPE_SCENE_OBJECT: on = get<rdl2::SceneObject*>(name, nullptr) != nullptr; break;
        default: break;
        }
        if (on) mScene.refuse(what);
    }

    void requireUnbound(const char* name) const
    {
        if (binding(name)) mScene.refuse(std::string("a map on ") + name);
    }

    native::Slot slot(const char* name, const Color& value, bool textured = true) const
    {
        const rdl2::SceneObject* map = binding(name);
        if (map && textured && !isBlack(value)) return mScene.mapSlot(map, value);
        return {toNative(value), -1};
    }

    native::Slot scalar(const char* name, float missing) const
    { return slot(name, Color(get<rdl2::Float>(name, missing))); }

    native::Slot color(const char* name, const Color& missing) const
    { return slot(name, get<rdl2::Rgb>(name, missing)); }

    static native::Slot constant(float value) { return {{value, value, value}, -1}; }

private:
    NativeScene& mScene;
    const rdl2::SceneObject* mObject;
    const rdl2::SceneClass& mClass;
};

#include "NativeToon.h"
#include "NativeToonMap.h"
#include "NativeGlitter.h"

namespace {

#include "NativeHairMaps.h"
#include "NativeHairMaterials.h"
#include "NativeHairReflection.h"
#include "NativeHairWrappers.h"

int
attributeChannels(int index)
{
    switch (shading::AttributeKey(index).getType()) {
    case rdl2::TYPE_INT:
    case rdl2::TYPE_FLOAT: return 1;
    case rdl2::TYPE_VEC2F: return 2;
    default: return 3;
    }
}

bool isColorCorrection(const std::string& type)
{
    return type == "ColorCorrectMap" || type == "ColorCorrectGammaMap" ||
           type == "ColorCorrectGainOffsetMap" || type == "ColorCorrectSaturationMap" ||
           type == "ColorCorrectContrastMap" || type == "ColorCorrectHueShiftMap" ||
           type == "ColorCorrectTMIMap" || type == "ClampMap";
}

#include "NativeMaterialXChannelTrials.inl"

native::MapOperation materialXOperation(const std::string& type)
{
    using namespace native;
    if (type.compare(0, 3, "ND_") != 0) return MAP_LEAF;
    const auto channel = materialXChannelOperation(type);
    if (channel != MAP_LEAF) return channel;
    const auto suffix = type.find('_', 3);
    if (suffix == std::string::npos) return MAP_LEAF;
    const auto variant = type.substr(suffix + 1);
    // Float inputs already broadcast. Vec2 operands carry a zero blue lane
    // and MAP_VECTOR2 trims the result of a three-to-two conversion.
    if (type.compare(0, suffix, "ND_convert") == 0 &&
        (variant == "float_color3" || variant == "float_vector2" || variant == "float_vector3" ||
         variant == "vector2_vector3" || variant == "vector2_color3" || variant == "vector3_vector2" ||
         variant == "vector3_color3" || variant == "color3_vector2" || variant == "color3_vector3"))
        return MAP_PASS;
    if (variant != "color3" && variant != "color3FA" && variant != "float" &&
        variant != "vector2" && variant != "vector3" && variant != "vector2FA" && variant != "vector3FA" &&
        variant != "color3_color3" && variant != "vector2_vector2" && variant != "vector3_vector3") return MAP_LEAF;
    const auto name = type.substr(3, suffix - 3);
    if (name == "texcoord") return MAP_MX_TEXCOORD;
    if (name == "ramplr") return MAP_MX_RAMPLR;
    if (name == "ramptb") return MAP_MX_RAMPTB;
    if (name == "ramp4") return MAP_MX_RAMP4;
    if (name == "splitlr") return MAP_MX_SPLITLR;
    if (name == "splittb") return MAP_MX_SPLITTB;
    if (name == "checkerboard") return MAP_MX_CHECKER;
    if (name == "constant") return MAP_MX_CONSTANT;
    if (name == "contrast") return MAP_MX_CONTRAST;
    if (name == "smoothstep") return MAP_MX_SMOOTHSTEP;
    if (name == "range" || name == "remap") return MAP_MX_REMAP;
    if (name == "ifequal") return MAP_MX_IFEQUAL;
    if (name == "ifgreater") return MAP_MX_IFGREATER;
    if (name == "ifgreatereq") return MAP_MX_IFGREATEREQ;
    if (name == "luminance") return MAP_MX_LUMA;
    if (name == "saturate") return MAP_MX_SATURATE;
    if (name == "mix") return MAP_MX_MIX;
    if (name == "plus") return MAP_MX_PLUS;
    if (name == "minus") return MAP_MX_MINUS;
    if (name == "difference") return MAP_MX_DIFFERENCE;
    if (name == "overlay") return MAP_MX_OVERLAY;
    if (name == "screen") return MAP_MX_SCREEN;
    if (name == "burn") return MAP_MX_BURN;
    if (name == "dodge") return MAP_MX_DODGE;
    if (name == "add") return MAP_ADD;
    if (name == "subtract" || name == "invert") return MAP_SUBTRACT;
    if (name == "multiply") return MAP_MULTIPLY;
    if (name == "divide") return MAP_DIVIDE;
    if (name == "power") return MAP_POWER;
    if (name == "min") return MAP_MINIMUM;
    if (name == "max") return MAP_MAXIMUM;
    if (name == "absval") return MAP_ABS;
    if (name == "floor") return MAP_FLOOR;
    if (name == "ceil") return MAP_CEIL;
    if (name == "modulo") return MAP_MODULO;
    if (name == "clamp") return MAP_MX_CLAMP;
    if (name == "sin") return MAP_SINE;
    if (name == "cos") return MAP_COSINE;
    if (name == "tan") return MAP_MX_TAN;
    if (name == "asin") return MAP_MX_ASIN;
    if (name == "acos") return MAP_MX_ACOS;
    if (name == "atan2") return MAP_MX_ATAN2;
    if (name == "sign") return MAP_MX_SIGN;
    if (name == "round") return MAP_ROUND;
    if (name == "sqrt") return MAP_MX_SQRT;
    if (name == "ln") return MAP_MX_LN;
    if (name == "exp") return MAP_MX_EXP;
    if (name == "safepower") return MAP_MX_SAFEPOWER;
    if (name == "normalize") return MAP_NORMALIZE;
    if (name == "magnitude") return MAP_LENGTH;
    if (name == "dotproduct") return MAP_DOT;
    if (name == "crossproduct") return MAP_CROSS;
    if (name == "distance") return MAP_MX_DISTANCE;
    if (name == "reflect") return MAP_MX_REFLECT;
    return MAP_LEAF;
}

void appendNoiseTable(std::vector<float>& curves, const noise::Perlin& perlin)
{
    const auto& table = *perlin.getIspcPerlin();
    for (int i = 0; i < native::kNoiseTableSize; ++i) {
        curves.insert(curves.end(), {float(table.mNoise->mPermutationTable[i]),
                                     table.mGradientsX[i], table.mGradientsY[i], table.mGradientsZ[i]});
    }
}

// Some fields carry selectors or table offsets instead of operands. Keep
// register allocation independent of those immediates, including primvar keys.
template <class Visit>
void mapOperands(native::MapInstruction& op, Visit visit)
{
    using namespace native;
    const auto optional = [&](int& v) { if (v >= 0) visit(v); };
    switch (op.operation) {
    case MAP_LEAF:
    case MAP_STATE: return;
    case MAP_HAIR_LENGTH: visit(op.lowerInput); visit(op.upperInput); visit(op.amountInput); break;
    case MAP_HAIR_COLUMN: visit(op.amountInput); return;
    case MAP_HAIR_CLAMP: visit(op.colorA); return;
    case MAP_HAIR_LAYER_RADIUS:
    case MAP_HAIR_LAYER_WEIGHT:
        visit(op.amountInput); visit(op.lowerInput); visit(op.upperInput);
        break;
    case MAP_HAIR_GRADE:
        visit(op.amountInput); visit(op.lowerInput); visit(op.upperInput); visit(op.gammaInput);
        break;
    case MAP_MONO_COLOR:
    case MAP_MX_EXTRACT:
    case MAP_MX_RGB_TO_HSV:
    case MAP_VECTOR_DISPLACEMENT: visit(op.colorA); return;
    case MAP_TOON_FEATURE: visit(op.lowerInput); visit(op.upperInput); break;
    case MAP_TOON_COLOR: visit(op.lowerInput); visit(op.amountInput); break;
    case MAP_TRIPLANAR:
        if (op.lowerInput == TRIPLANAR_EXPLICIT) {
            visit(op.colorA);
            visit(op.colorB);
        }
        return;
    case MAP_INSTANCE_OBJECT:
    case MAP_PRIMVAR:
    case MAP_PROJECTED_IMAGE:
    case MAP_RAMP: optional(op.amountInput); return;
    case MAP_NOISE_TRANSFORM:
        optional(op.amountInput);
        optional(op.noiseTransformDomainInput);
        visit(op.noiseScaleInput);
        break;
    case MAP_NOISE:
        if (op.lowerInput == NOISE_INPUT || op.lowerInput == NOISE_REFERENCE ||
            op.lowerInput == NOISE_TRANSFORMED || op.lowerInput == NOISE_TRANSFORMED_REFERENCE)
            visit(op.amountInput);
        if (op.upperInput >= 0) {
            visit(op.upperInput);
            optional(op.noiseEdgesInput);
            optional(op.noiseFractalInput);
        }
        if (op.flags & MAP_NOISE_DOMAIN) visit(op.noiseDomainInput);
        if (op.flags & MAP_NOISE_RGB) return;
        break;
    case MAP_DWA_MIX:
    case MAP_BLEND:
        optional(op.lowerInput);
        optional(op.upperInput);
        optional(op.amountInput);
        break;
    case MAP_MX_REMAP:
        visit(op.gammaInput);
        visit(op.amountInput);
        [[fallthrough]];
    case MAP_MX_IFEQUAL: case MAP_MX_IFGREATER: case MAP_MX_IFGREATEREQ:
        visit(op.lowerInput);
        visit(op.upperInput);
        break;
    case MAP_MX_RAMP4: case MAP_MX_CHECKER:
        visit(op.upperInput);
        [[fallthrough]];
    case MAP_MX_SPLITLR: case MAP_MX_SPLITTB:
        visit(op.lowerInput);
        [[fallthrough]];
    case MAP_MX_RAMPLR: case MAP_MX_RAMPTB:
    case MAP_CHECKER:
    case MAP_CHANNEL_COLOR:
    case MAP_PACK:
    case MAP_MX_COMBINE3:
    case MAP_MX_CLAMP:
    case MAP_MIX:
    case MAP_MX_CONTRAST:
    case MAP_MX_SMOOTHSTEP:
    case MAP_MX_SATURATE:
    case MAP_GAIN_OFFSET: optional(op.amountInput); break;
    case MAP_SWITCH_DISPLACEMENT:
    case MAP_MX_MIX: case MAP_MX_PLUS: case MAP_MX_MINUS: case MAP_MX_DIFFERENCE:
    case MAP_MX_OVERLAY: case MAP_MX_SCREEN: case MAP_MX_BURN: case MAP_MX_DODGE:
        visit(op.amountInput);
        break;
    default: break;
    }
    visit(op.colorA);
    visit(op.colorB);
}

template <class Append>
int inlineMaterialSlot(const std::vector<native::MapInstruction>& source, native::Slot slot, Append append)
{
    using namespace native;
    if (slot.texture >= -1) {
        MapInstruction leaf = {};
        leaf.input = slot;
        return append(leaf);
    }
    std::array<int, kMapRegisters> reg{};
    for (size_t i = size_t(-2 - slot.texture); i < source.size(); ++i) {
        MapInstruction op = source[i];
        const uint dest = op.flags >> kMapDestinationShift;
        const bool end = op.flags & MAP_END;
        op.flags &= ((1u << kMapDestinationShift) - 1u) & ~MAP_END;
        mapOperands(op, [&](int& v) { v = reg[v]; });
        const int next = append(op);
        if (next < 0) return -1;
        if (end) {
            if (slot.value.x == 1.f && slot.value.y == 1.f && slot.value.z == 1.f) return next;
            MapInstruction scale = {};
            scale.input = {slot.value, -1};
            scale.operation = MAP_PASS;
            scale.colorA = scale.colorB = next;
            return append(scale);
        }
        reg[dest] = next;
    }
    return -1;
}

// Source operands are read before the destination is written, so a last
// use in this instruction may donate its register to this result.
bool allocateMapRegisters(std::vector<native::MapInstruction>& program)
{
    using namespace native;
    std::array<int, kMapInstructions> last{}, reg{};
    const int count = int(program.size());
    for (int i = 0; i < count; ++i) {
        last[i] = i;
        bool valid = true;
        mapOperands(program[i], [&](int src) {
            if (src < 0 || src >= i) valid = false;
            else last[src] = i;
        });
        if (!valid) return false;
    }
    std::array<int, kMapRegisters> until{};
    for (int i = 0; i + 1 < count; ++i) {
        int dest = 0;
        while (dest < kMapRegisters && until[dest] > i) ++dest;
        if (dest == kMapRegisters) return false;
        until[dest] = last[i];
        reg[i] = dest;
    }
    // Leave the original program intact on failure for the scheduling pass.
    for (int i = 0; i < count; ++i) {
        mapOperands(program[i], [&](int& src) { src = reg[src]; });
        program[i].flags |= uint32_t(reg[i]) << kMapDestinationShift;
    }
    return true;
}

// A right-heavy expression can leave a row of constants live. Only when
// allocation fails, visit deeper subgraphs first. Remap the references
// without swapping operands, including noncommutative operations.
bool scheduleMap(std::vector<native::MapInstruction>& program)
{
    using namespace native;
    std::array<int, kMapInstructions> depth{}, index{};
    index.fill(-1);
    for (int i = 0; i < int(program.size()); ++i) {
        bool valid = true;
        mapOperands(program[i], [&](int src) {
            if (src < 0 || src >= i) valid = false;
            else depth[i] = std::max(depth[i], depth[src] + 1);
        });
        if (!valid) return false;
    }
    std::vector<MapInstruction> ordered;
    ordered.reserve(program.size());
    const auto emit = [&](auto& self, int i) -> void {
        if (index[i] >= 0) return;
        MapInstruction op = program[i];
        std::array<int, 6> inputs{};
        int n = 0;
        mapOperands(op, [&](int src) { inputs[n++] = src; });
        std::sort(inputs.begin(), inputs.begin() + n, [&](int a, int b) { return depth[a] > depth[b]; });
        for (int j = 0; j < n; ++j) self(self, inputs[j]);
        mapOperands(op, [&](int& src) { src = index[src]; });
        index[i] = int(ordered.size());
        ordered.push_back(op);
    };
    emit(emit, int(program.size()) - 1);
    program.swap(ordered);
    return allocateMapRegisters(program);
}

} // namespace

native::Slot
NativeScene::mapSlot(const rdl2::SceneObject* map, const Color& value)
{
    const std::string& type = map->getSceneClass().getName();
    MaterialReader read(*this, map);
    if (type == "ConstantScalarMap") return {toNative(value * read.get<rdl2::Float>("scalar_value", 1.f)), -1};
    if (type == "ConstantColorMap") return {toNative(value * read.get<rdl2::Rgb>("color_value", sWhite)), -1};
    const bool projected = type == "ImageMap" && read.get<rdl2::Int>("texture_coordinates", 0) != 0;
    const bool displacement = type == "NormalDisplacement" || type == "VectorDisplacement" ||
                              type == "CombineDisplacement" || type == "SwitchDisplacement";
    const bool instanceObject = type == "TransformSpaceMap" && nativeMapTrial("MOONRAY_NATIVE_TRIAL_INSTANCE_OBJECT");
    if (!projected && !displacement && !instanceObject && !isTrialSwitchMap(type) && !isTrialChannelMap(type) &&
        !isCandidateHairMap(type) && type != "AttributeMap" && type != "CheckerboardMap" && type != "NoiseMap_v2" && type != "RampMap" &&
        type != "MultiChannelToFloatMap" && type != "ToonMap" && type != "BlendMap" && type != "OpMap" && type != "ProjectTriplanarMap_v2" && !isColorCorrection(type) &&
        materialXOperation(type) == native::MAP_LEAF) return {toNative(value), addTexture(map, false)};

    const auto known = mMapPrograms.find(map);
    if (known != mMapPrograms.end()) return {toNative(value), known->second};

    std::vector<native::MapInstruction> program;
    program.reserve(native::kMapRegisters);
    if (addMapInstruction(map, sWhite, 0, program) < 0) return {toNative(value), -1};

    if (!allocateMapRegisters(program) && !scheduleMap(program)) {
        refuse("invalid map operands or more than 16 live values");
        return {toNative(value), -1};
    }
    program.back().flags |= native::MAP_END;
    const int reference = -2 - int(mMapInstructions.size());
    mMapInstructions.insert(mMapInstructions.end(), program.begin(), program.end());
    mMapPrograms.emplace(map, reference);
    return {toNative(value), reference};
}

int
NativeScene::appendMapInstruction(std::vector<native::MapInstruction>& program, native::MapInstruction op)
{
    if (program.size() == native::kMapInstructions) {
        refuse("a map graph exceeds native limits");
        return -1;
    }
    const int index = program.size();
    program.push_back(op);
    return index;
}

int
NativeScene::addMapOperand(const MaterialReader& read, const char* name, unsigned depth,
                          std::vector<native::MapInstruction>& program)
{
    // EvalAttribute multiplies a Vec2 binding by the authored factor but a
    // Vec3 binding replaces it. The unused blue component of Vec2 is zero.
    if (read.attributeType(name) == rdl2::TYPE_VEC2F) {
        const auto v = read.get<rdl2::Vec2f>(name, Vec2f(0.f));
        return addMapInstruction(read.binding(name), Color(v.x, v.y, 0.f), depth, program);
    }
    if (read.attributeType(name) == rdl2::TYPE_VEC3F) {
        const auto* binding = read.binding(name);
        const auto v = read.get<rdl2::Vec3f>(name, Vec3f(0.f));
        return addMapInstruction(binding, binding ? sWhite : Color(v.x, v.y, v.z), depth, program);
    }
    if (!read.isScalar(name)) {
        return addMapInstruction(read.binding(name), read.get<rdl2::Rgb>(name, sBlack), depth, program);
    }
    const float factor = read.get<rdl2::Float>(name, 0.f);
    const auto* binding = isZero(factor) ? nullptr : read.binding(name);
    const int index = addMapInstruction(binding, Color(factor), depth, program);
    if (binding && index >= 0) program[index].flags |= native::MAP_AVERAGE;
    return index;
}

int
NativeScene::addMapInstruction(const rdl2::SceneObject* map, const Color& value,
                               unsigned depth, std::vector<native::MapInstruction>& program)
{
    // The depth limit also bounds cycles before any of their instructions are emitted.
    constexpr unsigned maxDepth = 64;
    if (depth >= maxDepth || program.size() == native::kMapInstructions) {
        refuse("a map graph exceeds native limits");
        return -1;
    }

    native::MapInstruction op = {};
    op.input = {toNative(value), -1};
    if (map && !isBlack(value)) {
        const std::string& type = map->getSceneClass().getName();
        if (type == "ToonMap") {
            refuse(type); // Phase 1 gate pending CPU comparisons.
            const MaterialReader read(*this, map);
            return addNativeToonMap(read, op, [&](const char* name) {
                return addMapOperand(read, name, depth + 1, program);
            }, [&](native::MapInstruction instruction) { return appendMapInstruction(program, instruction); });
        }
        if (isCandidateHairMap(type)) {
            const MaterialReader read(*this, map);
            if (!prepareHairMap(read, type, value, op,
                    [&](const char* name) { return addMapOperand(read, name, depth + 1, program); },
                    [&](native::MapInstruction input) { return appendMapInstruction(program, input); })) return -1;
        } else if (type == "SwitchDisplacement") {
            MaterialReader d(*this, map);
            const auto child = [&](int slot) {
                const std::string name = "displacement" + std::to_string(slot);
                return d.get<rdl2::SceneObject*>(name.c_str(), nullptr);
            };
            if (!d.binding("choice")) {
                const float choice = d.get<rdl2::Float>("choice", 0.f);
                if (!(choice >= 0.f && choice < 4294967296.f)) {
                    refuse("invalid displacement selection");
                    return -1;
                }
                const auto* selected = child(uint32_t(choice) % 64);
                return addMapInstruction(selected, selected ? value : sBlack, depth + 1, program);
            }
            // Mesh autobump calls scalar displace. Keep the selector live
            // while evaluating only connected inputs of a varying switch.
            op.operation = native::MAP_SWITCH_DISPLACEMENT;
            op.input.value = toNative(sWhite);
            op.amountInput = addMapOperand(d, "choice", depth + 1, program);
            if (op.amountInput < 0) return -1;
            int result = addMapInstruction(nullptr, sBlack, depth + 1, program);
            for (int i = 0; i < 64 && result >= 0; ++i) {
                const auto* input = child(i);
                if (!input) continue;
                op.lowerInput = i;
                op.colorA = addMapInstruction(input, value, depth + 1, program);
                if (op.colorA < 0) return -1;
                op.colorB = result;
                result = appendMapInstruction(program, op);
            }
            return result;
        } else if (type == "NormalDisplacement") {
            MaterialReader d(*this, map);
            op.operation = native::MAP_NORMAL_DISPLACEMENT;
            op.colorA = addMapOperand(d, "height", depth + 1, program);
            op.colorB = addMapOperand(d, "height_multiplier", depth + 1, program);
            if (op.colorA < 0 || op.colorB < 0) return -1;
            if (d.binding("height")) {
                op.amount = d.get<rdl2::Float>("height", 1.f) * d.get<rdl2::Float>("zero_value", 0.f);
            }
        } else if (type == "VectorDisplacement") {
            MaterialReader d(*this, map);
            op.operation = native::MAP_VECTOR_DISPLACEMENT;
            op.colorA = addMapOperand(d, "vector", depth + 1, program);
            if (op.colorA < 0) return -1;
            op.amount = d.get<rdl2::Float>("factor", 1.f);
            op.lowerInput = d.get<rdl2::Int>("source_space", 0) ? 2 : d.get<rdl2::Int>("tangent_space_style", 0);
        } else if (type == "CombineDisplacement") {
            MaterialReader d(*this, map);
            op.operation = native::MAP_COMBINE_DISPLACEMENT;
            op.lowerInput = d.get<rdl2::Int>("operation", 0);
            const auto child = [&](const char* name, const char* scale) {
                const auto* input = d.get<rdl2::SceneObject*>(name, nullptr);
                return addMapInstruction(input, input ? Color(d.get<rdl2::Float>(scale, 1.f)) : sBlack,
                                         depth + 1, program);
            };
            op.colorA = child("input_1", "scale_1");
            if (op.colorA < 0) return -1;
            op.colorB = child("input_2", "scale_2");
            if (op.colorB < 0) return -1;
        } else if (type == "MultiChannelToFloatMap") {
            MaterialReader read(*this, map);
            op.operation = native::MAP_MULTI_CHANNEL;
            op.lowerInput = read.get<rdl2::Int>("mode", 0);
            op.colorA = addMapOperand(read, "input", depth + 1, program);
            op.colorB = addMapOperand(read, "tolerance", depth + 1, program);
            if (op.colorA < 0 || op.colorB < 0) return -1;
        } else if (type == "AttributeMap") {
            MaterialReader read(*this, map);
            const int field = read.get<rdl2::Int>("map_type", 0);
            if (field == 9) {
                return addMapInstruction(read.binding("color"), value * read.get<rdl2::Rgb>("color", sWhite),
                                         depth + 1, program);
            }
            if (field == 0 || (field >= 12 && field <= 19)) {
                using Standard = shading::StandardAttributes;
                const auto name = read.get<rdl2::String>("primitive_attribute_name", "Cd");
                const int typeIndex = read.get<rdl2::Int>("primitive_attribute_type", 3);
                op.operation = native::MAP_PRIMVAR;
                switch (field) {
                case 12: op.colorA = shading::TypedAttributeKey<Vec3f>("surface_P").getIndex(); break;
                case 13: op.colorA = shading::TypedAttributeKey<Vec3f>("surface_N").getIndex(); break;
                case 14: op.colorA = Standard::sSurfaceST.getIndex(); break;
                case 15: op.colorA = Standard::sClosestSurfaceST.getIndex(); break;
                case 16: op.colorA = Standard::sId.getIndex(); break;
                case 17: op.colorA = Standard::sVelocity.getIndex(); break;
                case 18: op.colorA = Standard::sAcceleration.getIndex(); break;
                case 19: op.colorA = Standard::sMotion.getIndex(); break;
                default:
                    switch (typeIndex) {
                    case 0: op.colorA = shading::TypedAttributeKey<float>(name).getIndex(); break;
                    case 1: op.colorA = shading::TypedAttributeKey<Vec2f>(name).getIndex(); break;
                    case 2: op.colorA = shading::TypedAttributeKey<Vec3f>(name).getIndex(); break;
                    case 3: op.colorA = shading::TypedAttributeKey<Color>(name).getIndex(); break;
                    case 4: op.colorA = shading::TypedAttributeKey<int>(name).getIndex(); break;
                    default: refuse("unsupported primitive attribute type"); return -1;
                    }
                }
                op.colorB = attributeChannels(op.colorA);
                op.amountInput = addMapOperand(read, "default_value", depth + 1, program);
                if (op.amountInput < 0) return -1;
            } else {
                if ((field < 1 || field > 8) && field != 20) {
                    refuse("an unsupported AttributeMap field");
                    return -1;
                }
                op.operation = native::MAP_STATE;
                op.amountInput = field;
            }
        } else if (type == "CheckerboardMap") {
            MaterialReader read(*this, map);
            op.operation = native::MAP_CHECKER;
            op.thresholdMin = read.get<rdl2::Int>("num_u_tiles", 8);
            op.thresholdMax = read.get<rdl2::Int>("num_v_tiles", 8);
            op.colorA = addMapInstruction(nullptr, read.get<rdl2::Rgb>("color_A", sBlack), depth + 1, program);
            op.colorB = addMapInstruction(nullptr, read.get<rdl2::Rgb>("color_B", sWhite), depth + 1, program);
            if (op.colorA < 0 || op.colorB < 0) return -1;
            op.amountInput = -1;
            if (read.get<rdl2::Int>("texture_coordinates", 0) == 1) {
                const auto* coords = read.binding("input_texture_coordinates");
                const auto v = read.get<rdl2::Vec3f>("input_texture_coordinates", Vec3f(0.f));
                op.amountInput = addMapInstruction(coords, coords ? sWhite : Color(v.x, v.y, v.z), depth + 1, program);
                if (op.amountInput < 0) return -1;
            }
        } else if (type == "RampMap") {
            using namespace native;
            MaterialReader read(*this, map);
            const auto unsupported = [&](const char* what) {
                refuse(std::string("RampMap with ") + what);
                return -1;
            };
            const int shape = read.get<rdl2::Int>("ramp_type", RAMP_V);
            const int coordinates = read.get<rdl2::Int>("texture_coordinates", 0);
            const int shadingSpace = read.get<rdl2::Int>("space", RAMP_RENDER);
            const int space = coordinates == 1 ? RAMP_EXPLICIT : shadingSpace;
            const bool reference = coordinates == 0 && space == RAMP_REFERENCE &&
                                   nativeMapTrial("MOONRAY_NATIVE_TRIAL_RAMP_REFERENCE");
            const int wrap = read.get<rdl2::Int>("wrap_type", 0);
            const int colorSpace = read.get<rdl2::Int>("color_space", 0);
            if (colorSpace != ispc::COLOR_RAMP_CONTROL_SPACE_RGB &&
                (!nativeMapTrial("MOONRAY_NATIVE_TRIAL_RAMP") || colorSpace < 0 ||
                 colorSpace >= ispc::COLOR_RAMP_CONTROL_SPACE_TOTAL)) return unsupported("non-RGB interpolation");
            if (shape < RAMP_V || shape > RAMP_INPUT || wrap < 0 || wrap > 1) {
                return unsupported("an invalid shape or wrap type");
            }
            if (shape != RAMP_INPUT && coordinates != 1 && !reference &&
                (coordinates != 0 || (shadingSpace != RAMP_RENDER && shadingSpace != RAMP_TEXTURE))) {
                return unsupported("unsupported coordinates");
            }
            const auto positions = read.get<rdl2::FloatVector>("positions", {});
            const auto colors = read.get<rdl2::RgbVector>("colors", {});
            const auto modes = read.get<rdl2::IntVector>("interpolations", {});
            const size_t count = positions.size();
            if ((count == 0 || count > ispc::RAMP_MAX_POINTS) &&
                (!nativeMapTrial("MOONRAY_NATIVE_TRIAL_RAMP") || count > kRampMapCpuPointLimit))
                return unsupported("invalid point arrays or more than ten points");
            if (count != colors.size() || count != modes.size() ||
                (shape == RAMP_FOUR_CORNER && count != 4)) {
                return unsupported("invalid point arrays or more than ten points");
            }
            ispc::RampInterpolatorMode interpolators[ispc::RAMP_MAX_POINTS];
            for (size_t i = 0; i < count; ++i) {
                const Color c = colors[i];
                if (!std::isfinite(positions[i]) || !std::isfinite(c.r) ||
                    !std::isfinite(c.g) || !std::isfinite(c.b) ||
                    modes[i] < RAMP_STEP || modes[i] > RAMP_MONOTONE_CUBIC) {
                    return unsupported("invalid ramp points");
                }
                if (i < ispc::RAMP_MAX_POINTS)
                    interpolators[i] = static_cast<ispc::RampInterpolatorMode>(modes[i]);
            }
            shading::ColorRampControl ramp;
            ramp.init(std::min(count, size_t(ispc::RAMP_MAX_POINTS)), positions.data(), colors.data(), interpolators,
                      static_cast<ispc::ColorRampControlSpace>(colorSpace), false);
            const auto& points = *ramp.asIspc();
            if (count <= 1) {
                op.input.value = toNative(value * ramp.eval2D(Vec2f(0.f),
                    static_cast<ispc::RampInterpolator2DType>(shape), 0.f));
                return appendMapInstruction(program, op);
            }
            const auto repeat = read.get<rdl2::Vec2f>("uv_repeat", Vec2f(1.f));
            const auto wave = read.get<rdl2::Vec2f>("uv_wave", Vec2f(0.f));
            if (shape != RAMP_INPUT &&
                (!std::isfinite(repeat.x) || !std::isfinite(repeat.y) ||
                 !std::isfinite(wave.x) || !std::isfinite(wave.y))) {
                return unsupported("nonfinite repeat or wave values");
            }
            op.operation = MAP_RAMP;
            op.colorA = shape;
            op.colorB = points.mNumEntries;
            op.upperInput = points.mColorSpace;
            op.lowerInput = space;
            op.amountInput = -1;
            if (shape == RAMP_INPUT) {
                op.amount = read.get<rdl2::Float>("input", 1.f);
                const auto* binding = isZero(op.amount) ? nullptr : read.binding("input");
                if (binding) {
                    op.amountInput = addMapInstruction(binding, sWhite, depth + 1, program);
                    if (op.amountInput < 0) return -1;
                }
            } else if (reference) {
                op.lowerInput = RAMP_EXPLICIT;
                op.amountInput = addMapReferencePosition(program, sBlack);
                if (op.amountInput < 0) return -1;
            } else if (space == RAMP_EXPLICIT) {
                const auto* coords = read.binding("input_texture_coordinates");
                const auto v = read.get<rdl2::Vec3f>("input_texture_coordinates", Vec3f(0.f));
                op.amountInput = addMapInstruction(coords, coords ? sWhite : Color(v.x, v.y, v.z), depth + 1, program);
                if (op.amountInput < 0) return -1;
            }
            op.input.texture = mCurves.size();
            mCurves.insert(mCurves.end(), {repeat.x, repeat.y, wave.x, wave.y, float(wrap)});
            for (int i = 0; i < points.mNumEntries; ++i) {
                const auto& c = points.mOutputs[i];
                const auto& slope = points.mSlopes[i];
                mCurves.insert(mCurves.end(), {points.mInputs[i], c.r, c.g, c.b,
                    float(points.mInterpolators[i]), slope.r, slope.g, slope.b});
            }
        } else if (type == "NoiseMap_v2") {
            MaterialReader read(*this, map);
            const int space = read.get<rdl2::Int>("space", 4);
            const auto unsupported = [&](const char* what) {
                refuse(std::string("NoiseMap_v2 with ") + what);
                return -1;
            };
            const bool reference = space == native::NOISE_REFERENCE &&
                                   nativeMapTrial("MOONRAY_NATIVE_TRIAL_NOISE_REFERENCE");
            if (!reference && space != native::NOISE_RENDER && space != native::NOISE_TEXTURE &&
                space != native::NOISE_INPUT) {
                return unsupported("unsupported coordinates");
            }
            if (read.get<rdl2::Int>("noise_type", 0) || read.get<rdl2::Bool>("use_4D_noise", false)) {
                return unsupported("a noise type other than classic 3D Perlin");
            }
            const bool trial = nativeMapTrial("MOONRAY_NATIVE_TRIAL_NOISE_REMAP");
            const bool domainTrial = nativeMapTrial("MOONRAY_NATIVE_TRIAL_NOISE_DOMAIN");
            const bool domain = domainTrial && (read.binding("frequency_multiplier") || read.binding("distortion"));
            const bool transformed = read.binding("translation") || read.binding("rotation") || read.binding("scale");
            if (transformed && !nativeMapTrial("MOONRAY_NATIVE_TRIAL_NOISE_TRANSFORM")) {
                for (const char* name : {"translation", "rotation", "scale"})
                    if (read.binding(name)) return unsupported(name);
            }
            if (!domainTrial && read.binding("frequency_multiplier")) return unsupported("frequency_multiplier");
            const bool boundLevel = read.binding("max_level");
            if (boundLevel && (!nativeMapTrial("MOONRAY_NATIVE_TRIAL_NOISE_MAX_LEVEL") || !qualifyNoiseLevelBinding(read)))
                return unsupported("max_level");
            const bool fractal = read.binding("lacunarity") || read.binding("persistence");
            if (fractal && !nativeMapTrial("MOONRAY_NATIVE_TRIAL_NOISE_FRACTAL"))
                return unsupported(read.binding("lacunarity") ? "lacunarity" : "persistence");
            if (!domainTrial && read.binding("distortion")) return unsupported("distortion");
            const bool remapBindings = read.binding("amplitude") || read.binding("bias") || read.binding("gain");
            if (!trial && remapBindings) {
                for (const char* name : {"amplitude", "bias", "gain"})
                    if (read.binding(name)) return unsupported(name);
            }

            const float distortion = read.get<rdl2::Float>("distortion", 0.f);
            if (!isZero(distortion) && read.get<rdl2::Int>("distortion_noise_type", 0)) {
                return unsupported("non-Perlin distortion");
            }
            const bool rgb = read.get<rdl2::Bool>("color", false);
            const int seed = read.get<rdl2::Int>("seed", 0);
            const int rotationOrder = read.get<rdl2::Int>("rotation_order", 0);
            const int transformOrder = read.get<rdl2::Int>("transformation_order", 4);
            if ((rgb && seed > std::numeric_limits<int>::max() - 3) ||
                rotationOrder < 0 || rotationOrder > 5 || transformOrder < 0 || transformOrder > 5) {
                return unsupported("invalid seed or transform order");
            }
            const float level = read.get<rdl2::Float>("max_level", 1.f);
            if (!std::isfinite(level) || level > native::kNoiseMaxLevels) {
                return unsupported("an octave count above the native limit");
            }
            const bool smooth = read.get<rdl2::Bool>("use_smoothstep", false);
            const auto edges = read.get<rdl2::Vec2f>("smoothstep", Vec2f(0.f, 1.f));
            const bool remapEdges = smooth && (read.binding("smoothstep") || edges.y - edges.x < 1e-6f);
            if (smooth && (!std::isfinite(edges.x) || !std::isfinite(edges.y) || (!trial && remapEdges)))
                return unsupported("bound or near-coincident smoothstep edges");
            op.operation = native::MAP_NOISE;
            op.lowerInput = space;
            op.upperInput = -1;
            const float amplitude = read.get<rdl2::Float>("amplitude", 1.f);
            op.amount = amplitude;
            op.thresholdMin = edges.x;
            op.thresholdMax = edges.y;
            if (smooth) op.flags |= native::MAP_NOISE_SMOOTH;
            if (read.get<rdl2::Bool>("invert", false)) op.flags |= native::MAP_NOISE_INVERT;
            if (reference) {
                op.amountInput = addMapReferencePosition(program, Color(pos_inf));
                if (op.amountInput < 0) return -1;
            } else if (space == native::NOISE_INPUT) {
                const auto* coords = read.binding("input_texture_coordinates");
                const auto v = read.get<rdl2::Vec3f>("input_texture_coordinates", Vec3f(0.f));
                op.amountInput = addMapInstruction(coords, coords ? sWhite : Color(v.x, v.y, v.z), depth + 1, program);
                if (op.amountInput < 0) return -1;
            }
            if (rgb) {
                op.flags |= native::MAP_NOISE_RGB;
            } else {
                op.colorA = addMapOperand(read, "color_A", depth + 1, program);
                op.colorB = addMapOperand(read, "color_B", depth + 1, program);
                if (op.colorA < 0 || op.colorB < 0) return -1;
            }
            if (remapBindings || remapEdges || domain || fractal || boundLevel) {
                if (!addNoiseRemap(read, depth + 1, program, op)) return -1;
            }
            if (domain && !addNoiseDomain(read, depth + 1, program, op)) return -1;
            if ((fractal || boundLevel) && !addNoiseFractal(read, depth + 1, program, op)) return -1;
            if (transformed && !addNoiseTransform(read, depth + 1, program, op, transformOrder, rotationOrder))
                return -1;
            if (program.size() == native::kMapInstructions) {
                return unsupported("a map graph above the native limit");
            }

            const noise::Perlin perlin(seed, native::kNoiseTableSize);
            const auto xform = perlin.orderedCompose(
                read.get<rdl2::Vec3f>("translation", Vec3f(0.f)),
                read.get<rdl2::Vec3f>("rotation", Vec3f(0.f)) * sPi / 180.f,
                read.get<rdl2::Vec3f>("scale", Vec3f(1.f)), transformOrder, rotationOrder);
            const auto x = transformVector(xform, Vec3f(1.f, 0.f, 0.f));
            const auto y = transformVector(xform, Vec3f(0.f, 1.f, 0.f));
            const auto z = transformVector(xform, Vec3f(0.f, 0.f, 1.f));
            const std::array settings{
                x.x, x.y, x.z, y.x, y.y, y.z, z.x, z.y, z.z, xform.p.x, xform.p.y, xform.p.z,
                read.get<rdl2::Float>("frequency_multiplier", 1.f), level,
                read.get<rdl2::Float>("persistence", .5f), read.get<rdl2::Float>("lacunarity", 2.f),
                isZero(distortion) ? 0.f : distortion, read.get<rdl2::Float>("bias", .5f),
                read.get<rdl2::Float>("gain", .5f)
            };
            static_assert(settings.size() == native::NOISE_FIRST_TABLE);
            if (!std::isfinite(amplitude) ||
                !std::all_of(settings.begin(), settings.end(), [](float v) { return std::isfinite(v); })) {
                return unsupported("non-finite controls");
            }
            op.input.texture = mCurves.size();
            mCurves.insert(mCurves.end(), settings.begin(), settings.end());
            appendNoiseTable(mCurves, perlin);
            if (rgb) {
                appendNoiseTable(mCurves, noise::Perlin(seed + 2, native::kNoiseTableSize));
                appendNoiseTable(mCurves, noise::Perlin(seed + 3, native::kNoiseTableSize));
            }
            if (reference) appendNoiseReferenceFallback(map);
        } else if (type == "BlendMap") {
            MaterialReader read(*this, map);
            op.lowerInput = op.upperInput = -1;
            if (read.binding("threshold_min")) {
                op.lowerInput = addMapOperand(read, "threshold_min", depth + 1, program);
                if (op.lowerInput < 0) return -1;
            }
            if (read.binding("threshold_max")) {
                op.upperInput = addMapOperand(read, "threshold_max", depth + 1, program);
                if (op.upperInput < 0) return -1;
            }
            const int blendType = read.get<rdl2::Int>("blend_type", 0);
            op.amount = read.get<rdl2::Float>("blend_amount", .5f);
            op.thresholdMin = read.get<rdl2::Float>("threshold_min", 0.f);
            op.thresholdMax = read.get<rdl2::Float>("threshold_max", 1.f);
            if (blendType < 0 || blendType > 1 || !std::isfinite(op.amount) ||
                !std::isfinite(op.thresholdMin) || !std::isfinite(op.thresholdMax) ||
                op.thresholdMax < op.thresholdMin) {
                refuse("invalid blend map settings");
                return -1;
            }
            op.operation = native::MAP_BLEND;
            if (blendType == 1) op.flags |= native::MAP_CUBIC;
            op.amountInput = -1;
            if (const auto* amountMap = read.binding("blend_amount"); amountMap && !isZero(op.amount)) {
                op.amountInput = addMapInstruction(amountMap, sWhite, depth + 1, program);
                if (op.amountInput < 0) return -1;
            }
            op.colorA = addMapInstruction(read.binding("color_A"), read.get<rdl2::Rgb>("color_A", sWhite),
                                          depth + 1, program);
            if (op.colorA < 0) return -1;
            op.colorB = addMapInstruction(read.binding("color_B"), read.get<rdl2::Rgb>("color_B", sWhite),
                                          depth + 1, program);
            if (op.colorB < 0) return -1;
        } else if (isColorCorrection(type)) {
            return addColorCorrection(MaterialReader(*this, map), type, value, depth + 1, program);
        } else if (type == "OpMap") {
            using namespace native;
            MaterialReader read(*this, map);
            // These are OpMap's published operation numbers.
            constexpr MapOperation operations[] = {
                MAP_ADD, MAP_SUBTRACT, MAP_MULTIPLY, MAP_OP_DIVIDE, MAP_MAXIMUM, MAP_MINIMUM,
                MAP_OP_POWER, MAP_CROSS, MAP_DOT, MAP_SUBTRACT, MAP_NORMALIZE, MAP_PASS, MAP_PASS,
                MAP_OVERLAY, MAP_SCREEN, MAP_ABS, MAP_CEIL, MAP_FLOOR, MAP_OP_MODULO, MAP_FRACTION,
                MAP_LENGTH, MAP_SINE, MAP_COSINE, MAP_ROUND, MAP_ACOS,
                MAP_LT, MAP_LE, MAP_GT, MAP_GE, MAP_EQ,
                MAP_NE, MAP_AND, MAP_OR, MAP_NOT, MAP_XOR,
                MAP_SHL, MAP_SHR, MAP_BIT_AND, MAP_BIT_OR, MAP_VECTOR_EQ,
                MAP_VECTOR_NE
            };
            const int operation = read.get<rdl2::Int>("operation", 0);
            if (operation < 0 || operation >= int(sizeof(operations) / sizeof(*operations)) ||
                operations[operation] == MAP_LEAF) {
                refuse("an unsupported OpMap operation");
                return -1;
            }
            const auto operand = [&](const char* name, const char* factorName) {
                const int color = addMapOperand(read, name, depth + 1, program);
                if (color < 0) return -1;
                if (!read.binding(factorName) && read.get<rdl2::Float>(factorName, 1.f) == 1.f) return color;
                const int factor = addMapOperand(read, factorName, depth + 1, program);
                if (factor < 0) return -1;
                MapInstruction scale = {};
                scale.input = {toNative(sWhite), -1};
                scale.operation = MAP_MULTIPLY;
                scale.colorA = color;
                scale.colorB = factor;
                return appendMapInstruction(program, scale);
            };
            op.operation = operations[operation];
            if (operation != 12) op.colorA = operand("op1", "op1_factor");
            else op.colorA = operand("op2", "op2_factor");
            if (op.colorA < 0) return -1;
            if (operation == 29 || operation == 30 || operation >= 39) {
                op.amount = read.get<rdl2::Float>("tolerance", .001f);
            }
            if (operation <= 8 || operation == 13 || operation == 14 || operation == 18 ||
                (operation >= 25 && operation != 33)) {
                op.colorB = operand("op2", "op2_factor");
                if (op.colorB < 0) return -1;
            } else if (operation == 9) {
                op.colorB = op.colorA;
                op.colorA = addMapInstruction(nullptr, sWhite, depth + 1, program);
                if (op.colorA < 0) return -1;
            }
            if (read.get<rdl2::Bool>("clamp", false)) op.flags |= MAP_UNIT_CLAMP;
        } else if (const auto operation = materialXOperation(type); operation != native::MAP_LEAF) {
            using namespace native;
            MaterialReader read(*this, map);
            if (isMaterialXChannelOperation(operation))
                return addMaterialXChannel(map, operation, op, depth, program);
            const bool invert = type.compare(0, 10, "ND_invert_") == 0;
            const bool unary = read.has("in");
            const bool vector2 = type.find("_vector2") != std::string::npos;
            if (vector2 && operation != MAP_DOT && operation != MAP_LENGTH && operation != MAP_MX_DISTANCE)
                op.flags |= MAP_VECTOR2;
            const bool composite = operation >= MAP_MX_MIX && operation <= MAP_MX_DODGE;
            const bool disabled = operation != MAP_MX_DISTANCE &&
                (read.get<rdl2::Bool>("disable", false) || std::getenv("DISABLE_MATERIALX_STUBS"));
            if (operation == MAP_MX_TEXCOORD) {
                if (disabled) return addMapInstruction(nullptr, sBlack, depth + 1, program);
                const int index = read.get<rdl2::Int>("index", 0);
                const std::string suffix = index > 0 ? std::to_string(index) : "";
                MapInstruction coord = {};
                coord.operation = MAP_STATE;
                coord.amountInput = 2;
                coord.input = {toNative(sWhite), -1};
                int previous = appendMapInstruction(program, coord);
                for (const char* base : {"uv", "st"}) {
                    if (previous < 0) return -1;
                    coord.operation = MAP_PRIMVAR;
                    coord.amountInput = previous;
                    const std::string name = base + suffix;
                    coord.colorA = vector2 ? shading::TypedAttributeKey<Vec2f>(name).getIndex()
                                           : shading::TypedAttributeKey<Vec3f>(name).getIndex();
                    coord.colorB = vector2 ? 2 : 3;
                    if (base[0] == 's') coord.input.value = toNative(vector2 ? value * Color(1.f, -1.f, 0.f) : value);
                    previous = appendMapInstruction(program, coord);
                }
                return previous;
            }
            if (operation >= MAP_MX_RAMPLR && operation <= MAP_MX_CHECKER) {
                if (disabled && operation != MAP_MX_CHECKER)
                    return addMapInstruction(nullptr, sBlack, depth + 1, program);
                op.operation = operation;
                const auto input = [&](const char* name) { return addMapOperand(read, name, depth + 1, program); };
                const auto st = read.get<rdl2::Vec2f>("texcoord", Vec2f(0.f));
                op.amountInput = -1;
                if (read.binding("texcoord") || st != Vec2f(0.f)) {
                    op.amountInput = input("texcoord");
                    if (op.amountInput < 0) return -1;
                }
                const bool vertical = operation == MAP_MX_RAMPTB || operation == MAP_MX_SPLITTB;
                const bool checker = operation == MAP_MX_CHECKER, four = operation == MAP_MX_RAMP4;
                op.colorA = input(checker ? "color1" : four ? "valuetl" : vertical ? "valuet" : "valuel");
                op.colorB = input(checker ? "color2" : four ? "valuetr" : vertical ? "valueb" : "valuer");
                if (op.colorA < 0 || op.colorB < 0) return -1;
                if (four || checker) {
                    op.lowerInput = input(four ? "valuebl" : "uvtiling");
                    op.upperInput = input(four ? "valuebr" : "uvoffset");
                    if (op.lowerInput < 0 || op.upperInput < 0) return -1;
                } else if (operation == MAP_MX_SPLITLR || operation == MAP_MX_SPLITTB) {
                    op.lowerInput = input("center");
                    if (op.lowerInput < 0) return -1;
                }
                return appendMapInstruction(program, op);
            }
            const char* first = composite ? "bg" : operation == MAP_MX_CONSTANT ? "value" : unary ? "in" : "in1";
            op.colorA = addMapOperand(read, first, depth + 1, program);
            if (op.colorA < 0) return -1;
            op.colorB = op.colorA;
            if (disabled) {
                op.operation = MAP_PASS;
                if (operation == MAP_DOT || operation == MAP_MX_CONSTANT) op.input.value = toNative(sBlack);
            } else {
                op.operation = operation;
                const char* second = nullptr;
                const char* third = nullptr;
                if (operation == MAP_MX_REMAP) {
                    second = "inlow";
                    third = "inhigh";
                    op.lowerInput = addMapOperand(read, "outlow", depth + 1, program);
                    op.upperInput = addMapOperand(read, "outhigh", depth + 1, program);
                    op.gammaInput = addMapOperand(read, "gamma", depth + 1, program);
                    if (op.lowerInput < 0 || op.upperInput < 0 || op.gammaInput < 0) return -1;
                    if (read.get<rdl2::Bool>("doclamp", false)) op.flags |= MAP_MIX_CLAMP;
                } else if (operation == MAP_MX_IFEQUAL || operation == MAP_MX_IFGREATER ||
                           operation == MAP_MX_IFGREATEREQ) {
                    second = "in2";
                    op.lowerInput = addMapOperand(read, "value1", depth + 1, program);
                    op.upperInput = addMapOperand(read, "value2", depth + 1, program);
                    if (op.lowerInput < 0 || op.upperInput < 0) return -1;
                } else if (composite) {
                    second = "fg";
                    third = "mix";
                    op.lowerInput = type.find("_vector") == std::string::npos;
                } else if (operation == MAP_MX_CONTRAST) {
                    second = "pivot";
                    third = "amount";
                } else if (operation == MAP_MX_CLAMP || operation == MAP_MX_SMOOTHSTEP) {
                    second = "low";
                    third = "high";
                } else if (operation == MAP_MX_LUMA || operation == MAP_MX_SATURATE) {
                    second = "lumacoeffs";
                    if (operation == MAP_MX_SATURATE) third = "amount";
                } else if (invert) second = "amount";
                else if (!unary && operation != MAP_MX_CONSTANT) second = "in2";
                if (second) {
                    op.colorB = addMapOperand(read, second, depth + 1, program);
                    if (op.colorB < 0) return -1;
                }
                if (third) {
                    op.amountInput = addMapOperand(read, third, depth + 1, program);
                    if (op.amountInput < 0) return -1;
                }
                if (operation == MAP_MX_REFLECT) {
                    const auto n = read.get<rdl2::Vec3f>("normal", Vec3f(0.f));
                    if (!read.binding("normal") && n == Vec3f(0.f)) {
                        MapInstruction state = {};
                        state.operation = MAP_STATE;
                        state.input = {toNative(sWhite), -1};
                        state.amountInput = 3;
                        op.colorB = appendMapInstruction(program, state);
                    } else op.colorB = addMapOperand(read, "normal", depth + 1, program);
                    if (op.colorB < 0) return -1;
                }
                if (invert) std::swap(op.colorA, op.colorB);
            }
        } else if (isTrialChannelMap(type)) {
            return addChannelMap(map, op, depth, program);
        } else if (isTrialSwitchMap(type)) {
            return addSwitchMap(map, op, value, depth, program);
        } else if (type == "TransformSpaceMap" && nativeMapTrial("MOONRAY_NATIVE_TRIAL_INSTANCE_OBJECT")) {
            return addInstanceObjectMap(map, op, depth, program);
        } else if (type == "ProjectTriplanarMap_v2") {
            return addTriplanarMap(map, op, depth, program);
        } else if (type == "ImageMap") {
            MaterialReader read(*this, map);
            const int source = read.get<rdl2::Int>("texture_coordinates", 0);
            if (source == 1 || source == 3) {
                // Both surface UV modes use point footprints like explicit coordinates.
                native::MapInstruction uv = {};
                uv.operation = native::MAP_PRIMVAR;
                uv.input = {toNative(sWhite), -1};
                uv.colorA = source == 1 ? shading::StandardAttributes::sSurfaceST.getIndex()
                                        : shading::StandardAttributes::sClosestSurfaceST.getIndex();
                uv.colorB = 2;
                uv.amountInput = addMapInstruction(nullptr, sBlack, depth + 1, program);
                if (uv.amountInput < 0) return -1;
                op.operation = native::MAP_PROJECTED_IMAGE;
                op.amountInput = appendMapInstruction(program, uv);
                if (op.amountInput < 0) return -1;
            } else if (source == 2) {
                const auto* coords = read.binding("input_texture_coordinates");
                const auto v = read.get<rdl2::Vec3f>("input_texture_coordinates", Vec3f(0.f));
                op.operation = native::MAP_PROJECTED_IMAGE;
                op.amountInput = addMapInstruction(coords, coords ? sWhite : Color(v.x, v.y, v.z), depth + 1, program);
                if (op.amountInput < 0) return -1;
            }
            op.input.texture = addTexture(map, false);
            if (op.input.texture < 0) return -1;
        } else if (type == "ConstantScalarMap" || type == "ConstantColorMap" || type == "UsdUVTexture") {
            op.input = mapSlot(map, value);
            if (type == "UsdUVTexture" && op.input.texture < 0) return -1;
        } else {
            refuse(type);
            return -1;
        }
    }

    return appendMapInstruction(program, op);
}

#include "NativeMapReference.inl"
#include "NativeNoiseRemap.inl"
#include "NativeNoiseDomain.inl"
#include "NativeNoiseFractal.inl"
#include "NativeNoiseTransform.inl"
#include "NativeMaterialXChannel.inl"
#include "NativeInstanceMap.inl"
#include "NativeChannelMaps.inl"
#include "NativeSwitchMaps.inl"

int
NativeScene::addColorCorrection(const MaterialReader& read, const std::string& type, const Color& value,
                                unsigned depth, std::vector<native::MapInstruction>& program)
{
    using namespace native;
    const int input = addMapOperand(read, "input", depth, program);
    if (input < 0) return -1;

    MapInstruction finish = {};
    finish.input = {toNative(value), -1};
    finish.operation = MAP_PASS;
    finish.colorA = input;
    if (!read.get<rdl2::Bool>("on", true)) return appendMapInstruction(program, finish);

    // ClampMap has no mix; ColorCorrectMap clamps after mixing, except at zero mix.
    finish.amount = read.get<rdl2::Float>("mix", 1.f);
    if (isZero(finish.amount)) return appendMapInstruction(program, finish);
    const bool full = type == "ColorCorrectMap";
    const auto selected = [&](const char* mapType, const char* enable) {
        return type == mapType || (full && read.get<rdl2::Bool>(enable, true));
    };
    const auto constant = [&](int index, const Color& color) {
        const auto& op = program[index];
        const auto c = op.input.value;
        return op.operation == MAP_LEAF && op.input.texture == -1 && op.flags == 0 &&
               c.x == color.r && c.y == color.g && c.z == color.b;
    };
    const auto control = [&](const char* name, const char* perChannel) {
        if (!perChannel || !read.get<rdl2::Bool>(perChannel, false)) {
            return addMapOperand(read, name, depth, program);
        }
        const std::string r = std::string(name) + "_r";
        const std::string g = std::string(name) + "_g";
        const std::string b = std::string(name) + "_b";
        if (!read.binding(r.c_str()) && !read.binding(g.c_str()) && !read.binding(b.c_str())) {
            return addMapInstruction(nullptr, Color(read.get<rdl2::Float>(r.c_str(), 0.f),
                                                     read.get<rdl2::Float>(g.c_str(), 0.f),
                                                     read.get<rdl2::Float>(b.c_str(), 0.f)), depth, program);
        }
        MapInstruction pack = {};
        pack.input = {toNative(sWhite), -1};
        pack.operation = MAP_PACK;
        pack.colorA = addMapOperand(read, r.c_str(), depth, program);
        pack.colorB = addMapOperand(read, g.c_str(), depth, program);
        pack.amountInput = addMapOperand(read, b.c_str(), depth, program);
        if (pack.colorA < 0 || pack.colorB < 0 || pack.amountInput < 0) return -1;
        return appendMapInstruction(program, pack);
    };
    int corrected = input;
    const auto stage = [&](MapOperation operation, const char* name, const Color& neutral,
                           const char* perChannel = nullptr, const char* second = nullptr) {
        const size_t start = program.size();
        MapInstruction step = {};
        step.input = {toNative(sWhite), -1};
        step.operation = operation;
        step.colorA = corrected;
        step.colorB = control(name, perChannel);
        if (step.colorB < 0) return false;
        if (second) {
            step.amountInput = control(second, perChannel);
            if (step.amountInput < 0) return false;
        }
        if (constant(step.colorB, neutral) && (!second || constant(step.amountInput, sBlack))) {
            program.resize(start);
            return true;
        }
        corrected = appendMapInstruction(program, step);
        return corrected >= 0;
    };

    if (selected("ColorCorrectHueShiftMap", "hue_shift_enabled") &&
        !stage(MAP_HUE, "hue_shift", sBlack)) return -1;
    if (selected("ColorCorrectSaturationMap", "saturation_enabled") &&
        !stage(MAP_SATURATION, "saturation", sWhite, "use_per_channel_saturation")) return -1;
    if (selected("ColorCorrectContrastMap", "contrast_enabled") &&
        !stage(MAP_CONTRAST, "contrast", sBlack, "use_per_channel_contrast")) return -1;
    if (selected("ColorCorrectGammaMap", "gamma_enabled") &&
        !stage(MAP_GAMMA, "gamma", sWhite, "use_per_channel_gamma")) return -1;
    if (selected("ColorCorrectGainOffsetMap", "gain_offset_enabled") &&
        !stage(MAP_GAIN_OFFSET, "gain", sWhite, "use_per_channel_gain_offset", "offset")) return -1;
    if (selected("ColorCorrectTMIMap", "TMI_enabled") && !stage(MAP_TMI, "TMI", sBlack)) return -1;

    finish.operation = MAP_MIX;
    finish.colorB = corrected;
    finish.amountInput = -1;
    if (read.binding("mix")) {
        finish.amountInput = addMapOperand(read, "mix", depth, program);
        if (finish.amountInput < 0) return -1;
    }
    if (read.get<rdl2::Bool>("clamp", false)) {
        finish.flags |= MAP_MIX_CLAMP;
        finish.thresholdMin = read.get<rdl2::Float>("clamp_min", 0.f);
        finish.thresholdMax = read.get<rdl2::Float>("clamp_max", 1.f);
    }
    return appendMapInstruction(program, finish);
}

int
NativeScene::addTriplanarMap(const rdl2::SceneObject* map, native::MapInstruction op,
                             unsigned depth, std::vector<native::MapInstruction>& program)
{
    using namespace native;
    MaterialReader read(*this, map);
    const int source = read.get<rdl2::Int>("input_position_source", TRIPLANAR_SURFACE);
    if (source != TRIPLANAR_SURFACE && source != TRIPLANAR_EXPLICIT) {
        refuse("ProjectTriplanarMap_v2 reference position and normal");
        return -1;
    }

    // The DSO's projector object uses the begin transform even for a blurred node.
    Mat4d projector(one);
    const int mode = read.get<rdl2::Int>("projection_mode", 0);
    if (mode == 0) {
        const auto* object = read.get<rdl2::SceneObject*>("projector", nullptr);
        const auto* node = object ? object->asA<rdl2::Node>() : nullptr;
        if (!node) {
            refuse("ProjectTriplanarMap_v2 needs a projector node");
            return -1;
        }
        projector = node->get(rdl2::Node::sNodeXformKey);
    } else if (mode == 1) {
        projector = read.get<rdl2::Mat4d>("projection_matrix", Mat4d(one));
    } else if (mode == 2) {
        static constexpr int permutations[6][3] = {
            {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
        };
        const int trs = read.get<rdl2::Int>("TRS_order", 0);
        const int order = read.get<rdl2::Int>("rotation_order", 0);
        if (trs < 0 || trs >= 6 || order < 0 || order >= 6) {
            refuse("an unknown ProjectTriplanarMap_v2 transform order");
            return -1;
        }
        // ProjectionUtil first narrows these three attributes to float.
        const Vec3f angles(read.get<rdl2::Vec3d>("rotate", Vec3d(zero)));
        const Vec3f scale(read.get<rdl2::Vec3d>("scale", Vec3d(one)));
        const Vec3f move(read.get<rdl2::Vec3d>("translate", Vec3d(zero)));
        Xform3d rotation(one);
        for (const int axis : permutations[order]) {
            Vec3d direction(zero);
            direction[axis] = 1.0;
            rotation *= Xform3d::rotate(direction, deg2rad(angles[axis]));
        }
        const Xform3d components[3] = {
            Xform3d::scale(Vec3d(scale)), rotation, Xform3d::translate(Vec3d(move))
        };
        Xform3d transform(one);
        for (const int component : permutations[trs]) transform *= components[component];
        projector = Mat4d(transform);
    } else {
        refuse("an unknown ProjectTriplanarMap_v2 projection mode");
        return -1;
    }

    if (projector[0].w != 0.0 || projector[1].w != 0.0 || projector[2].w != 0.0 ||
        projector[3].w != 1.0 || projector.det() == 0.0) {
        refuse("a noninvertible or nonaffine ProjectTriplanarMap_v2 projector");
        return -1;
    }

    const auto* context = map->getSceneClass().getSceneContext();
    Mat4d sourceToWorld(one);
    if (source == TRIPLANAR_SURFACE) {
        const auto* renderToWorld = context->getRender2World();
        if (!renderToWorld) {
            refuse("ProjectTriplanarMap_v2 has no render-space transform");
            return -1;
        }
        sourceToWorld = *renderToWorld;
    }
    const Xform3f toProjector = xform<Xform3f>(sourceToWorld * projector.inverse());
    const Xform3f fromProjector = toProjector.inverse();
    std::array<float, TRIPLANAR_FIRST_FACE> settings{};
    toRows(Mat4f(toProjector), settings.data() + TRIPLANAR_POINT);
    for (int r = 0; r < 3; ++r) {
        Vec3f axis(zero);
        axis[r] = 1.f;
        const Vec3f normal = transformNormal(fromProjector, axis);
        for (int c = 0; c < 3; ++c) settings[TRIPLANAR_NORMAL + 3 * c + r] = normal[c];
    }

    const float falloff = read.get<rdl2::Float>("hex_falloff", .5f);
    const int seed = read.get<rdl2::Int>("random_seed", 8241);
    const bool hex = read.get<rdl2::Bool>("hex_tiling", false);
    const float t = 1.f - clamp(read.get<rdl2::Float>("transition_width", .5f), 0.f, 1.f);
    settings[TRIPLANAR_BLEND_POWER] = 100.f * (.025f + .975f * (t * t * t * t * t));
    settings[TRIPLANAR_HEX_ROTATION] = read.get<rdl2::Float>("hex_rotation", 1.f);
    settings[TRIPLANAR_HEX_OFFSET] = read.get<rdl2::Float>("hex_offset", 1.f);
    settings[TRIPLANAR_HEX_FALLOFF] = clamp(falloff, .001f, .999f);
    if (!std::all_of(settings.begin(), settings.end(), [](float v) { return std::isfinite(v); })) {
        refuse("nonfinite ProjectTriplanarMap_v2 settings");
        return -1;
    }

    const int textures = read.get<rdl2::Int>("number_of_textures", 3);
    const int gamma = read.get<rdl2::Int>("gamma", 2);
    if ((textures != 1 && textures != 3 && textures != 6) || gamma < 0 || gamma > 2) {
        refuse("an unknown ProjectTriplanarMap_v2 texture or gamma mode");
        return -1;
    }
    const Color fatal = context->getSceneVariables().get(rdl2::SceneVariables::sFatalColor);
    settings[TRIPLANAR_FATAL_COLOR] = fatal.r;
    settings[TRIPLANAR_FATAL_COLOR + 1] = fatal.g;
    settings[TRIPLANAR_FATAL_COLOR + 2] = fatal.b;

    const bool randomFlip = read.get<rdl2::Bool>("randomize_flip", false);
    const bool randomOffset = read.get<rdl2::Bool>("randomize_offset", false);
    const bool randomRotation = read.get<rdl2::Bool>("randomize_rotation", false);
    scene_rdl2::util::Random random(seed);
    static constexpr const char* prefixes[6] = {
        "positive_x_", "positive_y_", "positive_z_", "negative_x_", "negative_y_", "negative_z_"
    };
    std::array<float, 6 * TRIPLANAR_FACE_SIZE> faces{};
    for (int i = 0; i < textures; ++i) {
        const std::string prefix = prefixes[i];
        const auto attr = [&](const char* suffix, auto fallback) {
            return read.get((prefix + suffix).c_str(), fallback);
        };
        Vec2f scale = attr("scale", Vec2f(1.f));
        scale.x = (attr("invert_s", false) ? -1.f : 1.f) / max(scale.x, sEpsilon);
        scale.y = (attr("invert_t", false) ? -1.f : 1.f) / max(scale.y, sEpsilon);
        if (randomFlip) {
            scale.x *= random.getNextFloat() > .5f ? -1.f : 1.f;
            scale.y *= random.getNextFloat() > .5f ? -1.f : 1.f;
        }
        Vec2f offset = attr("offset", Vec2f(0.f));
        offset.x = -offset.x;
        if (randomOffset) {
            offset.x += random.getNextFloat() - .5f;
            offset.y += random.getNextFloat() - .5f;
        }
        float angle = -deg2rad(attr("rotation", 0.f)) + (attr("swap_st", false) ? sHalfPi : 0.f);
        if (randomRotation) angle += random.getNextFloat() * sTwoPi - sPi;
        const Vec2f center = attr("rotation_center", Vec2f(0.f));
        const Xform3f xform = Xform3f::translate(Vec3f(-center.x, -center.y, 0.f)) *
            Xform3f::rotate(Vec3f(0.f, 0.f, 1.f), angle) *
            Xform3f::translate(Vec3f(center.x, center.y, 0.f)) *
            Xform3f::scale(Vec3f(scale.x, scale.y, 0.f)) *
            Xform3f::translate(Vec3f(offset.x, offset.y, 0.f));
        const Vec3f du = transformVector(xform, Vec3f(1.f, 0.f, 0.f));
        const Vec3f dv = transformVector(xform, Vec3f(0.f, 1.f, 0.f));
        const Vec3f origin = transformPoint(xform, Vec3f(0.f));
        const float matrix[] = {du.x, dv.x, origin.x + .5f, du.y, dv.y, origin.y + .5f};
        if (!std::all_of(std::begin(matrix), std::end(matrix), [](float v) { return std::isfinite(v); })) {
            refuse("a nonfinite ProjectTriplanarMap_v2 face transform");
            return -1;
        }
        float* face = faces.data() + i * TRIPLANAR_FACE_SIZE;
        std::copy(std::begin(matrix), std::end(matrix), face);
        NativeImage image;
        image.mFile = attr("texture", std::string{});
        image.mColorSpace = read.get<rdl2::String>("source_color_space", "auto");
        image.mGammaMode = gamma;
        image.mPostFilterGamma = true;
        if (image.mFile.empty() || image.mFile.find("<UDIM>") != std::string::npos) {
            refuse("ProjectTriplanarMap_v2 requires plain texture files");
            return -1;
        }
        Texture texture{};
        texture.flags = (hex || attr("wrap_around", true)) ? TEXTURE_WRAP : 0;
        face[TRIPLANAR_FACE_TEXTURE] = attr("active", true) ? float(mTextures.size()) : -1.f;
        mTextures.push_back(texture);
        mImages.push_back(std::move(image));
    }
    op.operation = MAP_TRIPLANAR;
    op.lowerInput = source;
    op.upperInput = textures;
    op.amountInput = seed;
    op.flags |= hex ? MAP_TRIPLANAR_HEX : 0;
    if (source == TRIPLANAR_EXPLICIT) {
        for (auto [name, output] : {std::pair{"input_position", &op.colorA},
                                    std::pair{"input_normal", &op.colorB}}) {
            const auto v = read.get<rdl2::Vec3f>(name, Vec3f(zero));
            const auto* binding = read.binding(name);
            *output = addMapInstruction(binding, binding ? sWhite : Color(v.x, v.y, v.z), depth + 1, program);
            if (*output < 0) return -1;
        }
    }
    op.input.texture = mCurves.size();
    mCurves.insert(mCurves.end(), settings.begin(), settings.end());
    mCurves.insert(mCurves.end(), faces.begin(), faces.begin() + textures * TRIPLANAR_FACE_SIZE);
    return appendMapInstruction(program, op);
}

int
NativeScene::addTexture(const rdl2::SceneObject* map, bool normal)
{
    // Validate the consumer before sharing an upload. NormalVarianceMap's
    // cached raw moments are not a sampled RGB texture.
    const std::string& type = map->getSceneClass().getName();
    if (type != "UsdUVTexture" && type != (normal ? "ImageNormalMap" : "ImageMap")) {
        refuse(type);
        return -1;
    }
    const auto known = mTextureIndices.find(map);
    if (known != mTextureIndices.end()) return known->second;
    if (type == "UsdUVTexture") return addUsdTexture(map);

    MaterialReader read(*this, map);
    for (const char* name : { "mip_bias", "offset", "scale" }) read.requireUnbound(name);
    const int coordinates = read.get<rdl2::Int>("texture_coordinates", 0);
    if (coordinates && (normal || coordinates < 1 || coordinates > 3)) refuse("unsupported image coordinate source");
    const bool saturation = read.get<rdl2::Bool>("saturation_enabled", false);
    const bool contrast = read.get<rdl2::Bool>("contrast_enabled", false);
    const bool temperature = read.get<rdl2::Bool>("TMI_control_enabled", false);
    const int encoding = normal ? read.get<rdl2::Int>("normal_encoding", 0) : 0;
    if (encoding != 0 && encoding != 1) refuse("an unknown normal map encoding");

    NativeImage image;
    image.mFile = read.get<rdl2::String>(normal ? "tangent_space_normal_texture" : "texture", "");
    image.mColorSpace = read.get<rdl2::String>("source_color_space", "auto");
    image.mGammaMode = read.get<rdl2::Int>("gamma", 0);
    image.mRaw = normal;

    native::Texture texture = {};
    const float angle = deg2rad(read.get<rdl2::Float>("rotation_angle", 0.f));
    texture.rotationSin = scene_rdl2::math::sin(angle);
    texture.rotationCos = scene_rdl2::math::cos(angle);
    const Vec2f center = read.get<rdl2::Vec2f>("rotation_center", Vec2f(.5f, .5f));
    texture.centerX = center.x;
    texture.centerY = center.y;
    const Vec2f scale = read.get<rdl2::Vec2f>("scale", Vec2f(1.f, 1.f));
    const Vec2f offset = read.get<rdl2::Vec2f>("offset", Vec2f(0.f, 0.f));
    // Scalar and ISPC ImageNormalMap select the tile in mesh ST and use
    // untransformed fractional coordinates and tangent axes for UDIM sets.
    const bool tileNormal = normal && image.mFile.find("<UDIM>") != std::string::npos;
    const bool orientNormal = normal && !tileNormal && (!isZero(angle) || scale.x < 0.f || scale.y < 0.f);
    // Both CPU maps multiply a row vector by the rotation matrix.
    texture.rotationSin = isZero(angle) ? 0.f : -texture.rotationSin;
    texture.rotationCos = isZero(angle) ? 1.f : texture.rotationCos;
    texture.scaleX = scale.x;
    texture.scaleY = scale.y;
    texture.offsetX = offset.x;
    texture.offsetY = offset.y;
    if (tileNormal) {
        texture.rotationCos = texture.scaleX = texture.scaleY = 1.f;
        texture.rotationSin = texture.centerX = texture.centerY = texture.offsetX = texture.offsetY = 0.f;
    }
    texture.mipBias = scene_rdl2::math::log2(max(1.f + read.get<rdl2::Float>("mip_bias", 0.f), 1e-3f));
    const bool useDefault = read.get<rdl2::Bool>(normal ? "use_default_value_when_missing"
                                                        : "use_default_color_when_missing", false);
    if (useDefault && !normal) {
        texture.fallback = toNative(read.get<rdl2::Rgb>("default_color", sBlack));
    } else if (useDefault) {
        texture.fallback = toNative(read.get<rdl2::Vec3f>("default_value", Vec3f(0.f, 0.f, 1.f)));
    }

    const bool gamma = read.get<rdl2::Bool>("gamma_enabled", false);
    const bool gain = read.get<rdl2::Bool>("gain_offset_enabled", false);
    const Color adjust = gamma ? read.get<rdl2::Rgb>("gamma_adjust", sWhite) : sWhite;
    texture.exponent = {1.f / max(sEpsilon, adjust.r), 1.f / max(sEpsilon, adjust.g), 1.f / max(sEpsilon, adjust.b)};
    texture.saturation = toNative(saturation ? read.get<rdl2::Rgb>("saturation", sWhite) : sWhite);
    texture.contrast = toNative(contrast ? read.get<rdl2::Rgb>("contrast", sWhite) : sWhite);
    // TMI follows gain and offset. Fold its constant multiplier into both.
    Color factor = sWhite;
    if (temperature) {
        const auto t = read.get<rdl2::Vec3f>("TMI", Vec3f(0.f));
        shading::applyTMI(Color(t.x, t.y, t.z), factor);
    }
    texture.gain = toNative(factor * (gain ? read.get<rdl2::Rgb>("gain", sWhite) : sWhite));
    texture.offset = toNative(factor * (gain ? read.get<rdl2::Rgb>("offset_adjust", sBlack) : sBlack));
    texture.flags = (read.get<rdl2::Bool>("wrap_around", true) ? native::TEXTURE_WRAP : 0) |
                    (gamma || gain || temperature ? native::TEXTURE_COLOR : 0) |
                    (saturation ? native::TEXTURE_SATURATION : 0) |
                    (contrast ? native::TEXTURE_CONTRAST : 0) |
                    (read.get<rdl2::Bool>("alpha_only", false) ? native::TEXTURE_ALPHA_ONLY : 0) |
                    (encoding == 1 ? native::TEXTURE_DECODED : 0) |
                    (orientNormal ? native::TEXTURE_ORIENT_NORMAL : 0);

    const int index = mTextures.size();
    mTextures.push_back(texture);
    mImages.push_back(image);
    return mTextureIndices[map] = index;
}

int
NativeScene::addNormalVarianceTexture(const rdl2::SceneObject* map)
{
    const auto known = mTextureIndices.find(map);
    if (known != mTextureIndices.end()) return known->second;

    MaterialReader read(*this, map);
    read.requireOff("texture_coordinates", "normal variance coordinates other than st");
    NativeImage image;
    image.mFile = read.get<rdl2::String>("texture", "");
    image.mRaw = true;

    native::Texture texture = {};
    texture.scaleX = texture.scaleY = texture.rotationCos = 1.f;
    if (read.get<rdl2::Bool>("wrap_around", true)) texture.flags = native::TEXTURE_WRAP;
    if (image.mFile.find("<UDIM>") == std::string::npos) {
        read.requireUnbound("scale");
        read.requireUnbound("offset");
        const Vec2f scale = read.get<rdl2::Vec2f>("scale", Vec2f(1.f, 1.f));
        const Vec2f offset = read.get<rdl2::Vec2f>("offset", Vec2f(0.f, 0.f));
        const Vec2f center = read.get<rdl2::Vec2f>("rotation_center", Vec2f(.5f, .5f));
        const float angle = -deg2rad(read.get<rdl2::Float>("rotation_angle", 0.f));
        texture.scaleX = scale.x;
        texture.scaleY = scale.y;
        texture.offsetX = offset.x;
        texture.offsetY = offset.y;
        texture.centerX = center.x;
        texture.centerY = center.y;
        texture.rotationSin = scene_rdl2::math::sin(angle);
        texture.rotationCos = scene_rdl2::math::cos(angle);
    }

    // maketx --bumpslopes writes height, slope U and V, U², V², and UV.
    const int first = mTextures.size();
    image.mFirstChannel = 1;
    image.mChannelCount = 3;
    mImages.push_back(image);
    image.mFirstChannel = 4;
    image.mChannelCount = 2;
    mImages.push_back(image);
    mTextures.push_back(texture);
    mTextures.push_back(texture);
    return mTextureIndices[map] = first;
}

int
NativeScene::addUsdTexture(const rdl2::SceneObject* map)
{
    MaterialReader read(*this, map);
    const rdl2::SceneObject* st = read.binding("st");
    if (!st || st->getSceneClass().getName() != "UsdPrimvarReader_float2") {
        refuse("texture coordinates of a USD texture");
        return -1;
    }
    const std::string name = MaterialReader(*this, st).get<rdl2::String>("varname", "st");
    if (name != "st") refuse("texture coordinates other than st");

    NativeImage image;
    image.mFile = read.get<rdl2::String>("file", "");
    const int space = read.get<rdl2::Int>("sourceColorSpace", 3);
    image.mColorSpace = read.get<rdl2::String>("source_color_space", "");
    if (image.mColorSpace.empty()) image.mColorSpace = space == 0 ? "raw" : space == 1 ? "sRGB" : "auto";
    image.mGammaMode = space ? 2 : 0;

    native::Texture texture = {};
    texture.rotationCos = texture.scaleX = texture.scaleY = 1.f;
    texture.exponent = {1.f, 1.f, 1.f};
    texture.gain = toNative(read.get<rdl2::Rgb>("scale", sWhite));
    texture.offset = toNative(read.get<rdl2::Rgb>("bias", sBlack));
    texture.fallback = toNative(read.get<rdl2::Rgb>("fallback", sBlack));
    const bool udim = image.mFile.find("<UDIM>") != std::string::npos;
    const auto address = [&](const char* axis) -> unsigned {
        int mode = read.get<rdl2::Int>(axis, 4);
        if (mode < 0 || mode > 4) {
            refuse("invalid USD wrap mode");
            return 1;
        }
        // UsdUVTexture defaults to clamp within each tile, repeat otherwise.
        return mode == 4 ? (udim ? 1 : 2) : mode;
    };
    const int output = read.get<rdl2::Int>("output_mode", 0);
    texture.flags = native::TEXTURE_COLOR | native::TEXTURE_DECODED | native::TEXTURE_USD_WRAP |
                    (address("wrapS") << native::TEXTURE_S_SHIFT) | (address("wrapT") << native::TEXTURE_T_SHIFT) |
                    (output ? native::TEXTURE_ONE_CHANNEL | (output - 1) << native::TEXTURE_CHANNEL_SHIFT : 0);

    const int index = mTextures.size();
    mTextures.push_back(texture);
    mImages.push_back(image);
    return mTextureIndices[map] = index;
}

using FilmTable = std::array<float, native::kFilmTableSize>;
constexpr size_t kFilmCacheFloats = 4 * 1024 * 1024;

static void
appendFilmKnot(std::vector<float>& atlas, float nm, const FilmTable& response)
{
    atlas.push_back(nm);
    atlas.insert(atlas.end(), response.begin(), response.end());
}

static float
filmInterpolationError(const FilmTable& probe, const FilmTable& a, const FilmTable& b, float t)
{
    float error = 0.f;
    for (size_t i = 0; i < probe.size(); ++i) {
        error = std::max(error, std::abs(probe[i] - (a[i] + t * (b[i] - a[i]))));
    }
    return error;
}

static bool
refineFilmInterval(std::vector<float>& atlas, film::Medium& sample, const film::Matrix& matrix,
                   float start, const FilmTable& a, float end, const FilmTable& b,
                   const FilmTable& middle, int depth)
{
    const float mid = (start + end) * .5f;
    FilmTable left, right;
    sample.thickness = (start + mid) * .5f;
    film::build(sample, matrix, left.data());
    sample.thickness = (mid + end) * .5f;
    film::build(sample, matrix, right.data());
    constexpr float tolerance = .00075f;
    if (filmInterpolationError(middle, a, b, .5f) <= tolerance &&
        filmInterpolationError(left, a, b, .25f) <= tolerance &&
        filmInterpolationError(right, a, b, .75f) <= tolerance) return true;
    if (depth >= 8 || atlas.size() >= kFilmCacheFloats ||
        !refineFilmInterval(atlas, sample, matrix, start, a, mid, middle, left, depth + 1)) return false;
    appendFilmKnot(atlas, mid, middle);
    return refineFilmInterval(atlas, sample, matrix, mid, middle, end, b, right, depth + 1);
}

static int
addFilmResponse(std::vector<float>& curves, const film::Medium& medium, bool mapped)
{
    using namespace shading::texture_color_management;
    film::Matrix matrix;
    const auto transform = createTextureProcessor("native metal and film", "lin_rec709");
    if (transform.mProcessor) {
        for (int j = 0; j < 3; ++j) {
            float rgb[3] = {};
            rgb[j] = 1.f;
            applyProcessor(reinterpret_cast<intptr_t>(transform.mProcessor.get()), rgb);
            for (int c = 0; c < 3; ++c) matrix.m[c][j] = rgb[c];
        }
    }

    // The GPU interpolates knots in nanometres for a bound thickness.
    // Uniform responses retain exactly the same integration as DwaBase.
    using Table = std::vector<float>;
    std::vector<double> key = {double(medium.metal), medium.incident, mapped ? 0. : medium.thickness,
                               medium.index, double(mapped)};
    key.insert(key.end(), medium.n, medium.n + 3);
    key.insert(key.end(), medium.k, medium.k + 3);
    for (const auto& row : matrix.m) key.insert(key.end(), row, row + 3);
    static std::mutex mutex;
    static std::map<std::vector<double>, Table> tables;
    static size_t cachedFloats = 0;
    std::unique_lock<std::mutex> lock(mutex);
    auto found = tables.find(key);
    if (found == tables.end()) {
        lock.unlock();
        Table table;
        if (mapped) {
            table.resize(native::kFilmBins + 1);
            // Independent bins can be integrated concurrently. Share endpoint
            // samples and concatenate in thickness order for stable offsets.
            std::vector<FilmTable> endpoints(native::kFilmBins + 1);
            std::vector<Table> bins(native::kFilmBins);
            std::atomic<size_t> size{table.size() + 1 + native::kFilmTableSize};
            std::atomic<bool> failed{false};
            tbb::task_arena arena(4);
            arena.execute([&] {
                tbb::parallel_for(0, int(native::kFilmBins) + 1, [&](int i) {
                    auto sample = medium;
                    sample.thickness = i * native::kFilmStepNm;
                    film::build(sample, matrix, endpoints[i].data());
                });
                tbb::parallel_for(0, int(native::kFilmBins), [&](int i) {
                    if (failed.load()) return;
                    auto sample = medium;
                    const float start = i * native::kFilmStepNm, end = start + native::kFilmStepNm;
                    appendFilmKnot(bins[i], start, endpoints[i]);
                    sample.thickness = (start + end) * .5f;
                    FilmTable middle;
                    film::build(sample, matrix, middle.data());
                    if (!refineFilmInterval(bins[i], sample, matrix, start, endpoints[i], end,
                                            endpoints[i + 1], middle, 0) ||
                        (size += bins[i].size()) > kFilmCacheFloats) failed.store(true);
                });
            });
            if (failed.load()) return -1;
            table.reserve(size.load());
            for (int i = 0; i < native::kFilmBins; ++i) {
                table[i] = float(table.size());
                table.insert(table.end(), bins[i].begin(), bins[i].end());
            }
            table[native::kFilmBins] = float(table.size());
            appendFilmKnot(table, native::kFilmMaxNm, endpoints.back());
        } else {
            table.resize(native::kFilmTableSize);
            film::build(medium, matrix, table.data());
        }
        lock.lock();
        if (cachedFloats + table.size() > kFilmCacheFloats || tables.size() >= 64) {
            tables.clear();
            cachedFloats = 0;
        }
        const auto inserted = tables.emplace(std::move(key), std::move(table));
        found = inserted.first;
        if (inserted.second) cachedFloats += found->second.size();
    }
    const int first = curves.size();
    curves.insert(curves.end(), found->second.begin(), found->second.end());
    return first;
}

static film::Medium
conductorMedium(const MaterialReader& read, const native::Material* artistMaterial = nullptr)
{
    film::Medium metal;
    metal.metal = std::clamp(read.get<rdl2::Int>("metal_optics", 0), 0, 6);
    if (metal.metal == 0 && artistMaterial) {
        const auto color = artistMaterial->metallicColor.value;
        const auto edge = artistMaterial->metallicEdgeColor.value;
        const auto artist = shading::ShaderComplexIor::createComplexIorFromColor(
            Color(color.x, color.y, color.z), Color(edge.x, edge.y, edge.z));
        metal.metal = 1;
        for (int c = 0; c < 3; ++c) {
            metal.n[c] = std::max(.001f, artist.getEta()[c]);
            metal.k[c] = artist.getAbsorption()[c];
        }
    } else {
        const Vec3f eta = read.get<rdl2::Vec3f>("metal_eta", Vec3f(.2f, .9f, 1.1f));
        const Vec3f k = read.get<rdl2::Vec3f>("metal_k", Vec3f(3.9f, 2.45f, 2.14f));
        for (int c = 0; c < 3; ++c) {
            metal.n[c] = std::clamp(eta[c], .001f, 100.f);
            metal.k[c] = std::clamp(k[c], 0.f, 100.f);
        }
    }
    return metal;
}

int
NativeScene::addMetal(const rdl2::Material* object)
{
    const MaterialReader read(*this, object);
    if (!read.get<rdl2::Int>("metal_optics", 0)) return -1;
    const auto metal = conductorMedium(read);
    return metal.metal ? addFilmResponse(mCurves, metal, false) : -1;
}

// LayerExit chooses between two different transport models at the hit.
// Keep both available whenever a map can change the choice.
int
NativeScene::addPhysicalLayers(const rdl2::Material* object, const native::Material& base)
{
    MaterialReader read(*this, object);
    const auto is = [](const native::Slot& slot, float value) {
        return slot.texture == -1 && slot.value.x == value && slot.value.y == value && slot.value.z == value;
    };
    native::PhysicalLayers layers = {};
    bool used = false;
    for (int i = 0; i < native::kPhysicalLayers; ++i) {
        const std::string start = "layer_" + std::to_string(i + 1) + "_";
        const auto name = [&](const char* end) { return start + end; };
        auto& layer = layers.layer[i];
        layer.mask = read.scalar(name("mask").c_str(), 0.f);
        if (is(layer.mask, 0.f)) continue;
        used = true;
        layer.ior = read.scalar(name("ior").c_str(), 1.5f);
        layer.roughness = read.scalar(name("roughness").c_str(), .2f);
        layer.anisotropy = read.scalar(name("anisotropy").c_str(), 0.f);
        layer.thickness = read.scalar(name("thickness_mm").c_str(), .1f);
        layer.absorption = read.color(name("absorption").c_str(), sWhite);
        layer.phase = read.scalar(name("phase").c_str(), 0.f);
        layer.scattering = read.color(name("scattering").c_str(), sBlack);
        layer.particles = read.get<rdl2::Int>(name("particles").c_str(), 0);
        layer.particleRoughness = read.scalar(name("particle_roughness").c_str(), .5f);
        // evalVec3f replaces the value on binding, unlike a colour slot.
        const auto* normalMap = read.binding(name("normal").c_str());
        const Vec3f normal = read.get<rdl2::Vec3f>(name("normal").c_str(), Vec3f(0.f));
        layer.normal = normalMap ? mapSlot(normalMap, sWhite)
                                 : native::Slot{{normal.x, normal.y, normal.z}, -1};
        const auto& s = layer.scattering.value;
        const float most = max(s.x, max(s.y, s.z));
        if (layer.scattering.texture != -1 || (most > 0.f && (layer.thickness.texture != -1 ||
            most * layer.thickness.value.x > 8.f))) layers.mayUseFlux = 1;
    }
    if (!used) return -1;

    const int target = base.filmTarget - 3;
    if (target >= 0 && target < native::kPhysicalLayers && !is(layers.layer[target].mask, 0.f) &&
        !is(base.filmThickness, 0.f)) {
        auto& surface = layers.layer[target];
        if (surface.ior.texture != -1) {
            refuse("varying substrate IOR at a filmed layer");
            return -1;
        }
        film::Medium medium;
        medium.index = std::clamp(read.get<rdl2::Float>("film_ior", 1.4f), 1.f, 3.f);
        medium.thickness = std::clamp(base.filmThickness.value.x, 0.f, float(native::kFilmMaxNm));
        for (auto& index : medium.n) index = std::clamp(surface.ior.value.x, 1.f, 3.f);
        // A mask can expose the film to any preceding medium. Store their
        // responses separately so a covered column never assumes air.
        for (int j = 0; j <= target; ++j) {
            if (j && is(layers.layer[j - 1].mask, 0.f)) continue;
            if (j && layers.layer[j - 1].ior.texture != -1) {
                refuse("varying incident IOR above a filmed layer");
                return -1;
            }
            medium.incident = j ? std::clamp(layers.layer[j - 1].ior.value.x, 1.f, 3.f) : 1.f;
            const int offset = addFilmResponse(mCurves, medium, base.filmThickness.texture != -1);
            if (offset < 0) {
                refuse("layer film thickness response needs a finer table");
                return -1;
            }
            surface.film[j] = offset + 1;
        }
        layers.mayUseFlux = 1;
    }

    // The CPU chooses LayerFlux per hit when the base supplies a
    // spectral table. A zero mapped thickness can restore accurate transport.
    if (base.metalFilm >= 0 || base.conductorFilm >= 0 || base.dielectricFilm >= 0 || base.iridescenceTarget)
        layers.mayUseFlux = 1;
    layers.accurate = read.get<rdl2::Bool>("layer_walk", false) && !(base.flags & native::MATERIAL_THIN);
    layers.complexBase = (base.flags & native::MATERIAL_WALK) || read.get<rdl2::Int>("walk_mode", 0);
    const bool simple = !layers.complexBase && is(base.coat, 0.f) && is(base.transmission, 0.f) &&
                        is(base.fuzz, 0.f) && is(base.translucency, 0.f) && !(base.flags & native::MATERIAL_NORMAL_MAP);
    const bool metal = is(base.metallic, 1.f) && is(base.specular, 1.f) && is(base.secondarySpecular, 0.f);
    const bool pigment = is(base.specular, 0.f) && is(base.diffuseRoughness, 0.f);
    if (!layers.accurate || !simple || !(metal || pigment)) layers.mayUseFlux = 1;
    mPhysicalLayers.push_back(layers);
    return mPhysicalLayers.size() - 1;
}

int
NativeScene::addBlend(const rdl2::Material* object, bool layer)
{
    using namespace native;
    MaterialReader read(*this, object);
    std::vector<int> children;
    const auto fail = [&](const char* reason) { refuse(reason); return -1; };
    for (int i = 0; i < (layer ? 2 : 64); ++i) {
        const std::string name = layer ? (i ? "material_A" : "material_B") : "material" + std::to_string(i);
        const auto* child = read.get<rdl2::SceneObject*>(name.c_str(), nullptr);
        if (!child) break;
        if (!(child->getType() & rdl2::INTERFACE_DWABASELAYERABLE)) return fail("non-layerable DWA input");
        const int id = addMaterial(child->asA<rdl2::Material>());
        if (id < 0) return fail("cyclic or unresolved DWA blend");
        MaterialReader input(*this, child);
        input.requireOff("prevent_light_culling", "DWA blend light culling override");
        input.requireOff("diffuse_lightset", "per-child diffuse links in DWA blend");
        input.requireOff("specular_lightset", "per-child specular links in DWA blend");
        children.push_back(id);
    }
    if (children.empty()) return fail("missing DWA blend background");
    const int space = read.get<rdl2::Int>("blend_color_space", 0);
    const int mode = layer ? -1 : read.get<rdl2::Int>("mix_interpolation", 0);
    if (space < 0 || space > 2 || mode < -1 || mode > 3) return fail("invalid DWA blend mode");
    const float multiplier = !layer && read.get<rdl2::Bool>("remap_mix_to_inputs", true)
                           ? float(children.size() - 1) : 1.f;
    const Slot control = read.scalar(layer ? "mask" : "mix", 0.f);
    const auto used = [](const Slot& s) {
        return s.texture != -1 || s.value.x != 0.f || s.value.y != 0.f || s.value.z != 0.f;
    };
    const auto same = [](const Slot& a, const Slot& b) {
        return a.texture == b.texture && a.value.x == b.value.x && a.value.y == b.value.y && a.value.z == b.value.z;
    };
    native::Material m = mMaterials[children.front()];
    bool caustics = false;
    for (int id : children) {
        const auto& c = mMaterials[id];
        if (c.toonIndex || c.adjustment || c.correction || c.backMaterial || c.layers >= 0 || c.metalFilm >= 0 ||
            c.filmTarget || c.iridescenceTarget || c.abbeNumber || c.fabric || used(c.fuzz) || used(c.translucency) ||
            (c.flags & (MATERIAL_WALK | MATERIAL_FACETS | MATERIAL_COAT_DARKEN | MATERIAL_DIRECTIONAL_NORMAL |
                        MATERIAL_PIGMENT | MATERIAL_COAT_RETURNS | MATERIAL_COAT_ROUGHEN)))
            return fail("DWA blend with child-specific shading");
        if (c.ior != m.ior || c.glassIor != m.glassIor || c.coatIor != m.coatIor ||
            c.normalFiltering != m.normalFiltering || !same(c.normal, m.normal) ||
            !same(c.coatNormal, m.coatNormal) || !same(c.shadingTangent, m.shadingTangent) ||
            c.mappedNormalDials != m.mappedNormalDials || !same(c.inputNormalDial, m.inputNormalDial) ||
            !same(c.coatNormalDial, m.coatNormalDial))
            return fail("DWA blend with independent normals, tangents or indices");
        constexpr uint varying = MATERIAL_NO_CAUSTICS | MATERIAL_PRESENCE | MATERIAL_DWA_EMISSION;
        if ((c.flags ^ m.flags) & ~varying) return fail("DWA blend with different uniform models");
        caustics |= !(c.flags & MATERIAL_NO_CAUSTICS);
        m.flags |= c.flags & (MATERIAL_PRESENCE | MATERIAL_DWA_EMISSION);
    }
    if (caustics) m.flags &= ~MATERIAL_NO_CAUSTICS;
    if (children.size() == 1) return children.front();

    // Inline previously compiled slots, recovering SSA operands before the
    // register allocator sees the combined graph. Never recurse on the GPU.
    using Field = Slot native::Material::*;
    const auto blend = [&](Field field, bool color = false, Field active = nullptr) {
        const auto value = [&](size_t i, Field f) -> const Slot& { return mMaterials[children[i]].*f; };
        bool identical = true;
        for (size_t i = 1; i < children.size(); ++i) identical &= same(value(0, field), value(i, field));
        if (identical) return true;
        std::vector<MapInstruction> program;
        const auto emit = [&](Slot slot) {
            return inlineMaterialSlot(mMapInstructions, slot, [&](MapInstruction op) {
                return appendMapInstruction(program, op);
            });
        };
        const int mask = emit(control);
        int current = emit(value(0, field));
        if (mask < 0 || current < 0) return false;
        int left = active ? emit(value(0, active)) : -1;
        for (size_t i = 1; i < children.size(); ++i) {
            MapInstruction op = {};
            op.operation = MAP_DWA_MIX;
            op.input = {toNative(sWhite), -1};
            op.amountInput = mask;
            op.amount = multiplier;
            op.thresholdMin = float(i - 1);
            op.thresholdMax = float(mode);
            op.colorA = current;
            op.colorB = emit(value(i, field));
            op.lowerInput = left;
            op.upperInput = active ? emit(value(i, active)) : -1;
            if (op.colorB < 0 || (active && (left < 0 || op.upperInput < 0))) return false;
            if (color) op.flags = space == 1 ? MAP_DWA_HSV : space == 2 ? MAP_DWA_HSL : 0;
            current = appendMapInstruction(program, op);
            if (current < 0) return false;
            left = op.upperInput;
        }
        if (!allocateMapRegisters(program) && !scheduleMap(program)) return false;
        program.back().flags |= MAP_END;
        m.*field = {toNative(sWhite), -2 - int(mMapInstructions.size())};
        mMapInstructions.insert(mMapInstructions.end(), program.begin(), program.end());
        return true;
    };
    using Mat = native::Material;
    if (!blend(&Mat::albedo, true) || !blend(&Mat::diffuseRoughness, false, &Mat::albedo) ||
        !blend(&Mat::specular) || !blend(&Mat::roughness, false, &Mat::specular) ||
        !blend(&Mat::anisotropy, false, &Mat::specular) || !blend(&Mat::secondarySpecular, false, &Mat::specular) ||
        !blend(&Mat::secondaryRoughness, false, &Mat::secondarySpecular) || !blend(&Mat::metallic) ||
        !blend(&Mat::metallicColor, true, &Mat::metallic) || !blend(&Mat::metallicEdgeColor, true, &Mat::metallic) ||
        !blend(&Mat::transmission) || !blend(&Mat::transmissionColor, true, &Mat::transmission) ||
        !blend(&Mat::transmissionRoughness, false, &Mat::transmission) || !blend(&Mat::coat) ||
        !blend(&Mat::coatRoughness, false, &Mat::coat) || !blend(&Mat::coatColor, true, &Mat::coat) ||
        !blend(&Mat::coatThickness, false, &Mat::coat) || !blend(&Mat::emission, true) || !blend(&Mat::presence))
        return fail("DWA blend exceeds map instruction or register budget");
    const int result = int(mMaterials.size());
    mMaterials.push_back(m);
    return result;
}

#include "NativeHairWrapperScene.h"

int
NativeScene::addMaterial(const rdl2::Material* object)
{
    if (!object) return -1;
    const auto known = mMaterialIndices.find(object);
    if (known != mMaterialIndices.end()) return known->second;

    MaterialReader read(*this, object);
    const std::string& type = object->getSceneClass().getName();
    if ((kTestHairLayerMaterial && type == "HairLayerMaterial") ||
        (kTestHairColorCorrectMaterial && type == "HairColorCorrectMaterial")) {
        mMaterialIndices[object] = -1;
        return mMaterialIndices[object] = addHairWrapper(object, type == "HairLayerMaterial");
    }
    if (type == "DwaLayerMaterial" || type == "DwaMixMaterial") {
        int& index = mMaterialIndices[object];
        index = -1;
        return index = addBlend(object, type == "DwaLayerMaterial");
    }
    if (type == "DwaAdjustMaterial") {
        int& index = mMaterialIndices[object];
        index = -1;
        const auto* child = read.get<rdl2::SceneObject*>("input_material", nullptr);
        const int source = child && (child->getType() & rdl2::INTERFACE_DWABASELAYERABLE)
            ? addMaterial(child->asA<rdl2::Material>()) : -1;
        if (source < 0) {
            refuse("invalid or cyclic DwaAdjust input");
            return -1;
        }
        auto adjusted = mMaterials[source];
        if (adjusted.toonIndex || adjusted.backMaterial || adjusted.adjustment || adjusted.fabric || adjusted.layers >= 0 ||
            adjusted.metalFilm >= 0 || adjusted.dielectricFilm >= 0 || adjusted.conductorFilm >= 0 ||
            (adjusted.flags & (native::MATERIAL_WALK | native::MATERIAL_COAT_DARKEN))) {
            refuse("DwaAdjust with sides, nested adjustments, fabric, physical layers, film, SSS or coat darkening");
            return -1;
        }
        const int thin = read.get<rdl2::Int>("thin_geometry", 0);
        const int caustic = read.get<rdl2::Int>("casts_caustics", 0);
        if (thin == 1) adjusted.flags |= native::MATERIAL_THIN;
        if (thin == 2) adjusted.flags &= ~native::MATERIAL_THIN;
        if (caustic == 1) adjusted.flags &= ~native::MATERIAL_NO_CAUSTICS;
        if (caustic == 2) adjusted.flags |= native::MATERIAL_NO_CAUSTICS;
        if (read.get<rdl2::Bool>("on", true)) {
            native::Adjustment a = {};
            a.amount = read.scalar("mix", 1.f);
            a.emissionMode = read.get<rdl2::Int>("emission_mode", 0);
            a.emission = a.emissionMode ? read.color("emission", sWhite) : MaterialReader::constant(0.f);
            a.disableSpecular = read.get<rdl2::Bool>("disable_specular", false);
            a.disableCoat = a.disableSpecular || read.get<rdl2::Bool>("disable_clearcoat", false);
            a.disableDiffuse = read.get<rdl2::Bool>("disable_diffuse", false);
            auto key = [](const char* name) { return shading::TypedAttributeKey<float>(name).getIndex(); };
            auto fields = [&](int* out, const char* enable, std::initializer_list<const char*> names) {
                const bool on = read.get<rdl2::Bool>(enable, true);
                for (auto name : names) *out++ = on ? key(name) : -1;
            };
            fields(a.specular, "adjust_specular", {"specular_set","specular_set_blend","specular_mult"});
            fields(a.roughness, "adjust_roughness", {"roughness_set","roughness_set_blend","roughness_mult",
                "roughness_remap_in_min","roughness_remap_in_max","roughness_remap_out_min","roughness_remap_out_max"});
            fields(a.presence, "adjust_presence", {"presence_set","presence_set_blend","presence_mult"});
            fields(a.color, "adjust_color", {"color_hue_shift","color_saturation","color_gain"});
            a.color[3] = a.color[0] < 0 ? -1 : shading::TypedAttributeKey<Color>("color_gain").getIndex();
            // specular_set can enable an initially absent outer lobe.
            // Match DwaBase's initialized parameters and retain its uniform
            // model even when no other assignment uses a clearcoat.
            if (a.specular[0] >= 0 && !(adjusted.flags & native::MATERIAL_LAYERED_COAT)) {
                const MaterialReader base(*this, child);
                adjusted.flags |= native::MATERIAL_LAYERED_COAT;
                if (base.get<rdl2::Bool>("clearcoat_bending", true)) adjusted.flags |= native::MATERIAL_BENDING_COAT;
                if (base.get<rdl2::Int>("clearcoat_model", 1) != 1) adjusted.flags |= native::MATERIAL_BECKMANN_COAT;
            }
            if (a.presence[0] >= 0) {
                adjusted.flags |= native::MATERIAL_PRESENCE;
                const auto& vars = object->getSceneClass().getSceneContext()->getSceneVariables();
                mFrame.maxPresence = max(vars.get(rdl2::SceneVariables::sMaxPresenceDepth), 1);
            }
            mAdjustments.push_back(a);
            adjusted.adjustment = mAdjustments.size();
        }
        adjusted.correctionSource = source + 1;
        index = mMaterials.size();
        mMaterials.push_back(adjusted);
        return index;
    }
    if (type == "DwaColorCorrectMaterial") {
        int& index = mMaterialIndices[object];
        index = -1;
        const auto* child = read.get<rdl2::SceneObject*>("input_material", nullptr);
        const int source = child && (child->getType() & rdl2::INTERFACE_DWABASELAYERABLE)
            ? addMaterial(child->asA<rdl2::Material>()) : -1;
        if (source < 0) {
            refuse("invalid or cyclic DwaColorCorrect input");
            return -1;
        }
        auto corrected = mMaterials[source];
        if (corrected.toonIndex || corrected.backMaterial || corrected.fabric || corrected.layers >= 0 || corrected.irisCount ||
            corrected.metalFilm >= 0 || corrected.dielectricFilm >= 0 || corrected.conductorFilm >= 0 ||
            (corrected.flags & (native::MATERIAL_WALK | native::MATERIAL_COAT_DARKEN))) {
            refuse("DwaColorCorrect with sides, fabric, physical layers, film, iridescence ramp, SSS or coat darkening");
            return -1;
        }
        if (!read.get<rdl2::Bool>("on", true)) return index = source;
        unsigned depth = 1;
        for (auto i = corrected.correction; i; i = mCorrections[i - 1].next) ++depth;
        if (depth > 10) {
            refuse("more than ten DWA color corrections");
            return -1;
        }
        native::ColorCorrection grade = {};
        grade.amount = read.scalar("mix", 1.f);
        grade.hue = read.scalar("hue_shift", 0.f);
        grade.saturation = read.scalar("saturation", 1.f);
        grade.gain = read.scalar("gain", 1.f);
        grade.tmi = read.get<rdl2::Bool>("TMI_enabled", false)
            ? read.color("TMI", sBlack) : MaterialReader::constant(0.f);
        grade.next = corrected.correction;
        mCorrections.push_back(grade);
        corrected.correction = mCorrections.size();
        corrected.correctionSource = source + 1;
        index = mMaterials.size();
        mMaterials.push_back(corrected);
        return index;
    }
    if (type == "DwaSwitchMaterial" || type == "DwaTwoSidedMaterial") {
        int& index = mMaterialIndices[object];
        index = -1; // A selector reached again while resolving its inputs is invalid.
        const auto addChild = [&](const char* name) {
            const auto* child = read.get<rdl2::SceneObject*>(name, nullptr);
            if (!child || !(child->getType() & rdl2::INTERFACE_DWABASELAYERABLE)) {
                refuse(type + " requires a valid DWA child on " + name);
                return -1;
            }
            const int childIndex = addMaterial(child->asA<rdl2::Material>());
            if (childIndex < 0) {
                refuse(type + " could not resolve " + name);
                return -1;
            }
            const auto& m = mMaterials[childIndex];
            if (m.backMaterial) {
                refuse("nested two-sided DWA material selection");
                return -1;
            }
            // These wrappers call generic DWA lobe creation and bypass the child's shade entry point.
            if (m.layers >= 0 || m.metalFilm >= 0 || m.conductorFilm >= 0 || m.dielectricFilm >= 0) {
                refuse(type + " with layered or filmed child shading");
                return -1;
            }
            MaterialReader(*this, child).requireOff("prevent_light_culling", "a selector child preventing light culling");
            return childIndex;
        };
        if (type == "DwaSwitchMaterial") {
            const int choice = read.get<rdl2::Int>("choice", 0);
            if (choice < 0 || choice >= 64) {
                refuse("DwaSwitchMaterial choice outside 0 to 63");
                return -1;
            }
            const std::string name = "material" + std::to_string(choice);
            return index = addChild(name.c_str());
        }

        const int front = addChild("front_material");
        const int back = addChild("back_material");
        if (front < 0 || back < 0) return -1;
        const auto& a = mMaterials[front];
        const auto& b = mMaterials[back];
        // Both children must resolve the same subsurface model. A fallback
        // profile can require different coefficients from the chosen child.
        if (((a.flags | b.flags) & native::MATERIAL_WALK) &&
            (!(a.flags & b.flags & native::MATERIAL_WALK) || a.diffusion != b.diffusion)) {
            refuse("two-sided scattering with different subsurface profiles");
            return -1;
        }
        // Scalar DWA uses either child's caustic opt-in for both sides, while ISPC uses the chosen child's.
        if ((a.flags ^ b.flags) & native::MATERIAL_NO_CAUSTICS) {
            refuse("DwaTwoSidedMaterial with mixed caustic settings");
            return -1;
        }
        const auto beckmann = [](const native::Material& m) {
            return !isZero(m.specular.value.x) && (m.flags & native::MATERIAL_BECKMANN);
        };
        const bool frontBeckmann = beckmann(a);
        const uint32_t differing = a.flags ^ b.flags;
        native::Material sided = {};
        sided.inputNormalDial = sided.coatNormalDial = sided.fuzzNormalDial = MaterialReader::constant(1.f);
        sided.frontMaterial = front + 1;
        sided.backMaterial = back + 1;
        sided.flags = native::MATERIAL_THIN;
        sided.fiberRoughness = max(a.fiberRoughness, b.fiberRoughness);
        if (frontBeckmann != beckmann(b) ? read.get<rdl2::Int>("fallback_specular_model", 1) == 0 : frontBeckmann) {
            sided.flags |= native::MATERIAL_BECKMANN;
        }
        if (differing & native::MATERIAL_BECKMANN_COAT
                ? read.get<rdl2::Int>("fallback_outer_specular_model", 1) == 0
                : a.flags & native::MATERIAL_BECKMANN_COAT) {
            sided.flags |= native::MATERIAL_BECKMANN_COAT;
        }
        if (differing & native::MATERIAL_BENDING_COAT
                ? read.get<rdl2::Bool>("fallback_clearcoat_use_bending", true)
                : a.flags & native::MATERIAL_BENDING_COAT) {
            sided.flags |= native::MATERIAL_BENDING_COAT;
        }
        index = mMaterials.size();
        mMaterials.push_back(sided);
        return index;
    }

    const bool dwaBase = type == "DwaBaseMaterial";
    const bool dwaToon = type == "DwaToonMaterial";
    const bool dwaSkin = type == "DwaSkinMaterial";
    const bool dwaFabric = type == "DwaFabricMaterial";
    const bool dwaVelvet = type == "DwaVelvetMaterial_v2";
    const bool dwaMetal = type == "DwaMetalMaterial";
    const bool dwaEmissive = type == "DwaEmissiveMaterial";
    const bool dwaSolidDielectric = type == "DwaSolidDielectricMaterial";
    const bool dwaRefractive = type == "DwaRefractiveMaterial";
    native::Material m = {};
    const auto off = MaterialReader::constant(0.f), on = MaterialReader::constant(1.f);
    m.emission = m.coat = m.coatRoughness = m.secondarySpecular = m.secondaryRoughness = m.diffuseRoughness = off;
    m.coatThickness = m.fuzz = m.fuzzRoughness = m.transmission = m.transmissionRoughness = off;
    m.translucency = m.translucencyColor = m.scatterDistance = off;
    m.coatColor = m.fuzzColor = m.transmissionColor = on;
    m.coatIor = 1.5f;
    m.normal = m.coatNormal = m.fuzzNormal = {{1.f, 1.f, 1.f}, -1};
    m.anisotropy = off;
    m.presence = on;
    m.metalFilm = m.conductorFilm = m.dielectricFilm = m.layers = -1;
    m.filmThickness = m.usdOpacityThreshold = m.usdIor = off;
    m.shadingTangent = {{1.f, 0.f, 0.f}, -1};
    m.inputNormalDial = m.coatNormalDial = m.fuzzNormalDial = MaterialReader::constant(1.f);
    const auto mappedNormalDial = [&](const char* name, float dial, uint32_t flag) {
        read.requireUnbound(name);
        if (read.binding(name)) m.mappedNormalDials |= flag;
        return isZero(dial) ? MaterialReader::constant(dial) : read.scalar(name, dial);
    };
    const auto normalMap = [&](native::Slot& slot, native::Slot& dialSlot,
                               const char* name, const char* dialName, uint32_t flag) {
        const float dial = read.get<rdl2::Float>(dialName, 1.f);
        const auto* map = read.get<rdl2::SceneObject*>(name, nullptr);
        if (!map || dial == 0.f) return;
        dialSlot = mappedNormalDial(dialName, dial, flag);
        slot = {{dial, dial, dial}, addTexture(map, true)};
        m.flags |= flag;
    };

    if (kTestHairDiffuseMaterial && type == "HairDiffuseMaterial") {
        if (!prepareHairDiffuse(read, m, mFrame.legacyTrials)) refuse("unsupported hair subsurface profile");
    } else if (kTestHairMaterialV3 && type == "HairMaterial_v3") {
        const auto& variables = object->getSceneClass().getSceneContext()->getSceneVariables();
        if (!prepareHairReflection(read, m, variables, mMapInstructions)) refuse(type);
    } else if (type == "UsdPreviewSurface") {
        const float threshold = read.get<rdl2::Float>("opacityThreshold", 0.f);
        m.usdMappedOpacityThreshold = threshold != 0.f && read.binding("opacityThreshold");
        if (threshold > 0.f || m.usdMappedOpacityThreshold) {
            read.requireUnbound("opacityThreshold");
            if (m.usdMappedOpacityThreshold) m.usdOpacityThreshold = read.scalar("opacityThreshold", 0.f);
            m.presence = read.scalar("opacity", 1.f);
            m.presenceThreshold = threshold;
            m.flags |= native::MATERIAL_PRESENCE;
        }
        if ((!(threshold > 0.f) || m.usdMappedOpacityThreshold) &&
            (read.get<rdl2::Float>("opacity", 1.f) != 1.f || read.binding("opacity"))) {
            // MoonRay makes glass of it
            m.transmission = read.scalar("opacity", 1.f);
            m.flags |= native::MATERIAL_OPACITY;
            if (read.get<rdl2::Float>("clearcoat", 0.f) != 0.f || read.binding("clearcoat")) refuse("clearcoat on glass");
            if (read.get<rdl2::Int>("useSpecularWorkflow", 0)) m.transmission = off, m.flags &= ~native::MATERIAL_OPACITY;
        }
        if (const rdl2::SceneObject* map = read.binding("normal")) {
            m.normal.texture = addTexture(map, true);
            m.flags |= native::MATERIAL_NORMAL_MAP;
        } else {
            const Vec3f normal = read.get<rdl2::Vec3f>("normal", Vec3f(0.f, 0.f, 1.f));
            if (normal.x != 0.f || normal.y != 0.f) {
                refuse("a constant normal");
                m.normal.value = {normal.x, normal.y, normal.z};
                m.flags |= native::MATERIAL_NORMAL_MAP;
            }
        }
        m.albedo = read.color("diffuseColor", Color(.18f));
        m.metallicColor = m.metallicEdgeColor = m.albedo;
        m.roughness = read.scalar("roughness", .5f);
        m.metallic = read.scalar("metallic", 0.f);
        m.specular = on;
        if (read.get<rdl2::Int>("useSpecularWorkflow", 0)) m.specular = m.metallic = off;
        m.coat = read.scalar("clearcoat", 0.f);
        m.coatRoughness = read.scalar("clearcoatRoughness", .01f);
        m.emission = read.color("emissiveColor", sBlack);
        m.ior = m.glassIor = m.coatIor = max(read.get<rdl2::Float>("ior", 1.5f), sEpsilon);
        read.requireUnbound("ior");
        if (read.binding("ior")) {
            m.usdIor = read.scalar("ior", 1.5f);
            if (m.usdIor.texture == -1) m.ior = m.glassIor = m.coatIor = max(m.usdIor.value.x, sEpsilon);
        }
    } else if (dwaBase || dwaSkin || dwaVelvet || dwaFabric || dwaMetal || dwaEmissive || dwaSolidDielectric || dwaRefractive || dwaToon) {
        // The CPU DwaBase models supply unit conductor and transmission
        // weights for DwaMetal and DwaRefractive, respectively.
        const bool showSpecular = !dwaEmissive && !dwaVelvet && !dwaFabric && read.get<rdl2::Bool>("show_specular", true);
        const bool eon = read.get<rdl2::Bool>("use_eon", false);
        const bool porous = read.get<rdl2::Bool>("use_porous_diffuse", false);
        const float metallic = dwaMetal ? 1.f : read.get<rdl2::Float>("metallic", 0.f);
        const bool allMetal = metallic == 1.f && !read.binding("metallic");
        const bool showTransmission = (dwaBase || dwaRefractive) &&
            read.get<rdl2::Bool>("show_transmission", true) &&
            (dwaRefractive || read.get<rdl2::Float>("transmission", 0.f) != 0.f);
        // DwaBase omits diffuse parameters on full, unbound transmission
        // or metal. Suppressing caustics must not resurrect white diffuse.
        const bool allGlass = showTransmission && !read.binding("transmission") &&
                              isOne(read.get<rdl2::Float>("transmission", 0.f));
        const bool showDiffuse = (dwaBase || dwaSolidDielectric || dwaSkin || dwaVelvet || dwaFabric || dwaToon) &&
                                 !allMetal && !allGlass && read.get<rdl2::Bool>("show_diffuse", true);
        const bool fabricReflectsDiffuse = !dwaFabric ||
            !isZero(read.get<rdl2::Float>("fabric_diffuse_scattering", .2f));
        m.albedo = showDiffuse && fabricReflectsDiffuse ? read.color("albedo", sWhite) : off;
        if (dwaToon) {
            refuse(type); // Phase 1 gate pending CPU comparisons.
            for (const char* attribute : {"prevent_light_culling", "extend_ramp", "show_clearcoat",
                                         "show_fuzz", "show_glitter", "show_iridescence",
                                         "transmission", "translucency", "scattering_radius",
                                         "physical_layers", "microfacet_normals", "input_normal"}) {
                read.requireOff(attribute, attribute);
            }
            const int model = read.get<rdl2::Int>("diffuse_model", 0);
            native::ToonData toon{};
            if (showSpecular || metallic != 0.f || read.binding("metallic") || !showDiffuse ||
                !readToonRamp(read, model, mCurves, toon)) {
                refuse("DwaToonMaterial needs unbound diffuse ramp controls and disabled specular");
                return -1;
            }
            mToonData.push_back(toon);
            m.toonIndex = mToonData.size();
        }
        m.diffuseRoughness = read.scalar("diffuse_roughness", 0.f);
        m.specular = showSpecular ? read.scalar("specular", 1.f) : off;
        m.roughness = read.scalar("roughness", .5f);
        m.secondarySpecular = read.scalar("secondary_specular", 0.f);
        m.secondaryRoughness = read.scalar("secondary_roughness", .5f);
        m.metallic = dwaMetal ? on : read.scalar("metallic", 0.f);
        m.metallicColor = read.color("metallic_color", sWhite);
        m.metallicEdgeColor = read.color("metallic_edge_color", sWhite);
        m.ior = m.glassIor = max(read.get<rdl2::Float>("refractive_index", 1.5f), sEpsilon);
        read.requireUnbound("refractive_index");
        if (read.get<rdl2::Bool>("show_emission", dwaEmissive)) {
            m.emission = read.color("emission", sWhite);
            if (!dwaBase) m.flags |= native::MATERIAL_DWA_EMISSION;
        }

        const auto black = [&](const char* name) { return isBlack(read.get<rdl2::Rgb>(name, sBlack)); };
        const auto zero = [&](const char* name) { return read.get<rdl2::Float>(name, 0.f) == 0.f; };

        if (read.get<rdl2::Bool>("show_fuzz", false) && !zero("fuzz")) {
            m.fuzz = read.scalar("fuzz", 1.f);
            m.fuzzColor = read.color("fuzz_albedo", sWhite);
            m.fuzzRoughness = read.scalar(dwaVelvet ? "fuzz_coverage" : "fuzz_roughness", .25f);
            if (read.get<rdl2::Bool>("use_ltc_sheen", false)) m.flags |= native::MATERIAL_LTC_FUZZ;
            if (read.get<rdl2::Bool>("use_absorbing_fuzz_fibers", false)) m.flags |= native::MATERIAL_ABSORBING_FUZZ;
            m.fuzzStructure = read.get<rdl2::Int>("fuzz_structure", 0);
            if (m.fuzzStructure > 2) refuse("unknown fuzz structure");
            if (m.fuzzStructure) {
                m.fuzzDensity = read.scalar("fuzz_density", 1.f);
                m.fuzzThreadAngle = read.scalar("fuzz_thread_angle", 0.f);
            }
            normalMap(m.fuzzNormal, m.fuzzNormalDial, "fuzz_normal", "fuzz_normal_dial",
                      native::MATERIAL_FUZZ_NORMAL);
        }

        // Skin supplies its moisture mask as the non-bending outer specular.
        const bool coat = dwaSkin ? read.get<rdl2::Bool>("show_moisture", false) && !zero("moisture_mask")
                                  : read.get<rdl2::Bool>("show_clearcoat", false) && !zero("clearcoat");
        if (coat && dwaSkin) {
            m.coat = read.scalar("moisture_mask", 1.f);
            m.coatRoughness = read.scalar("moisture_roughness", .25f);
            m.coatIor = max(read.get<rdl2::Float>("moisture_refractive_index", 1.5f), sEpsilon);
            m.flags |= native::MATERIAL_LAYERED_COAT;
            if (read.get<rdl2::Int>("moisture_model", 1) != 1) m.flags |= native::MATERIAL_BECKMANN_COAT;
            if (read.get<rdl2::Bool>("use_independent_moisture_normal", false)) {
                normalMap(m.coatNormal, m.coatNormalDial, "independent_moisture_normal", "moisture_normal_dial",
                          native::MATERIAL_COAT_NORMAL);
            }
        } else if (coat) {
            m.coat = read.scalar("clearcoat", 1.f);
            m.coatRoughness = read.scalar("clearcoat_roughness", .1f);
            m.coatThickness = read.scalar("clearcoat_thickness", 0.f);
            m.coatColor = read.color("clearcoat_attenuation_color", Color(.5f));
            m.coatIor = max(read.get<rdl2::Float>("clearcoat_refractive_index", 1.5f), sEpsilon);
            m.flags |= native::MATERIAL_LAYERED_COAT;
            if (read.get<rdl2::Bool>("clearcoat_bending", true)) m.flags |= native::MATERIAL_BENDING_COAT;
            if (read.get<rdl2::Int>("clearcoat_model", 1) != 1) m.flags |= native::MATERIAL_BECKMANN_COAT;
            if (read.get<rdl2::Bool>("clearcoat_darkening", false)) m.flags |= native::MATERIAL_COAT_DARKEN;
            if (read.get<rdl2::Bool>("clearcoat_roughening", false)) m.flags |= native::MATERIAL_COAT_ROUGHEN;
            if (read.get<rdl2::Bool>("clearcoat_internal_reflections", false)) m.flags |= native::MATERIAL_COAT_RETURNS;
            if (read.get<rdl2::Bool>("use_independent_clearcoat_normal", false)) {
                normalMap(m.coatNormal, m.coatNormalDial, "independent_clearcoat_normal", "clearcoat_normal_dial",
                          native::MATERIAL_COAT_NORMAL);
            }
        }
        read.requireOff("show_glitter", "glitter");
        if (read.get<rdl2::Bool>("show_glitter", false)) {
            mGlitterData.push_back(readNativeGlitter(read, mCurves, mTextures, mImages));
            m.glitterIndex = mGlitterData.size();
        }
        if (dwaFabric && read.get<rdl2::Bool>("show_specular", true)) {
            m.fabric = native::FABRIC_ENABLED;
            if (read.get<rdl2::Bool>("use_UVs_for_thread_direction", true)) m.fabric |= native::FABRIC_UV_TANGENT;
            m.fabricDiffuse = read.scalar("fabric_diffuse_scattering", .2f);
            m.warpColor = read.color("warp_color", sWhite);
            m.warpRoughness = read.scalar("warp_roughness", .75f);
            m.warpElevation = read.scalar("warp_thread_elevation", 0.f);
            m.warpCoverage = saturate(read.get<rdl2::Float>("warp_thread_coverage", .75f));
            const auto* direction = read.binding("warp_thread_direction");
            m.warpDirection = direction ? mapSlot(direction, sWhite) : native::Slot{
                toNative(read.get<rdl2::Vec3f>("warp_thread_direction", Vec3f(1.f, 1.f, 0.f))), -1};
            if (read.get<rdl2::Bool>("use_independent_weft_attributes", false)) {
                m.fabric |= native::FABRIC_INDEPENDENT_WEFT;
                m.weftColor = read.color("weft_color", sWhite);
                m.weftRoughness = read.scalar("weft_roughness", .75f);
            }
        }
        if (dwaBase && coat && read.get<rdl2::Bool>("polished_pigment", false) &&
            !(m.flags & native::MATERIAL_COAT_DARKEN) && !read.get<rdl2::Bool>("prevent_light_culling", false)) {
            m.flags |= native::MATERIAL_PIGMENT;
        }
        if (read.get<rdl2::Bool>("microfacet_normals", false)) {
            m.flags |= native::MATERIAL_FACETS;
        }
        if (metallic != 0.f || read.binding("metallic")) m.metalFilm = addMetal(object);
        m.filmTarget = read.get<rdl2::Int>("film_target", 0);
        if (m.filmTarget < 0 || m.filmTarget > 5) {
            refuse("thin film on a physical layer");
        } else if (m.filmTarget != 0) {
            read.requireUnbound("film_ior");
            m.filmThickness = read.scalar("film_thickness_nm", 0.f);
            const bool mapped = m.filmThickness.texture != -1;
            const auto& thickness = m.filmThickness.value;
            const float nm = std::clamp((thickness.x + thickness.y + thickness.z) * (1.f / 3.f),
                                        0.f, float(native::kFilmMaxNm));
            const float index = std::clamp(read.get<rdl2::Float>("film_ior", 1.4f), 1.f, 3.f);
            if (mapped || nm > 0.f) {
                if (m.filmTarget == 1 && showSpecular && (metallic != 0.f || read.binding("metallic"))) {
                    if (m.metalFilm < 0 && (m.metallicColor.texture != -1 || m.metallicEdgeColor.texture != -1)) {
                        refuse("textured artist metal colours under a thin film");
                    } else {
                        auto metal = conductorMedium(read, &m);
                        metal.index = index;
                        metal.thickness = nm;
                        m.conductorFilm = addFilmResponse(mCurves, metal, mapped);
                        if (m.conductorFilm < 0) refuse("thin film thickness response needs a finer conductor table");
                    }
                }
                if ((m.filmTarget == 1 && !allMetal) || (m.filmTarget == 2 && coat)) {
                    film::Medium dielectric;
                    dielectric.index = index;
                    dielectric.thickness = nm;
                    for (double& n : dielectric.n) {
                        n = std::clamp(m.filmTarget == 2 ? m.coatIor : m.ior, 1.f, 10.f);
                    }
                    m.dielectricFilm = addFilmResponse(mCurves, dielectric, mapped);
                    if (m.dielectricFilm < 0) refuse("thin film thickness response needs a finer dielectric table");
                }
            }
        }
        const bool brushed = showSpecular && (read.binding("anisotropy") ||
                                              read.get<rdl2::Float>("anisotropy", 0.f) != 0.f);
        if (showSpecular) {
            if (brushed) {
                m.anisotropy = read.scalar("anisotropy", 0.f);
                const Vec2f way = read.get<rdl2::Vec2f>("shading_tangent", Vec2f(1.f, 0.f));
                m.shadingTangent = read.slot("shading_tangent", Color(way.x, way.y, 0.f));
            }
            if (read.get<rdl2::Int>("specular_model", 1) != 1) m.flags |= native::MATERIAL_BECKMANN;
        }
        if (read.binding("iridescence") || read.get<rdl2::Float>("iridescence", 0.f) > 0.f) {
            m.iridescenceTarget = 1 + read.get<rdl2::Int>("iridescence_apply_to", 0);
            m.iridescence = read.scalar("iridescence", 0.f);
            m.irisThickness = read.scalar("iridescence_thickness", 1.f);
            m.irisExponent = read.scalar("iridescence_exponent", 1.f);
            m.irisNormal = read.scalar("iridescence_at_0_incidence", 1.f);
            m.irisGrazing = read.scalar("iridescence_at_90_incidence", 1.f);
            if (!read.get<rdl2::Int>("iridescence_color_control", 0)) {
                m.irisPrimary = read.color("iridescence_primary_color", Color(1.f, 0.f, 0.f));
                m.irisSecondary = read.color("iridescence_secondary_color", Color(1.f, 0.f, 0.f));
                m.hueFlip = read.get<rdl2::Bool>("iridescence_flip_hue_direction", false);
            } else {
                const auto x = read.get<rdl2::FloatVector>("iridescence_positions", {});
                const auto c = read.get<rdl2::RgbVector>("iridescence_colors", {});
                const auto modes = read.get<rdl2::IntVector>("iridescence_interpolations", {});
                if (x.empty() || x.size() > ispc::RAMP_MAX_POINTS || x.size() != c.size() || x.size() != modes.size()) {
                    refuse("invalid iridescence ramp size");
                    return -1;
                }
                ispc::RampInterpolatorMode interp[ispc::RAMP_MAX_POINTS];
                for (size_t j = 0; j < x.size(); ++j) {
                    if (modes[j] < 0 || modes[j] > native::RAMP_MONOTONE_CUBIC || !std::isfinite(x[j])) {
                        refuse("invalid iridescence ramp");
                        return -1;
                    }
                    interp[j] = static_cast<ispc::RampInterpolatorMode>(modes[j]);
                }
                shading::ColorRampControl ramp;
                const bool hsv = read.get<rdl2::Int>("iridescence_ramp_interpolation_mode", 0) == 1;
                ramp.init(x.size(), x.data(), c.data(), interp,
                          hsv ? ispc::COLOR_RAMP_CONTROL_SPACE_HSV : ispc::COLOR_RAMP_CONTROL_SPACE_RGB, false);
                const auto& points = *ramp.asIspc();
                m.irisHSV = points.mColorSpace == ispc::COLOR_RAMP_CONTROL_SPACE_HSV;
                m.irisCount = points.mNumEntries;
                m.irisRamp = mCurves.size();
                for (int j = 0; j < points.mNumEntries; ++j) {
                    const auto& color = points.mOutputs[j];
                    const auto& slope = points.mSlopes[j];
                    mCurves.insert(mCurves.end(), {points.mInputs[j], color.r, color.g, color.b,
                        float(points.mInterpolators[j]), slope.r, slope.g, slope.b});
                }
            }
        }
        if (!allMetal) {
            if (showTransmission) {
                m.transmission = dwaRefractive ? on : read.scalar("transmission", 0.f);
                m.transmissionColor = read.color("transmission_color", sWhite);
                if (read.get<rdl2::Bool>("use_independent_transmission_refractive_index", false)) {
                    m.glassIor = max(read.get<rdl2::Float>("independent_transmission_refractive_index", 1.5f), sEpsilon);
                }
                if (read.get<rdl2::Bool>("use_independent_transmission_roughness", false)) {
                    m.transmissionRoughness = read.scalar("independent_transmission_roughness", .5f);
                    m.flags |= native::MATERIAL_OWN_GLASS_ROUGHNESS;
                }
                if (read.get<rdl2::Bool>("use_dispersion", false)) {
                    const float abbe = read.get<rdl2::Float>("dispersion_abbe_number", 34.f);
                    if (abbe > sEpsilon) {
                        const float delta = std::abs(m.glassIor - 1.f) / (2.f * abbe);
                        if (!(delta < m.glassIor)) refuse("nonpositive spectral refractive index");
                        m.abbeNumber = abbe;
                    }
                }
                read.requireOff("priority", "nested glass");
                if (coat) refuse("clearcoat on glass");
            }
            if (showDiffuse) {
                const int model = read.get<rdl2::Int>("bssrdf", 0);
                const bool walk = model == 2;
                const int input = walk ? read.get<rdl2::Int>("walk_input", 0) : 0;
                const bool scatters = input ? read.binding("walk_distance_mm") || !black("walk_distance_mm")
                                            : !zero("scattering_radius") && !black("scattering_color");
                if (scatters && !input) {
                    if (model < 0 || model > 2) refuse("unknown subsurface profile");
                    if (mFrame.legacyTrials > 64) refuse("more than 64 primary legacy subsurface samples");
                    if (!walk) m.diffusion = model + 1;
                    m.flags |= native::MATERIAL_WALK | native::MATERIAL_LEGACY_WALK;
                    // Legacy radius is a scalar times RGB in scene units. The
                    // density slot is otherwise unused on this material path.
                    m.scatterDistance = read.color("scattering_color", sWhite);
                    m.walkDensity = read.scalar("scattering_radius", 0.f);
                    m.walkExitIor = 1.f;
                }
                if (scatters && input) {
                    m.flags |= native::MATERIAL_WALK;
                    if (input == 2) m.flags |= native::MATERIAL_WALK_SINGLE_ALBEDO;
                    m.scatterDistance = read.color("walk_distance_mm", sWhite);
                    m.walkAnisotropy = read.get<rdl2::Float>("walk_anisotropy", 0.f);
                    m.walkExitIor = clamp(read.get<rdl2::Float>("walk_exit_ior", 1.f), 1.f, 2.5f);
                    m.walkExitRoughness = saturate(read.get<rdl2::Float>("walk_exit_roughness", 0.f));
                    // A walk keeps the entry UVs but moves P at every collision.
                    // Separate programs that need per-collision evaluation below.
                    const bool fibers = read.get<rdl2::Float>("walk_fibers", 0.f) > 0.f;
                    if (fibers || read.binding("walk_interior_color") || read.binding("walk_interior_density") ||
                        read.get<rdl2::Rgb>("walk_interior_color", sWhite) != sWhite ||
                        read.get<rdl2::Float>("walk_interior_density", 1.f) != 1.f) {
                        m.flags |= native::MATERIAL_WALK_INTERIOR;
                        m.walkColor = read.color("walk_interior_color", sWhite);
                        m.walkDensity = read.scalar("walk_interior_density", 1.f);
                    }
                    shading::WalkInterior interior;
                    interior.mFibers = saturate(read.get<rdl2::Float>("walk_fibers", 0.f));
                    if (interior.hasFibers()) {
                        m.flags |= native::MATERIAL_WALK_INTERIOR;
                        m.walkAnisotropy = 0.f;
                        m.fiberRoughness = max(1.f - interior.mFibers, .05f);
                        m.fiberExtinction = interior.fiberExtinction();
                        const auto* axis = read.binding("walk_fiber_direction");
                        m.fiberDirection = axis ? mapSlot(axis, sWhite) : native::Slot{
                            toNative(read.get<rdl2::Vec3f>("walk_fiber_direction", Vec3f(0.f, 1.f, 0.f))), -1};
                    }
                    if (m.flags & native::MATERIAL_WALK_INTERIOR) {
                        bool position = false, surfaceState = false;
                        const auto inspect = [&](const native::Slot& slot) {
                            if (slot.texture >= -1) return;
                            for (size_t i = size_t(-2 - slot.texture); i < mMapInstructions.size(); ++i) {
                                const auto& op = mMapInstructions[i];
                                if (op.operation == native::MAP_PRIMVAR) surfaceState = true;
                                if (op.operation == native::MAP_NOISE || op.operation == native::MAP_NOISE_TRANSFORM)
                                    position |= op.lowerInput == native::NOISE_RENDER;
                                if (op.operation == native::MAP_RAMP) {
                                    position |= op.colorA != native::RAMP_INPUT && op.lowerInput == native::RAMP_RENDER;
                                }
                                if (op.operation == native::MAP_STATE) {
                                    position |= op.amountInput == 1;
                                    surfaceState |= op.amountInput > 2;
                                }
                                if (op.flags & native::MAP_END) break;
                            }
                        };
                        inspect(m.walkColor);
                        inspect(m.walkDensity);
                        if (fibers) inspect(m.fiberDirection);
                        if (position && surfaceState) mFrame.walkEntry = 1;
                        if (position) m.flags |= native::MATERIAL_WALK_SPATIAL;
                    }
                }
                if (scatters) {
                    if (read.get<rdl2::Bool>("resolve_self_intersections", true)) {
                        m.flags |= native::MATERIAL_WALK_OVERLAPS;
                    }
                    if (read.get<rdl2::Bool>("enable_sss_input_normal", false)) {
                        m.flags |= native::MATERIAL_WALK_NORMAL_MAP;
                    }
                    if (walk) m.crease = read.scalar("crease_attenuation", 0.f);
                }

                if (!black("diffuse_transmission_color") && !zero("diffuse_transmission")) {
                    m.translucency = read.scalar("diffuse_transmission", 1.f);
                    m.translucencyColor = read.color("diffuse_transmission_color", sBlack);
                    if (read.get<rdl2::Int>("diffuse_transmission_blending_behavior", 1) == 0) {
                        m.flags |= native::MATERIAL_COLOR_TRANSLUCENT;
                    }
                }
            }
        }
        if (read.get<rdl2::Float>("presence", 1.f) != 1.f || read.binding("presence")) {
            m.presence = read.scalar("presence", 1.f);
            m.flags |= native::MATERIAL_PRESENCE;
        }
        normalMap(m.normal, m.inputNormalDial, "input_normal", "input_normal_dial",
                  native::MATERIAL_NORMAL_MAP);
        const int filtering = read.get<rdl2::Int>("normal_AA_strategy", 0);
        const float filterDial = max(read.get<rdl2::Float>("normal_AA_dial", 1.f), 0.f);
        if (filtering == 1 && (m.flags & native::MATERIAL_NORMAL_MAP)) m.normalFiltering = filterDial;
        if (filtering == 2 && filterDial > 0.f) {
            const auto* map = read.binding("normal_variance");
            const Vec3f variance = read.get<rdl2::Vec3f>("normal_variance", Vec3f(0.f));
            const float dial = read.get<rdl2::Float>("input_normal_dial", 1.f);
            if ((map || variance.x != 0.f || variance.y != 0.f || variance.z != 0.f) &&
                (dial != 0.f || read.binding("input_normal_dial"))) {
                read.requireUnbound("input_normal_dial");
                if (!(m.flags & native::MATERIAL_NORMAL_MAP)) {
                    m.inputNormalDial = mappedNormalDial("input_normal_dial", dial, native::MATERIAL_NORMAL_MAP);
                }
                // LayerExit adds the visible interfaces before DwaBase
                // installs normal variance. Only the surviving base uses it.
                m.flags |= native::MATERIAL_DIRECTIONAL_NORMAL;
                m.normalVarianceDial = m.mappedNormalDials & native::MATERIAL_NORMAL_MAP
                    ? filterDial : filterDial * dial * dial;
                m.normalVarianceMoments = -1;
                if (map && map->getSceneClass().getName() == "NormalVarianceMap") {
                    const int first = addNormalVarianceTexture(map);
                    m.normalVariance = {toNative(sWhite), first};
                    m.normalVarianceMoments = first + 1;
                } else {
                    m.normalVariance = map ? mapSlot(map, sWhite)
                        : native::Slot{{variance.x, variance.y, variance.z}, -1};
                }
            }
        }
        if (eon || porous) m.flags |= native::MATERIAL_EON;
        if (porous) m.flags |= native::MATERIAL_POROUS;
        if (read.get<rdl2::Bool>("thin_geometry", false)) m.flags |= native::MATERIAL_THIN;
        if (!read.get<rdl2::Bool>("casts_caustics", false)) m.flags |= native::MATERIAL_NO_CAUSTICS;
        if (read.get<rdl2::Bool>("physical_layers", false)) m.layers = addPhysicalLayers(object, m);
    } else {
        refuse(type);
        return -1;
    }

    if (m.flags & native::MATERIAL_WALK) {
        const auto& vars = object->getSceneClass().getSceneContext()->getSceneVariables();
        m.meters = vars.get(rdl2::SceneVariables::sSceneScaleKey);
        if (!std::isfinite(m.meters) || m.meters <= 0.f) m.meters = 1.f;
        const shading::DielectricFresnel boundary(1.f, max(m.walkExitIor, 1.f));
        m.walkExitFlux = m.walkExitIor > 1.f
            ? pbr::walkExitFlux(shading::OneMinusRoughFresnel(&boundary, m.walkExitRoughness)) : 1.f;
        mWalkWaves = std::max(mWalkWaves, 10 * mFrame.maxSubsurface);
    }

    if (m.flags & native::MATERIAL_PRESENCE) {
        const auto& vars = object->getSceneClass().getSceneContext()->getSceneVariables();
        mFrame.maxPresence = max(vars.get(rdl2::SceneVariables::sMaxPresenceDepth), 1);
    }

    const int index = mMaterials.size();
    mMaterials.push_back(m);
    return mMaterialIndices[object] = index;
}

void
NativeScene::addLight(const pbr::Light& light, const FrameState& fs)
{
    if (mLightIndices.count(&light)) return;
    const rdl2::Light* object = light.getRdlLight();
    const std::string& type = object->getSceneClass().getName();
    MaterialReader read(*this, object);

    native::Light l = {};
    const Mat4f xform = toFloat(object->get(rdl2::Node::sNodeXformKey, 0.f) * fs.mScene->getWorld2Render());
    Vec3f x(xform.vx.x, xform.vx.y, xform.vx.z), y(xform.vy.x, xform.vy.y, xform.vy.z),
          z(xform.vz.x, xform.vz.y, xform.vz.z);
    const float sx = length(x), sy = length(y);
    if (sx <= 0.f || sy <= 0.f || length(z) <= 0.f) return;
    x = x / sx;
    y = y / sy;
    z = z / length(z);
    l.position = {xform.vw.x, xform.vw.y, xform.vw.z};
    l.image = -1;

    if (type == "EnvLight") {
        l.type = native::LIGHT_ENV;
        l.x = toNative(-z);
        l.y = toNative(-x);
        l.z = toNative(y);
        if (read.get<rdl2::Bool>("sample_upper_hemisphere_only", false)) l.flags |= native::LIGHT_HEMISPHERE;
    } else {
        // These emit along -z
        l.x = toNative(x);
        l.y = toNative(-y);
        l.z = toNative(-z);
        if (type == "MeshLight") {
            std::vector<Vec3f> vertices, endVertices;
            std::vector<Vec2f> st;
            const auto& mesh = static_cast<const pbr::MeshLight&>(light);
            const auto* map = read.get<rdl2::SceneObject*>("map_shader", nullptr);
            const bool mapped = light.getDistribution() || light.getIesData() || map;
            const bool small = !mapped && mesh.getEmitterTriangles(vertices, 128);
            if (!small) {
                refuse("deforming, mapped, empty or large mesh emitter"); // Phase 1 gate.
                vertices.clear();
                if (light.getDistribution() || light.getIesData()) return;
                if (map) {
                    const MaterialReader mapReader(*this, map);
                    if (map->getSceneClass().getName() != "CheckerboardMap" ||
                        mapReader.get<rdl2::Int>("texture_coordinates", 0) != 0) return;
                    if (!mesh.getEmitterVertexData(vertices, endVertices, kNativeMeshTriangleLimit, &st)) return;
                    l.meshMap = mapSlot(map, sWhite).texture;
                    if (l.meshMap >= -1) return;
                } else if (!mesh.getEmitterTriangles(vertices, kNativeMeshTriangleLimit)) {
                    vertices.clear();
                    if (!mesh.getEmitterVertexData(vertices, endVertices, kNativeMeshTriangleLimit, nullptr)) return;
                }
            }
            l.type = native::LIGHT_MESH;
            const char* problem = endVertices.empty() ? packNativeMeshEmitter(vertices, !small, l, mCurves)
                : packNativeMovingEmitter(vertices, endVertices, st, l, mCurves);
            if (problem) {
                refuse(problem);
                return;
            }
        } else if (type == "RectLight" || type == "PortalLight") {
            if (type == "PortalLight") {
                refuse(type); // Phase 1 gate until portal comparisons pass.
                l.flags |= native::LIGHT_PORTAL;
            }
            l.type = native::LIGHT_RECT;
            l.halfWidth = .5f * read.get<rdl2::Float>("width", 1.f) * sx;
            l.halfHeight = .5f * read.get<rdl2::Float>("height", 1.f) * sy;
            l.area = 4.f * l.halfWidth * l.halfHeight;
        } else if (type == "DiskLight" || type == "SphereLight") {
            l.type = type == "DiskLight" ? native::LIGHT_DISK : native::LIGHT_SPHERE;
            l.halfWidth = l.halfHeight = read.get<rdl2::Float>("radius", 1.f) * sx;
            l.area = sPi * l.halfHeight * l.halfHeight;
        } else if (type == "CylinderLight") {
            l.type = native::LIGHT_CYLINDER;
            l.y = toNative(y);
            l.z = toNative(z);
            l.halfWidth = read.get<rdl2::Float>("radius", 1.f) * sx;
            l.halfHeight = .5f * read.get<rdl2::Float>("height", 1.f) * sx;
            if (l.halfWidth <= 0.f || l.halfHeight <= 0.f) return;
            l.area = 4.f * sPi * l.halfWidth * l.halfHeight;
        } else if (type == "DistantLight") {
            l.type = native::LIGHT_DISTANT;
            const float angle = .5f * deg2rad(max(read.get<rdl2::Float>("angular_extent", .53f), sEpsilon));
            const float s = scene_rdl2::math::sin(.5f * angle);
            l.versine = 2.f * s * s;
            l.cosAngle = scene_rdl2::math::cos(angle);
        } else if (type == "SpotLight") {
            const auto& spot = static_cast<const pbr::SpotLight&>(light);
            l.type = native::LIGHT_SPOT;
            l.halfWidth = spot.mLensRadius * sx;
            l.halfHeight = spot.mLensRadiusY * sx;
            l.area = sPi * l.halfWidth * l.halfHeight;
            l.focalDistance = spot.mFocalDistance * sx;
            l.focalRadius = spot.mFocalRadius * sx;
            l.focalRadiusY = spot.mFocalRadiusY * sx;
            l.falloffGradient = spot.mFalloffGradient;
            l.blackLevel = spot.mBlackLevel;
            l.falloff = clamp(read.get<rdl2::Int>("angle_falloff_type", 0), 0, 4);
        } else {
            refuse(type);
            return;
        }
    }
    if (light.isMb()) {
        const Mat4f end = toFloat(object->get(rdl2::Node::sNodeXformKey, 1.f) * fs.mScene->getWorld2Render());
        const float sz = length(asVec3(xform.vz));
        Vec3f a = asVec3(end.vx) / sx, b = asVec3(end.vy) / sy, c = asVec3(end.vz) / sz;
        if (!rigidLightAxes(x, y, z) || !rigidLightAxes(a, b, c)) {
            refuse("non-rigid light motion"); // Phase 1 gate.
            const float scale = uniformLightMotionScale(l, sx, sy, sz, x, y, z, a, b, c, light.getIesData());
            if (!scale) {
                refuse("unsupported non-rigid emitter transform");
                return;
            }
            l.flags |= native::LIGHT_SCALE_MOTION;
            l.motionEndScale = scale;
            a /= scale;
            b /= scale;
            c /= scale;
        }
        // R(open)^T R(close) rotates render-space vectors about the emitter centre.
        Quaternion3f q(x.x*a + y.x*b + z.x*c, x.y*a + y.y*b + z.y*c, x.z*a + y.z*b + z.z*c);
        if (q.r < 0.f) q *= -1.f;
        l.rotation = toNative(Vec3f(q.i, q.j, q.k));
        l.motionCos = q.r;
        l.motionShift = toNative(asVec3(end.vw) - asVec3(xform.vw));
        l.flags |= native::LIGHT_MOVING;
        mFrame.lightMotion = 1;
    }
    if (type != "EnvLight") {
        // Use the profile parsed and normalized by Light::updateIes. Inactive
        // or invalid assets have no data, exactly as on the CPU.
        if (const float* profile = light.getIesData()) {
            const size_t nv = size_t(profile[0]), nh = size_t(profile[1]);
            l.ies = mCurves.size() + 1;
            mCurves.insert(mCurves.end(), profile, profile + 5 + nv + nh + nv * nh);
        }
        const float spread = clamp(read.get<rdl2::Float>("spread", 1.f), 0.f, 1.f);
        l.tanSpread = scene_rdl2::math::tan(max(spread, sEpsilon) * sHalfPi);
        const bool sphere = l.type == native::LIGHT_SPHERE;
        if (read.get<rdl2::Bool>("use_shaping", false)) {
            if (l.type == native::LIGHT_DISTANT || l.type == native::LIGHT_SPOT) refuse("light shaping on " + type);
            l.flags |= native::LIGHT_SHAPED;
            l.focus = max(read.get<rdl2::Float>("emission_focus", 0.f), 0.f);
            l.focusTint = toNative(read.get<rdl2::Rgb>("focus_tint", sBlack));
            l.coneSoftness = saturate(read.get<rdl2::Float>("cone_softness", 0.f));
            l.coneAngle = sphere ? deg2rad(clamp(read.get<rdl2::Float>("cone_angle", 180.f), 0.f, 180.f))
                                 : spread * sHalfPi;
            if (!sphere && spread > 0.f && spread < 1.f) l.flags |= native::LIGHT_SPREAD;
        } else if (spread < 1.f) {
            l.flags |= native::LIGHT_SPREAD;
        }
    }
    if (light.getIsRayTerminator()) l.flags |= native::LIGHT_TERMINATOR;
    l.shadowStart = max(light.getMinShadowDistance(), 0.f);
    l.shadowEnd = max(light.getMaxShadowDistance(), 0.f);
    if (l.shadowStart > 0.f || l.shadowEnd > 0.f) l.flags |= native::LIGHT_SAMPLED_ONLY;
    if (light.getPresenceShadows()) l.flags |= native::LIGHT_PRESENCE_SHADOWS;

    const int sided = read.get<rdl2::Int>("sidedness", 0);
    if (sided == 1) l.flags |= native::LIGHT_REVERSE;
    if (sided == 2) l.flags |= native::LIGHT_TWO_SIDED;
    if ((l.type == native::LIGHT_SPHERE || l.type == native::LIGHT_CYLINDER) && sided > 1) {
        refuse("a two-sided sphere or cylinder light");
    }

    l.radiance = toNative(light.getRadiance());
    l.diffuseScale = light.getLobeMultiplier(true);
    l.specularScale = light.getLobeMultiplier(false);
    l.visibility = light.getVisibilityMask();
    if (light.getIsVisibleInCamera()) l.flags |= native::LIGHT_IN_CAMERA;
    l.shadowColor = toNative(light.getShadowColor());
    l.minShadowDistance = light.getClearRadius();
    l.maxShadowDistance = l.minShadowDistance + light.getClearRadiusFalloffDistance();
    l.shadowCurve = light.getClearRadiusInterpolationType();
    if (l.shadowCurve > 3 && light.getClearRadiusFalloffDistance() > 0.f) refuse("unknown shadow falloff");
    if (!isBlack(light.getShadowColor()) || l.maxShadowDistance > 0.f) l.flags |= native::LIGHT_SAMPLED_ONLY;
    if (!fs.mIntegrator->getEnableShadowing()) l.flags |= native::LIGHT_NO_SHADOW;
    l.id = reinterpret_cast<uint64_t>(object);

    mLightIndices[&light] = mLights.size();
    mLights.push_back(l);
    mLightLabels.push_back(light.getLabelId());
    mLightImages.push_back(light.getDistribution());
}

void
NativeScene::addLights(const FrameState& fs)
{
    const pbr::Scene& scene = *fs.mScene;
    const pbr::LightSet& visible = scene.getVisibleLightSet();
    for (int i = 0; i < visible.getLightCount(); ++i) addLight(*visible.getLight(i), fs);
    mFrame.lightCount = mLights.size();
    for (int i = 0; i < scene.getLightCount(); ++i) {
        if (scene.getLight(i)->isOn()) addLight(*scene.getLight(i), fs);
    }
    if (!resolveNativePortals(mLightIndices, mLights)) refuse("unresolved portal light reference");
}

void
NativeScene::addAssignments(const FrameState& fs)
{
    const rdl2::Layer& layer = *fs.mLayer;
    std::map<std::pair<const pbr::LightPtrList*, std::vector<uint32_t>>, native::Assignment> lists;
    std::map<std::pair<const pbr::LightFilterList*, const pbr::Light*>, uint32_t> chains;
    std::map<const rdl2::TraceSet*, uint32_t> traceSets;
    std::map<const rdl2::Material*, uint32_t> roots;
    NativeFilters compiler(*this);
    mFilters.assign(1, {});             // the first one is an empty chain
    for (int id = 0; id < layer.getAssignmentCount(); ++id) {
        if (rt::kNativeMediaQualified && layer.lookupVolumeShader(id)) mVolumeAssignments.insert(id);
        native::Assignment assignment = {};
        assignment.material = -1;
        const auto part = layer.lookupGeomAndPart(id);
        const pbr::LightPtrList* lights = part.first ? fs.mScene->getLightPtrList(id) : nullptr;
        if (lights) {
            const auto* filters = fs.mScene->getLightFilterLists(id);
            std::vector<uint32_t> indices, filtered;
            bool any = false;
            for (size_t i = 0; i < lights->size(); ++i) {
                const pbr::Light* light = (*lights)[i];
                if (light->hasPortal()) continue;
                const auto index = mLightIndices.find(light);
                if (index == mLightIndices.end()) continue;
                indices.push_back(index->second);
                filtered.push_back(0);
                const pbr::LightFilterList* list = filters && i < filters->size() ? (*filters)[i] : nullptr;
                if (!list || !list->getLightFilterCount()) continue;
                const auto chain = chains.emplace(std::make_pair(list, light), uint32_t(mFilters.size()));
                if (chain.second) {
                    const std::string problem = compiler.add(*list, *light, mFilters, mCurves);
                    for (size_t j = chain.first->second; j < mFilters.size(); ++j) {
                        if (mFilters[j].type != native::LIGHTFILTER_END && (mFilters[j].motion >= 0 || mFilters[j].motion == -2)) mFrame.lightMotion = 1;
                    }
                    if (!problem.empty()) refuse(problem);
                }
                filtered.back() = chain.first->second;
                any = true;
            }
            const auto known = lists.emplace(std::make_pair(lights, filtered), native::Assignment());
            native::Assignment& shared = known.first->second;
            if (known.second) {
                shared.firstLight = mLightLists.size();
                shared.lightCount = indices.size();
                shared.filtered = any;
                mLightLists.insert(mLightLists.end(), indices.begin(), indices.end());
                if (any) mLightLists.insert(mLightLists.end(), filtered.begin(), filtered.end());
            }
            assignment = shared;
            assignment.material = -1;
        }
        if (part.first) {
            const auto* root = layer.lookupMaterial(id);
            assignment.material = addMaterial(root);
            // Selection can alias a child material. Default SSS visibility
            // still uses root identity, just as IntersectionFilters does.
            assignment.root = roots.emplace(root, roots.size()).first->second;
            if (root) {
                const auto* object = MaterialReader(*this, root).get<rdl2::SceneObject*>("sss_trace_set", nullptr);
                if (object) {
                    const auto* set = object->asA<rdl2::TraceSet>();
                    if (!set) {
                        refuse("invalid subsurface trace set");
                    } else {
                        const auto entry = traceSets.emplace(set, mLightLists.size() + 1);
                        assignment.traceSet = entry.first->second;
                        if (entry.second) {
                            const size_t start = mLightLists.size();
                            mLightLists.resize(start + (layer.getAssignmentCount() + 31) / 32);
                            for (int j = 0; j < layer.getAssignmentCount(); ++j) {
                                const auto gp = layer.lookupGeomAndPart(j);
                                if (gp.first && set->getAssignmentId(gp.first, gp.second) >= 0)
                                    mLightLists[start + j / 32] |= 1u << (j % 32);
                            }
                        }
                    }
                }
            }
            const auto* displacement = layer.lookupDisplacement(id);
            assignment.displacement.texture = -1;
            if (displacement && displacement->get(rdl2::Displacement::sAutobump)) {
                assignment.displacement = mapSlot(displacement, sWhite);
                if (assignment.displacement.texture >= -1) refuse("unsupported autobump graph");
            }
            if (assignment.displacement.texture < -1 ||
                (assignment.material >= 0 && mMaterials[assignment.material].fiberRoughness > 0.f)) {
                // Same object-to-render vector transform as shading::Xform.
                assignment.fiberTransform = mCurves.size();
                const auto xform = part.first->getRender2Object().inverse();
                for (const Vec3f& axis : {Vec3f(1,0,0), Vec3f(0,1,0), Vec3f(0,0,1)}) {
                    const Vec3f v = transformVector(xform, axis);
                    mCurves.insert(mCurves.end(), {v.x, v.y, v.z});
                }
            }
            if (!rt::kNativeMediaQualified && layer.lookupVolumeShader(id)) refuse("volumes");
        }
        mAssignments.push_back(assignment);
    }

    // Material light sets intersect the assignment's light list. Compile each set
    // once using indices of the lights that made it into the native scene.
    std::map<const rdl2::LightSet*, uint32_t> lightSets;
    const auto lightSetOffset = [&](const MaterialReader& read, const char* attribute) -> uint32_t {
        const auto* object = read.get<rdl2::SceneObject*>(attribute, nullptr);
        if (!object) return 0;
        const auto* set = object->asA<rdl2::LightSet>();
        if (!set) {
            refuse(std::string("an invalid ") + attribute);
            return 0;
        }
        const auto entry = lightSets.emplace(set, mLightLists.size() + 1);
        if (entry.second) {
            const size_t first = mLightLists.size();
            mLightLists.resize(first + (mLights.size() + 31) / 32);
            for (const auto& light : mLightIndices) {
                if (set->contains(light.first->getRdlLight())) {
                    mLightLists[first + light.second / 32] |= 1u << (light.second % 32);
                }
            }
        }
        return entry.first->second;
    };
    for (const auto& entry : mMaterialIndices) {
        if (entry.second < 0) continue;
        const auto& type = entry.first->getSceneClass().getName();
        if (type != "DwaBaseMaterial" && type != "DwaRefractiveMaterial" && type != "DwaSkinMaterial" && type != "HairMaterial_v3") continue;
        const MaterialReader read(*this, entry.first);
        auto& material = mMaterials[entry.second];
        material.diffuseLightSet = lightSetOffset(read, "diffuse_lightset");
        material.specularLightSet = lightSetOffset(read, "specular_lightset");
    }
    // Children precede their wrappers, even if they are shared by other assignments.
    for (auto& m : mMaterials) {
        if (!m.correctionSource) continue;
        const auto& child = mMaterials[m.correctionSource - 1];
        m.diffuseLightSet = child.diffuseLightSet;
        m.specularLightSet = child.specularLightSet;
    }
}

bool
NativeScene::addMedia(const FrameState& fs, const std::vector<rt::NativeVolumeBox>& boxes)
{
    const auto reject = [&](const char* reason) {
        refuse(reason);
        return false;
    };
    if (boxes.size() > native::kMaxNativeMedia) return reject("too many homogeneous volumes");
    std::set<int> geometryAssignments;
    for (const auto& box : boxes) geometryAssignments.insert(box.assignment);
    if (mVolumeAssignments != geometryAssignments) return reject("unsupported volume geometry");
    if (geometryAssignments.size() != boxes.size()) return reject("overlapping parts of one volume assignment");
    for (const auto& box : boxes) {
        if (!addMedium(fs, box)) return false;
    }
    for (size_t i = 0; i < mMedia.size(); ++i) {
        for (size_t j = i + 1; j < mMedia.size(); ++j) {
            if ((mMedia[i].grid >= 0 || mMedia[j].grid >= 0) &&
                !disjointMediumBounds(mMedia[i], mMedia[j], mVolumeGrids)) {
                return reject("overlapping heterogeneous media");
            }
            // The red channel was up to 0.74% darker than on the CPU, for an unknown reason
            const auto scatters = [](const native::Medium& m) { return m.albedo.x > 0.f || m.albedo.y > 0.f || m.albedo.z > 0.f; };
            if (scatters(mMedia[i]) && scatters(mMedia[j]) &&
                !disjointMediumBounds(mMedia[i], mMedia[j], mVolumeGrids)) {
                return reject("overlapping scattering volumes");
            }
        }
    }
    // The CPU also samples emissive volumes as lights (EmissiveRegion). Without that
    // on the GPU, whatever they illuminate would be too dark.
    const auto positive = [](const auto& c) { return c.x > 0.f || c.y > 0.f || c.z > 0.f; };
    int lit = 0;
    for (const native::Medium& medium : mMedia) if (positive(medium.emission)) lit |= medium.visibility;
    constexpr int surfaces = rdl2::DIFFUSE_REFLECTION | rdl2::DIFFUSE_TRANSMISSION | rdl2::GLOSSY_REFLECTION |
        rdl2::GLOSSY_TRANSMISSION | rdl2::MIRROR_REFLECTION | rdl2::MIRROR_TRANSMISSION;
    bool receiver = (lit & rdl2::PHASE_REFLECTION) &&
        std::any_of(mMedia.begin(), mMedia.end(), [&](const auto& m) { return positive(m.albedo); });
    const rdl2::Layer& layer = *fs.mLayer;
    for (int id = 0; (lit & surfaces) && id < layer.getAssignmentCount() && !receiver; ++id) {
        const auto* material = layer.lookupMaterial(id);
        receiver = material && material->getSceneClass().getName() != "DwaEmissiveMaterial";
    }
    if (receiver) return reject("a volume that lights other objects");
    std::sort(mMedia.begin(), mMedia.end(), [](const auto& a, const auto& b) {
        return a.assignment < b.assignment;
    });
    return true;
}

bool
NativeScene::addMedium(const FrameState& fs, const rt::NativeVolumeBox& box)
{
    const auto reject = [&](const char* reason) {
        refuse(reason);
        return false;
    };
    const rdl2::Layer& layer = *fs.mLayer;
    const auto* shader = layer.lookupVolumeShader(box.assignment);
    if (layer.lookupMaterial(box.assignment) || layer.lookupDisplacement(box.assignment)) {
        return reject("a volume box with a surface assignment");
    }
    const bool bakedExtinction = box.vdb && box.vdb->getBakedExtinctionGrid();
    if (shader->getSceneClass().getName() != "BaseVolume" || shader->isCutout() ||
        (!shader->isHomogenous() && !bakedExtinction)) {
        return reject("a volume shader other than homogeneous BaseVolume");
    }
    const auto& cls = shader->getSceneClass();
    for (auto it = cls.beginAttributes(); it != cls.endAttributes(); ++it) {
        const auto& attr = **it;
        if (attr.isBindable() && shader->getBinding(attr)) {
            const auto& name = attr.getName();
            if (!(bakedExtinction && (name == "attenuation_color" ||
                    name == "attenuation_intensity" || name == "attenuation_factor"))) {
                return reject("a volume shader with map bindings");
            }
        }
    }
    const MaterialReader read(*this, shader);
    const auto densities = read.get<rdl2::FloatVector>("densities", {});
    if (read.get<rdl2::Bool>("use_diffuse_ramp", false) ||
        read.get<rdl2::Bool>("use_attenuation_ramp", false) ||
        densities.size() != 2 || densities[0] != densities[1] || !std::isfinite(densities[0]) ||
        read.get<rdl2::FloatVector>("density_distances", {}) != rdl2::FloatVector{0.f, 1.f} ||
        read.get<rdl2::IntVector>("density_interpolations", {}) != rdl2::IntVector{1, 1} ||
        !std::isfinite(read.get<rdl2::Float>("density_min_depth", 0.f)) ||
        !std::isfinite(read.get<rdl2::Float>("density_max_depth", 0.f))) {
        return reject("a volume shader with depth-dependent coefficients");
    }

    const auto& vars = fs.mRenderContext->getSceneContext().getSceneVariables();
    static_assert(int(rdl2::VolumeOverlapMode::SUM) == native::VOLUME_SUM);
    static_assert(int(rdl2::VolumeOverlapMode::MAX) == native::VOLUME_MAX);
    static_assert(int(rdl2::VolumeOverlapMode::RND) == native::VOLUME_RND);
    const int overlapMode = vars.get(rdl2::SceneVariables::sVolumeOverlapMode);
    if (vars.get(rdl2::SceneVariables::sMaxVolumeDepth) != 1) return reject("more than one volume bounce");
    if (vars.get(rdl2::SceneVariables::sVolumeIndirectSamples) != 0) return reject("indirect volume samples");
    if (vars.get(rdl2::SceneVariables::sVolumeIlluminationSamples) < 1) return reject("no volume light samples");
    if (std::abs(vars.get(rdl2::SceneVariables::sVolumeOpacityThreshold) - 0.995f) > 1e-6f) {
        return reject("a volume opacity threshold other than 0.995");
    }
    if (overlapMode < native::VOLUME_SUM || overlapMode > native::VOLUME_RND) return reject("the volume overlap mode");
    if (vars.get(rdl2::SceneVariables::sPropagateVisibilityBounceType)) {
        return reject("propagated visibility of bounces with a volume");
    }
    // Depth sees an even volume where it gets opaque enough. Ids see through it.
    bool depth = false;
    for (const auto& entry : *fs.mAovSchema) {
        const auto type = entry.type();
        if (type == pbr::AOV_TYPE_STATE_VAR && entry.id() == pbr::AOV_SCHEMA_ID_STATE_DEPTH) depth = true;
        else if (type != pbr::AOV_TYPE_BEAUTY && type != pbr::AOV_TYPE_ALPHA && type != pbr::AOV_TYPE_PRIM_ATTR) {
            return reject("a render output alongside a volume");
        }
    }
    if (depth && (box.vdb || !mMedia.empty())) return reject("depth with a VDB or several volumes");
    const native::Assignment& assignment = mAssignments[box.assignment];
    for (uint32_t i = 0; i < assignment.lightCount; ++i) {
        const auto& light = mLights[mLightLists[assignment.firstLight + i]];
        if (light.flags & (native::LIGHT_SAMPLED_ONLY | native::LIGHT_TERMINATOR)) {
            return reject("unsupported volume light shadow settings");
        }
    }

    // Match Primitive::evalVolumeCoefficients and PathIntegratorVolume for a
    // non-grid primitive: extinction, albedo and temperature inputs are white.
    // With no maps or depth dependence, neither TLS nor ray chord matters.
    shading::Intersection isect;
    const auto* geometry = layer.lookupGeomAndPart(box.assignment).first;
    if (!geometry) return reject("a missing volume geometry assignment");
    isect.init(geometry);
    const shading::State state(&isect);
    const Color extinction = bakedExtinction ? sWhite : (box.vdb
        ? box.vdb->getUniformExtinction() : shader->extinct(nullptr, state, sWhite, 0.f));
    const Color albedo = shader->albedo(nullptr, state, sWhite, 0.f);
    const Color temperature = (shader->getProperties() & rdl2::VolumeShader::IS_EMISSIVE)
        ? sWhite : sBlack;
    const Color emission = shader->emission(nullptr, state, temperature);
    const float g = shader->anisotropy(nullptr, state);
    const auto nonnegative = [](const Color& c) {
        return std::isfinite(c.r) && std::isfinite(c.g) && std::isfinite(c.b) &&
            c.r >= 0.f && c.g >= 0.f && c.b >= 0.f;
    };
    if (bakedExtinction && (shader->getProperties() & rdl2::VolumeShader::IS_SCATTERING)) {
        return reject("a scattering VDB with baked extinction");
    }
    if (!nonnegative(extinction) || !nonnegative(albedo) || !nonnegative(emission) ||
        max(albedo.r, max(albedo.g, albedo.b)) > 1.f || !std::isfinite(g) || std::abs(g) >= 1.f) {
        return reject("invalid homogeneous volume coefficients");
    }
    if (depth) {
        const float threshold = shader->surfaceOpacityThreshold();
        const float rate = luminance(extinction);
        mFrame.volumeSurface = rate > 0.f && threshold < 1.f ? std::max(-std::log(1.f - threshold) / rate, 1e-6f) : 0.f;
    }
    native::Medium medium = {};
    std::copy_n(box.toLocal, 12, medium.toLocal);
    medium.halfSize = {box.halfSize[0], box.halfSize[1], box.halfSize[2]};
    medium.extinction = toNative(extinction);
    medium.albedo = toNative(albedo);
    medium.emission = toNative(emission);
    medium.g = g;
    medium.visibility = box.visibility;
    medium.assignment = box.assignment;
    medium.grid = -1;
    medium.temperatureGrid = -1;
    medium.extinctionGrid = -1;
    if (box.vdb) {
        const auto* reason = packNativeDensity(*box.vdb, vars, medium, mVolumeGrids);
        if (reason) return reject(reason);
    }
    medium.planeOffset = uint32_t(mVolumeGrids.size());
    medium.planeCount = uint32_t(box.planes.size() / 4);
    mVolumeGrids.insert(mVolumeGrids.end(), box.planes.begin(), box.planes.end());
    mMedia.push_back(medium);
    mFrame.mediumCount = uint32_t(mMedia.size());
    mFrame.volumeSamples = vars.get(rdl2::SceneVariables::sVolumeIlluminationSamples);
    mFrame.volumeOverlapMode = uint32_t(overlapMode);
    return true;
}

void
NativeScene::addLightPaths(const FrameState& fs, const std::vector<int>& expressions)
{
    using namespace lpe;
    if (expressions.size() > 32) return refuse("more than 32 light path outputs");

    // The GPU knows the labels of lights, not those of materials and their parts
    std::set<std::string> known;
    for (const auto& light : mLightIndices) known.insert(light.first->getRdlLight()->get(rdl2::Light::sLabel));
    const auto& outputs = *fs.mRenderContext->getRenderOutputDriver();
    for (unsigned i = 0; i < outputs.getNumberOfRenderOutputs(); ++i) {
        const rdl2::RenderOutput* output = outputs.getRenderOutput(i);
        const bool visibility = output->getResult() == rdl2::RenderOutput::RESULT_VISIBILITY_AOV;
        if (!visibility && output->getResult() != rdl2::RenderOutput::RESULT_LIGHT_AOV) continue;
        const std::string text = visibility ? output->getVisibilityAov() : output->getLpe();
        for (size_t at = text.find('\''); at != std::string::npos;) {
            const size_t end = text.find('\'', at + 1);
            if (end == std::string::npos) break;
            if (!known.count(text.substr(at + 1, end - at - 1))) {
                return refuse("light path outputs of material labels");
            }
            at = text.find('\'', end + 1);
        }
    }

    const pbr::LightAovs& machine = *fs.mLightAovs;
    const uint32_t row = native::LIGHT_PATH_EVENTS + mLights.size() + 1;
    std::map<int, uint32_t> rows;       // state of the machine to row
    std::vector<int> states(1, -1);     // and back. The first is the dead end
    const auto rowOf = [&](int state) -> uint32_t {
        if (state < 0) return 0;
        const auto found = rows.emplace(state, uint32_t(states.size()));
        if (found.second) states.push_back(state);
        return found.first->second;
    };
    const auto layersOf = [&](int state) {
        uint32_t mask = 0;
        for (size_t i = 0; i < expressions.size(); ++i) {
            if (machine.accepts(state, expressions[i])) mask |= 1u << i;
        }
        return mask;
    };

    std::vector<uint32_t> table(row, 0);
    mFrame.lightPathStart = rowOf(machine.transition(StateMachine::sInitialStateId, EVENT_TYPE_CAMERA,
                                                     EVENT_SCATTERING_TYPE_NONE, sNoLabel));
    for (size_t at = 1; at < states.size(); ++at) {
        if (at > 4096) return refuse("very complicated light path outputs");
        const int state = states[at];
        const auto scatter = [&](EventType event, EventScatteringType how) {
            table.push_back(rowOf(machine.transition(state, event, how, sNoLabel)));
        };
        for (EventType event : {EVENT_TYPE_REFLECTION, EVENT_TYPE_TRANSMISSION}) {
            scatter(event, EVENT_SCATTERING_TYPE_DIFFUSE);
            scatter(event, EVENT_SCATTERING_TYPE_GLOSSY);
            scatter(event, EVENT_SCATTERING_TYPE_MIRROR);
        }
        scatter(EVENT_TYPE_TRANSMISSION, EVENT_SCATTERING_TYPE_STRAIGHT);
        for (int label : mLightLabels) {
            table.push_back(layersOf(machine.transition(state, EVENT_TYPE_LIGHT, EVENT_SCATTERING_TYPE_NONE, label)));
        }
        table.push_back(layersOf(machine.transition(state, EVENT_TYPE_EMISSION, EVENT_SCATTERING_TYPE_NONE, sNoLabel)));
    }
    mFrame.lightPathRow = row;
    mFrame.lightPathTable = mLightLists.size();
    mLightLists.insert(mLightLists.end(), table.begin(), table.end());
}

void
NativeScene::addLayers(const FrameState& fs)
{
    using namespace pbr;
    mFrame.layerFloats = 0;
    bool motion = false;
    uint32_t attributeFloats = 0;
    std::vector<int> expressions;
    for (const auto& entry : *fs.mAovSchema) {
        native::Layer layer = {};
        layer.channels = entry.numChannels();
        layer.offset = mFrame.layerFloats;
        mFrame.layerFloats += layer.channels;
        switch (entry.filter()) {
        case AOV_FILTER_AVG:
        case AOV_FILTER_SUM: layer.filter = native::FILTER_SUM; break;
        case AOV_FILTER_MIN: layer.filter = native::FILTER_MIN; layer.fallback = pos_inf; break;
        case AOV_FILTER_MAX: layer.filter = native::FILTER_MAX; layer.fallback = neg_inf; break;
        case AOV_FILTER_CLOSEST: layer.filter = native::FILTER_CLOSEST; break;
        case AOV_FILTER_FORCE_CONSISTENT_SAMPLING:
            if (entry.type() == AOV_TYPE_STATE_VAR || entry.type() == AOV_TYPE_PRIM_ATTR) {
                layer.filter = native::FILTER_FIRST_SAMPLES;
                mFrame.samplesPerPixel = fs.mRenderContext->getNumConsistentSamples();
                refuse("an unusual pixel filter on a render output");
                break;
            }
            [[fallthrough]];
        default: refuse("an unusual pixel filter on a render output"); break;
        }

        const AovType type = entry.type();
        if (type == AOV_TYPE_BEAUTY || type == AOV_TYPE_ALPHA) {
            layer.source = native::LAYER_ZERO;      // the film fills these
        } else if (type == AOV_TYPE_PRIM_ATTR) {
            layer.source = native::LAYER_ATTRIBUTE;
            layer.attribute = attributeFloats;
            attributeFloats += layer.channels;
            if (layer.channels > 3) refuse("a render output with more than three channels");
            mAttributeKeys.push_back(aovToGeomIndex(entry.id()));
            mAttributeMissing.push_back(layer.fallback);
        } else if (type == AOV_TYPE_STATE_VAR) {
            switch (entry.id()) {
            case AOV_SCHEMA_ID_STATE_P: layer.source = native::LAYER_POSITION; break;
            case AOV_SCHEMA_ID_STATE_WP: layer.source = native::LAYER_WORLD_POSITION; break;
            case AOV_SCHEMA_ID_STATE_NG: layer.source = native::LAYER_NG; break;
            case AOV_SCHEMA_ID_STATE_N: layer.source = native::LAYER_N; break;
            case AOV_SCHEMA_ID_STATE_ST: layer.source = native::LAYER_ST; break;
            case AOV_SCHEMA_ID_STATE_DPDS: layer.source = native::LAYER_DPDS; break;
            case AOV_SCHEMA_ID_STATE_DPDT: layer.source = native::LAYER_DPDT; break;
            case AOV_SCHEMA_ID_STATE_DSDX: layer.source = native::LAYER_DSDX; break;
            case AOV_SCHEMA_ID_STATE_DSDY: layer.source = native::LAYER_DSDY; break;
            case AOV_SCHEMA_ID_STATE_DTDX: layer.source = native::LAYER_DTDX; break;
            case AOV_SCHEMA_ID_STATE_DTDY: layer.source = native::LAYER_DTDY; break;
            case AOV_SCHEMA_ID_WIREFRAME: layer.source = native::LAYER_WIRE; mFrame.wire = 1; break;
            case AOV_SCHEMA_ID_STATE_MOTION: layer.source = native::LAYER_MOTION; motion = true; break;
            case AOV_SCHEMA_ID_STATE_DEPTH: layer.source = native::LAYER_DEPTH; break;
            default: refuse("an unsupported surface state output"); break;
            }
        } else if (type == AOV_TYPE_MATERIAL_AOV) {
            const auto* material = fs.mMaterialAovs->getEntry(entry.id());
            if (!material) return refuse("unknown material output");
            if (material->mLpeSchemaId != AOV_SCHEMA_ID_UNKNOWN) return refuse("material outputs with a light path");
            // Aliases can share a schema ID, so check the request on every output.
            const auto& outputs = *fs.mRenderContext->getRenderOutputDriver();
            for (unsigned i = 0; i < outputs.getNumberOfRenderOutputs(); ++i) {
                const auto* output = outputs.getRenderOutput(i);
                if (output->getResult() == rdl2::RenderOutput::RESULT_MATERIAL_AOV &&
                    output->getMaterialAovSecondaryRays()) return refuse("secondary material outputs");
            }
            if (!material->mLabelIndices.empty()) return refuse("material outputs of lobe labels");

            using Property = MaterialAovs::Entry::Property;
            using Lobe = shading::BsdfLobe;
            const auto property = material->property();
            const int flags = material->mLobeFlags;
            if (property == Property::Emission) {
                layer.source = native::LAYER_EMISSION;
            } else if (property == Property::Radius) {
                layer.source = native::LAYER_SS_RADIUS;
            } else if (material->mSubsurface && flags == Lobe::NONE) {
                switch (property) {
                case Property::Color: layer.source = native::LAYER_SS_COLOR; break;
                case Property::Normal: layer.source = native::LAYER_SS_NORMAL; break;
                case Property::Matte: layer.source = native::LAYER_SS_MATTE; break;
                default: return refuse("unsupported subsurface material output");
                }
            } else {
                const int category = flags & Lobe::ALL_LOBES;
                if (material->mSubsurface ||
                    (category != Lobe::DIFFUSE && category != Lobe::GLOSSY && category != Lobe::MIRROR)) {
                    return refuse("unsupported material output selector");
                }
                switch (property) {
                case Property::Albedo: layer.source = native::LAYER_ALBEDO; break;
                case Property::Color: layer.source = native::LAYER_LOBE_COLOR; break;
                case Property::Matte: layer.source = native::LAYER_LOBE_MATTE; break;
                case Property::Normal: layer.source = native::LAYER_LOBE_NORMAL; break;
                case Property::Roughness:
                    if (category == Lobe::DIFFUSE) {
                        if (!mPhysicalLayers.empty()) refuse("diffuse roughness through physical layers");
                        refuse("diffuse roughness material output");
                    }
                    layer.source = native::LAYER_LOBE_ROUGHNESS;
                    break;
                default: return refuse("unsupported material output property");
                }
                layer.attribute = (flags & Lobe::REFLECTION ? 1u : 0u) |
                                  (flags & Lobe::TRANSMISSION ? 2u : 0u) |
                                  (category == Lobe::DIFFUSE ? 4u : category == Lobe::GLOSSY ? 8u : 16u);
            }
            const bool matte = layer.source == native::LAYER_LOBE_MATTE || layer.source == native::LAYER_SS_MATTE;
            const unsigned channels = matte ? 1u : layer.source == native::LAYER_LOBE_ROUGHNESS ? 2u : 3u;
            if (layer.channels != channels || layer.filter != native::FILTER_SUM) {
                return refuse("unsupported material output channels or filter");
            }

            const auto& geomLabels = material->mGeomLabelIndices;
            const auto& materialLabels = material->mMaterialLabelIndices;
            if (!geomLabels.empty() || !materialLabels.empty()) {
                const auto& assignments = *fs.mLayer;
                const int count = assignments.getAssignmentCount();
                const size_t start = mLightLists.size();
                layer.assignmentMask = start + 1;
                mLightLists.resize(start + (count + 31) / 32);
                for (int id = 0; id < count; ++id) {
                    const auto* geometry = assignments.lookupGeomAndPart(id).first;
                    const auto* root = assignments.lookupMaterial(id);
                    if (!geometry || !root) continue;
                    if (!geomLabels.empty()) {
                        const auto& label = geometry->get(rdl2::Geometry::sLabel);
                        if (label.empty() || std::find(geomLabels.begin(), geomLabels.end(),
                            fs.mMaterialAovs->getGeomLabelIndex(label)) == geomLabels.end()) continue;
                    }
                    if (!materialLabels.empty()) {
                        const auto& label = root->get(rdl2::Material::sLabel);
                        if (label.empty() || std::find(materialLabels.begin(), materialLabels.end(),
                            fs.mMaterialAovs->getMaterialLabelIndex(label)) == materialLabels.end()) continue;
                    }
                    mLightLists[start + id / 32] |= 1u << (id % 32);
                }
            }
        } else if (type == AOV_TYPE_LIGHT_AOV) {
            layer.source = native::LAYER_LIGHT_PATH;
            layer.attribute = expressions.size();
            expressions.push_back(entry.id());
            if (layer.filter != native::FILTER_SUM || layer.channels > 3) {
                refuse("an unusual pixel filter on a light path output");
            }
            if (entry.lpePrefixFlags() == AovSchema::sLpePrefixUnoccluded) {
                if (layer.attribute < 32) mFrame.unoccludedMask |= 1u << layer.attribute;
            } else if (entry.lpePrefixFlags() != AovSchema::sLpePrefixNone) refuse("unknown light path prefix");
        } else if (type == AOV_TYPE_VISIBILITY_AOV) {
            if (layer.channels != 2 || layer.filter != native::FILTER_SUM) refuse("visibility output filter");
            layer.source = native::LAYER_VISIBILITY;
            layer.attribute = expressions.size();
            if (layer.attribute < 32) mFrame.visibilityMask |= 1u << layer.attribute;
            expressions.push_back(entry.id());
        } else {
            refuse("unknown render output");
        }
        mLayers.push_back(layer);
    }
    mFrame.layerCount = mLayers.size();
    if (!expressions.empty()) addLightPaths(fs, expressions);
    mFrame.deepOffset = 0;
    if (fs.mRequiresDeepBuffer) {
        if (const char* reason = unsupportedNativeDeep(fs, mFrame)) refuse(reason);
        mFrame.deepVolumeEnabled = !mVolumeAssignments.empty();
        if (mFrame.deepVolumeEnabled) {
            if (const char* reason = unsupportedNativeDeepVolume(fs)) refuse(reason);
        }
        if (!kNativeDeepQualified) refuse("deep images");
    }
    mFrame.cryptomatteAttribute = -1;
    mFrame.cryptomatteSettings = 0;
    if (fs.mRequiresCryptomatteBuffer) {
        const auto& vars = fs.mRenderContext->getSceneContext().getSceneVariables();
        const auto& names = vars.get(rdl2::SceneVariables::sDeepIDAttributeNames);
        const auto& outputs = *fs.mRenderContext->getRenderOutputDriver();
        const bool multiPresence = vars.get(rdl2::SceneVariables::sCryptomatteMultiPresence);
        bool fragments = multiPresence;
        for (unsigned i = 0; i < outputs.getNumberOfRenderOutputs(); ++i) {
            const rdl2::RenderOutput* output = outputs.getRenderOutput(i);
            if (output->getResult() != rdl2::RenderOutput::RESULT_CRYPTOMATTE) continue;
            if (output->cryptomatteHasExtraOutput() || output->getCryptomatteRecordReflected() ||
                output->getCryptomatteRecordRefracted()) refuse("more than ids in Cryptomatte");
            if (unsupportedNativeCryptomatte(*output)) refuse("unsupported Cryptomatte fragment channels");
            fragments |= output->getCryptomatteOutputPositions() || output->getCryptomatteOutputNormals();
        }
        if (vars.get(rdl2::SceneVariables::sCryptomatteMultiPresence)) refuse("Cryptomatte by presence layer");
        if (names.empty()) {
            refuse("Cryptomatte without an id attribute");
        } else {
            mFrame.cryptomatteAttribute = attributeFloats;
            mFrame.cryptomatteOffset = mFrame.layerFloats;
            mFrame.layerFloats += 2 * native::kCryptomatteIds;
            if (fragments) {
                if (mFrame.maxPresence && hasNativeCryptomatteRayEpsilon(*fs.mLayer)) {
                    refuse("custom ray epsilon with Cryptomatte presence traversal");
                }
                mFrame.cryptomatteSettings = appendNativeCryptomatteSettings(mCurves, vars, multiPresence);
                mFrame.layerFloats = mFrame.cryptomatteOffset + native::kCryptomatteFragmentBufferFloats;
            }
            mAttributeKeys.push_back(shading::TypedAttributeKey<float>(names.front()).getIndex());
            mAttributeMissing.push_back(pos_inf);
        }
    }
    // Finalize shader attribute offsets after AOV and matte destinations.
    // Separate missing values from explicit zero and retain bound defaults.
    if (mFrame.cryptomatteAttribute >= 0) ++attributeFloats;
    if (fs.mRequiresDeepBuffer) {
        setupNativeDeep(fs, mFrame, mLayers, mAttributeKeys, mAttributeMissing, attributeFloats);
    }
    std::map<int, uint32_t> offsets;
    for (auto& op : mMapInstructions) {
        if (op.operation != native::MAP_PRIMVAR) continue;
        const auto inserted = offsets.emplace(op.colorA, attributeFloats);
        if (inserted.second) {
            mAttributeKeys.push_back(op.colorA);
            mAttributeMissing.push_back(pos_inf);
            attributeFloats += op.colorB;
        }
        op.colorA = inserted.first->second;
    }
    auto resolve = [&](int& key, uint32_t width = 1) {
        if (key < 0) return;
        const auto slot = offsets.emplace(key, attributeFloats);
        if (slot.second) {
            mAttributeKeys.push_back(key);
            mAttributeMissing.push_back(pos_inf);
            attributeFloats += width;
        }
        key = slot.first->second;
    };
    mFrame.glitterRefP = mFrame.glitterRefN = -1;
    if (std::any_of(mGlitterData.begin(), mGlitterData.end(), [](const auto& data) { return data.space == 5; })) {
        mFrame.glitterRefP = shading::StandardAttributes::sRefP;
        mFrame.glitterRefN = shading::StandardAttributes::sRefN;
        resolve(mFrame.glitterRefP, 3);
        resolve(mFrame.glitterRefN, 3);
    }
    for (auto& a : mAdjustments) {
        for (auto& i : a.specular) resolve(i);
        for (auto& i : a.roughness) resolve(i);
        for (auto& i : a.presence) resolve(i);
        for (int j = 0; j < 4; ++j) resolve(a.color[j], j == 3 ? 3 : 1);
    }
    resolveInstanceMapAttributes(attributeFloats);
    mFrame.motionOutput = motion;
    if (motion) {
        if (mFrame.shutterDuration == 0.f) refuse("motion vectors with a zero shutter interval");
    }
    if (fs.mRequiresHeatMap) {
        mFrame.heatMapOffset = ++mFrame.layerFloats;
        refuse("the heat map");
    }
    if (fs.mDisplayFilterCount) refuse("display filters");
}

void
NativeScene::addCamera(const FrameState& fs)
{
    const pbr::Camera& camera = *fs.mScene->getCamera();
    const auto& cameraType = camera.getRdlCamera()->getSceneClass().getName();
    mFrame.orthographic = cameraType == "OrthographicCamera";
    const bool projective = mFrame.orthographic || cameraType == "PerspectiveCamera";
    if (!projective) {
        refuse(camera.getRdlCamera()->getSceneClass().getName()); // Phase 1 gate.
        if (const char* problem = packNativeCameraProjection(camera, mFrame, mCurves)) {
            refuse(problem);
            return;
        }
    }
    const auto* perspective = projective ? &static_cast<const pbr::ProjectiveCamera&>(camera) : nullptr;

    const Mat4f& toRender = camera.getCamera2Render();
    const auto axis = [&](int i) { return Vec3f(toRender[i][0], toRender[i][1], toRender[i][2]); };
    const Vec3f backward = axis(2);

    // The middle of the lens sees raster positions on a plane one unit away
    Vec3f eye;
    const auto through = [&](float px, float py, float time) {
        mcrt_common::RayDifferential ray;
        perspective->createPinholeRay(&ray, px, py, time);
        // Put both projection endpoints in the open frame. Keep the
        // rigid camera motion separate from raster interpolation.
        if (mFrame.orthographic) {
            Vec3f origin = ray.getOrigin();
            if (time != 0.f) origin = transformPoint(camera.computeCamera2Render(time).inverse() * toRender, origin);
            return origin - axis(3);
        }
        if (time == 0.f) eye = ray.getOrigin();
        Vec3f d = ray.getDirection();
        if (time != 0.f) d = transformVector(camera.computeCamera2Render(time).inverse() * toRender, d);
        return d / -dot(d, backward);
    };
    if (projective && camera.getIsDofEnabled()) {
        // Reuse the CPU lens vertices or the level-zero nearest-filter image
        // density. ProjectiveCamera uses sampleLens for position only.
        const auto& lens = perspective->getLensDistribution();
        mFrame.apertureOffset = mCurves.size();
        if (const auto* image = lens.image()) {
            const int w = image->getWidth(), h = image->getHeight();
            if (w <= 0 || h <= 0 || uint64_t(w) * h > 16777216) {
                refuse("invalid aperture image or more than 16M texels");
                if (const char* problem = packNativeLargeAperture(*image, mFrame, mCurves)) {
                    refuse(problem);
                    return;
                }
            } else {
                mFrame.apertureWidth = w;
                mFrame.apertureHeight = h;
                mCurves.resize(mCurves.size() + h + 1 + size_t(h) * (w + 1));
                float* rows = mCurves.data() + mFrame.apertureOffset;
                double total = 0.;
                for (int y = 0; y < h; ++y) {
                    float* line = rows + h + 1 + size_t(y) * (w + 1);
                    double sum = 0.;
                    for (int x = 0; x < w; ++x) {
                        sum += image->pdf((x + .5f) / w, (y + .5f) / h, 0.f, pbr::TEXTURE_FILTER_NEAREST);
                        line[x + 1] = float(sum);
                    }
                    if (sum > 0.) for (int x = 1; x <= w; ++x) line[x] /= float(sum);
                    total += sum;
                    rows[y + 1] = float(total);
                }
                if (!(total > 0.) || !std::isfinite(total)) {
                    refuse("invalid aperture density");
                    return;
                }
                for (int y = 1; y <= h; ++y) rows[y] /= float(total);
            }
        } else if (lens.polygonSize()) {
            mFrame.apertureSides = lens.polygonSize();
            for (int i = 0; i < lens.polygonSize(); ++i) {
                const auto& v = lens.vertices()[i];
                mCurves.insert(mCurves.end(), {v.x, v.y});
            }
        }
        mFrame.lensRadius = perspective->getDofLensRadius();
        mFrame.focusDistance = perspective->getDofFocusDistance();
    }
    const float w = fs.mWidth, h = fs.mHeight;
    const Mat4f projection = projective ? perspective->computeCamera2Screen(0.f) : Mat4f(one);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) mFrame.projection[4 * r + c] = projection[c][r == 2 ? 3 : r];
    }
    mFrame.shutterDuration = camera.getRdlCamera()->get(rdl2::Camera::sMbShutterCloseKey) -
                             camera.getRdlCamera()->get(rdl2::Camera::sMbShutterOpenKey);
    mFrame.cameraFlags = 0;
    mFrame.shutterBias = camera.getShutterBias();
    if (camera.getMotionBlur()) {
        const Mat4f close = projective ? perspective->computeCamera2Screen(1.f) : projection;
        if (projection != close) {
            if (mFrame.orthographic) refuse("animated orthographic projection");
            mFrame.animatedProjection = 1;
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 4; ++c)
                    mFrame.projectionDelta[4 * r + c] = close[c][r == 2 ? 3 : r] - mFrame.projection[4 * r + c];
            }
        }
        // Interpolate in shutter-open camera space, like Camera::computeCamera2Render.
        const Mat4f delta = camera.computeCamera2Render(1.f) * camera.getRender2Camera();
        const Mat4f inverse = toRender * camera.computeRender2Camera(1.f);
        Quaternion3f q(asVec3(delta.vx), asVec3(delta.vy), asVec3(delta.vz));
        if (q.r < 0.f) q *= -1.f;
        const Vec3f rotation(q.i, q.j, q.k);
        if (!isZero(length(rotation)) || !isZero(length(asVec3(delta.vw)))) {
            mFrame.cameraFlags = 1;
            mFrame.cameraRotation = toNative(rotation);
            mFrame.cameraCos = q.r;
            mFrame.cameraShift = toNative(asVec3(delta.vw));
            mFrame.inverseShift = toNative(asVec3(inverse.vw));
        }
    }
    const Vec3f origin = projective ? through(0.f, 0.f, 0.f) : Vec3f(zero);
    const Vec3f right = projective ? (through(w, 0.f, 0.f) - origin) / w : Vec3f(zero);
    const Vec3f up = projective ? (through(0.f, h, 0.f) - origin) / h : Vec3f(zero);
    mFrame.cameraCenter = toNative(axis(3));
    if (mFrame.orthographic || !projective) eye = axis(3);
    if (!projective) {
        mFrame.closeThrough = {camera.getRegionToApertureOffsetX(), camera.getRegionToApertureOffsetY(), 0.f};
        mFrame.closePixelAngle = 1.f / std::sqrt(float(max(1u, fs.mMaxSamplesPerPixel)));
    }
    if (mFrame.animatedProjection) {
        const Vec3f corner = through(0.f, 0.f, 1.f);
        const Vec3f dx = (through(w, 0.f, 1.f) - corner) / w;
        mFrame.closeThrough = toNative(corner);
        mFrame.closeRight = toNative(dx);
        mFrame.closeUp = toNative((through(0.f, h, 1.f) - corner) / h);
        mFrame.closePixelAngle = length(dx) / std::sqrt(float(max(1u, fs.mMaxSamplesPerPixel)));
    }
    mFrame.eye = toNative(eye);
    mFrame.through = toNative(origin);
    mFrame.right = toNative(right);
    mFrame.up = toNative(up);
    mFrame.viewX = toNative(axis(0));
    mFrame.viewY = toNative(axis(1));
    mFrame.viewZ = toNative(backward);
    // MoonRay narrows ray differentials with the sample count
    mFrame.pixelAngle = length(right) / scene_rdl2::math::sqrt(float(max(1u, fs.mMaxSamplesPerPixel)));
    mFrame.nearPlane = camera.getNear();
    mFrame.farPlane = camera.getFar();
    toRows(toFloat(fs.mScene->getRender2World()), mFrame.cameraToWorld);
    toRows(toFloat(fs.mScene->getWorld2Render()), mFrame.worldToRender);

    if (dynamic_cast<const pbr::BoxPixelFilter*>(fs.mPixelFilter)) mFrame.filterType = 0;
    else if (dynamic_cast<const pbr::CubicBSplinePixelFilter*>(fs.mPixelFilter)) mFrame.filterType = 1;
    else if (dynamic_cast<const pbr::QuadraticBSplinePixelFilter*>(fs.mPixelFilter)) mFrame.filterType = 2;
    else if (const auto* filter = dynamic_cast<const pbr::ShapedPixelFilter*>(fs.mPixelFilter)) {
        const auto& cdf = filter->cumulativeWeights();
        mFrame.filterType = 3;
        mFrame.filterCdf = mCurves.size();
        mFrame.filterBins = cdf.size() - 1;
        mCurves.insert(mCurves.end(), cdf.begin(), cdf.end());
    } else refuse("an unknown pixel filter");
    mFrame.filterWidth = fs.mPixelFilter->getDesiredFootprint();
}

bool
NativeScene::update(const FrameState& fs)
{
    *this = NativeScene();

    const auto& scene = fs.mRenderContext->getSceneContext();
    const auto& vars = scene.getSceneVariables();
    mFrame.width = fs.mWidth;
    mFrame.height = fs.mHeight;
    mFrame.frameNumber = vars.get(rdl2::SceneVariables::sLockFrameNoise) ? 0
        : unsigned(vars.get(rdl2::SceneVariables::sFrameKey));
    const auto squared = [&](const rdl2::AttributeKey<rdl2::Int>& key) {
        const int n = max(0, vars.get(key));
        return uint32_t(n * n);
    };
    mFrame.splits = max(1u, squared(rdl2::SceneVariables::sBsdfSamplesSqrt));
    mFrame.lightSamples = squared(rdl2::SceneVariables::sLightSamplesSqrt);
    mFrame.maxDepthOrPreviewMode = clamp(vars.get(rdl2::SceneVariables::sMaxDepth), 0, 250);
    mFrame.maxDiffuse = clamp(vars.get(rdl2::SceneVariables::sMaxDiffuseDepth), 0, 250);
    mFrame.maxGlossy = clamp(vars.get(rdl2::SceneVariables::sMaxGlossyDepth), 0, 250);
    mFrame.maxMirror = clamp(vars.get(rdl2::SceneVariables::sMaxMirrorDepth), 0, 250);
    mFrame.maxHair = clamp(vars.get(rdl2::SceneVariables::sMaxHairDepth), 0, 250);
    const int root = clamp(vars.get(rdl2::SceneVariables::sBssrdfSamplesSqrt), 0, 9);
    mFrame.legacyTrials = std::max(2, root * root);
    mFrame.maxSubsurface = clamp(vars.get(rdl2::SceneVariables::sMaxSubsurfacePerPath), 0, 250);
    if (!vars.get(rdl2::SceneVariables::sEnableSSS)) mFrame.maxSubsurface = 0;
    mFrame.roughnessClamp = vars.get(rdl2::SceneVariables::sRoughnessClampingFactor);
    mFrame.clampValue = vars.get(rdl2::SceneVariables::sSampleClampingValue);
    mFrame.clampDepth = max(0, vars.get(rdl2::SceneVariables::sSampleClampingDepth));
    mFrame.rouletteThreshold = vars.get(rdl2::SceneVariables::sRussianRouletteThreshold);
    mFrame.shadowFix = int(fs.mShadowTerminatorFix);

    if (fs.mPixelSampleMap) refuse("a sample map");
    // Match PathIntegrator's texture-only differential adjustment. Keep
    // geometry, diffusion and camera ray cones independent of texture blur.
    const float resolution = vars.get(rdl2::SceneVariables::sResKey);
    if (!(resolution > 0.f)) refuse("non-positive resolution scale");
    setNativeSampleDifferentials(mFrame, fs.mMaxSamplesPerPixel, fs.mTextureBlur, resolution);
    mFastPreview = fs.mRenderMode == RenderMode::PROGRESSIVE_FAST;
    if (mFastPreview) {
        mFrame.maxDepthOrPreviewMode = nativePreviewMode(fs.mFastMode);
        if (mFrame.maxDepthOrPreviewMode == native::PREVIEW_INVALID) refuse("invalid fast preview output");
        refuse("the fast preview mode");
    }
    if (fs.mRenderMode != RenderMode::BATCH && fs.mRenderMode != RenderMode::PROGRESSIVE) {
        refuse("checkpoints and real-time mode");
    }
    if (fs.mRenderMode == RenderMode::PROGRESS_CHECKPOINT &&
        (fs.mSamplingMode != SamplingMode::UNIFORM || fs.mCheckpointMode != CheckpointMode::QUALITY_BASED))
        refuse("nonuniform or time-based native checkpoints");
    if (scene.getResumeRender()) refuse("resumed renders");
    if (fs.mNumRenderNodes > 1) refuse("several render machines");
    if (fs.mSimulationMode) refuse("the path visualizer");

    addCamera(fs);
    addLights(fs);
    addAssignments(fs);
    addLayers(fs);
    return mObstacles.empty();
}

namespace {

uint32_t
packNormal(Vec3f n)
{
    const float sum = scene_rdl2::math::abs(n.x) + scene_rdl2::math::abs(n.y) + scene_rdl2::math::abs(n.z);
    if (!(sum > 0.f) || !scene_rdl2::math::isfinite(sum)) return 0;
    n = n / sum;
    float x = n.x, y = n.y;
    if (n.z < 0.f) {
        x = (1.f - scene_rdl2::math::abs(n.y)) * (n.x >= 0.f ? 1.f : -1.f);
        y = (1.f - scene_rdl2::math::abs(n.x)) * (n.y >= 0.f ? 1.f : -1.f);
    }
    const auto half = [](float v) {
        return uint32_t(uint16_t(int16_t(std::round(clamp(v, -1.f, 1.f) * 32767.f))));
    };
    return half(x) | half(y) << 16;
}

/// The value of an attribute at a point, or infinity as the render outputs have it
void
readAttribute(int index, float missing, const shading::Intersection& isect, float* out)
{
    const shading::AttributeKey key(index);
    const bool given = isect.isProvided(key);
    switch (key.getType()) {
    case rdl2::TYPE_INT:
        out[0] = given ? float(isect.getAttribute(shading::TypedAttributeKey<int>(key))) : missing;
        break;
    case rdl2::TYPE_FLOAT:
        out[0] = given ? isect.getAttribute(shading::TypedAttributeKey<float>(key)) : missing;
        break;
    case rdl2::TYPE_VEC2F: {
        const Vec2f v = given ? isect.getAttribute(shading::TypedAttributeKey<Vec2f>(key)) : Vec2f(missing);
        out[0] = v.x; out[1] = v.y;
        break;
    }
    case rdl2::TYPE_VEC3F: {
        const Vec3f v = given ? isect.getAttribute(shading::TypedAttributeKey<Vec3f>(key)) : Vec3f(missing);
        out[0] = v.x; out[1] = v.y; out[2] = v.z;
        break;
    }
    default: {
        const Color v = given ? isect.getAttribute(shading::TypedAttributeKey<rdl2::Rgb>(key)) : Color(missing);
        out[0] = v.r; out[1] = v.g; out[2] = v.b;
    }
    }
}

} // anonymous namespace

uint32_t
NativeScene::extraFeatures() const
{
    uint32_t extra = mMedia.empty() ? 0u : native::EXTRA_MEDIA;
    if (mMedia.size() > 1) extra |= native::EXTRA_MEDIA_OVERLAP;
    for (const auto& medium : mMedia) {
        if (medium.grid >= 0) extra |= native::EXTRA_VDB_MEDIUM;
        if (medium.planeCount) extra |= native::EXTRA_CONVEX_MEDIA;
    }
    extra |= mToonData.empty() ? 0u : native::EXTRA_TOON;
    if (std::any_of(mMapInstructions.begin(), mMapInstructions.end(), [](const auto& op) {
            return op.operation == native::MAP_TOON_FEATURE;
        })) extra |= native::EXTRA_GLITTER;
    if (!mGlitterData.empty()) extra |= native::EXTRA_GLITTER;
    for (const auto& material : mMaterials) {
        if (!material.backMaterial && (material.usdIor.texture != -1 || material.usdMappedOpacityThreshold)) {
            extra |= native::EXTRA_USD_MAPPED_PARAMETERS;
        }
        if ((material.flags & native::MATERIAL_LAYERED_COAT) &&
            (material.transmission.texture != -1 || material.transmission.value.x != 0.f)) {
            extra |= native::EXTRA_COATED_GLASS;
        }
        if (material.mappedNormalDials) extra |= native::EXTRA_MAPPED_NORMAL_DIALS;
        if ((material.flags & native::MATERIAL_NORMAL_MAP) && material.normal.texture == -1) {
            extra |= native::EXTRA_USD_CONSTANT_NORMAL;
        }
    }
    for (const auto& map : mMapInstructions) {
        if (map.operation == native::MAP_HAIR_LENGTH || map.operation == native::MAP_HAIR_COLUMN)
            extra |= native::EXTRA_HAIR_MAPS;
        if (map.operation == native::MAP_HAIR_GRADE) extra |= native::EXTRA_HAIR_CORRECTION;
        if (map.operation == native::MAP_HAIR_CLAMP) extra |= native::EXTRA_HAIR_LAYER;
    }
    for (const auto& material : mMaterials)
        if (material.hairModel != native::HAIR_NONE) extra |= native::EXTRA_HAIR_DIFFUSE;
    for (const auto& op : mMapInstructions) {
        if (op.operation == native::MAP_RAMP && op.upperInput != ispc::COLOR_RAMP_CONTROL_SPACE_RGB)
            extra |= native::EXTRA_RAMP_COLOR;
        if (op.operation == native::MAP_NOISE) {
            if (op.upperInput >= 0) extra |= native::EXTRA_NOISE_REMAP;
            if (op.lowerInput == native::NOISE_REFERENCE || op.lowerInput == native::NOISE_TRANSFORMED_REFERENCE)
                extra |= native::EXTRA_NOISE_REFERENCE;
            if ((op.flags & native::MAP_NOISE_DOMAIN) ||
                (op.upperInput >= 0 && op.noiseFractalInput >= 0)) extra |= native::EXTRA_NOISE_DOMAIN;
        }
        if (op.operation == native::MAP_NOISE_TRANSFORM) extra |= native::EXTRA_NOISE_DOMAIN;
        if (isMaterialXChannelOperation(op.operation) || op.operation == native::MAP_INSTANCE_OBJECT ||
            op.operation == native::MAP_CHANNEL_COLOR || op.operation == native::MAP_MONO_COLOR)
            extra |= native::EXTRA_MX_CHANNEL;
    }
    extra |= mFrame.cameraProjection || (mFrame.cameraProjectionFlags & native::CAMERA_LARGE_APERTURE) ||
                     (mFrame.orthographic && mFrame.animatedProjection)
        ? native::EXTRA_CAMERA_PROJECTION : 0;
    for (const auto& filter : mFilters) {
        if (filter.type == native::LIGHTFILTER_VDB) extra |= native::EXTRA_VDB_FILTER;
        if (filter.flags & native::LIGHTFILTER_WIDE_STACK) extra |= native::EXTRA_DEEP_LIGHT_FILTERS;
    }
    for (const auto& light : mLights) {
        if (light.flags & native::LIGHT_PORTAL) extra |= native::EXTRA_PORTAL_LIGHT;
        if (light.flags & native::LIGHT_MESH_TREE) extra |= native::EXTRA_MESH_LIGHT_TREE;
        if (light.flags & native::LIGHT_MESH_VERTEX_DATA) extra |= native::EXTRA_MESH_LIGHT_VERTEX_DATA;
        if (light.shadowCurve > 3 && light.maxShadowDistance > light.minShadowDistance)
            extra |= native::EXTRA_SHADOW_FALLOFF;
    }
    extra |= mFastPreview ? native::EXTRA_OUTPUT_PREVIEW : 0u;
    if (mFrame.cryptomatteSettings || mFrame.deepOffset) extra |= native::EXTRA_OUTPUT_CRYPTOMATTE;
    if (mFrame.heatMapOffset) extra |= native::EXTRA_OUTPUT_HEAT_MAP;
    for (const auto& layer : mLayers) {
        if (layer.filter == native::FILTER_FIRST_SAMPLES) extra |= native::EXTRA_OUTPUT_SAMPLE_CUTOFF;
        if (layer.source == native::LAYER_LOBE_ROUGHNESS && (layer.attribute & 4u)) {
            extra |= native::EXTRA_OUTPUT_DIFFUSE_ROUGHNESS;
        }
    }
    return extra;
}

uint32_t
NativeScene::features() const
{
    const auto used = [](const native::Slot& slot) {
        return slot.texture != -1 || slot.value.x != 0.f || slot.value.y != 0.f || slot.value.z != 0.f;
    };
    uint32_t features = mPhysicalLayers.empty() ? 0 : native::FEATURE_LAYERS;
    // A standard beauty/alpha schema is populated by the film from Pixel::sum.
    // Only closest filters need hit depth even for a film-owned output.
    if (mFrame.cryptomatteAttribute >= 0) features |= native::FEATURE_OUTPUTS;
    for (const auto& layer : mLayers) {
        if (layer.source != native::LAYER_ZERO || layer.filter == native::FILTER_CLOSEST) {
            features |= native::FEATURE_OUTPUTS;
        }
        switch (layer.source) {
        case native::LAYER_LOBE_MATTE:
        case native::LAYER_LOBE_COLOR:
        case native::LAYER_LOBE_NORMAL:
        case native::LAYER_LOBE_ROUGHNESS:
        case native::LAYER_ALBEDO:
            features |= native::FEATURE_MATERIAL_AOV;
            break;
        default: break;
        }
    }
    for (const auto& stack : mPhysicalLayers) {
        if (stack.mayUseFlux) features |= native::FEATURE_LEGACY_LAYERS;
    }
    for (const auto& a : mAssignments) if (a.displacement.texture < -1) features |= native::FEATURE_AUTOBUMP;
    if (!mAdjustments.empty()) features |= native::FEATURE_ADJUST;
    if (!mCorrections.empty()) features |= native::FEATURE_COLOR_CORRECTION;
    if (!mMapInstructions.empty()) features |= native::FEATURE_MAP_PROGRAMS;
    for (const auto& op : mMapInstructions) {
        if (op.operation == native::MAP_STATE && (op.amountInput == 7 || op.amountInput == 8))
            features |= native::FEATURE_CURVATURE;
    }
    if (std::any_of(mMapInstructions.begin(), mMapInstructions.end(), [](const auto& op) {
            return op.operation == native::MAP_NOISE;
        })) features |= native::FEATURE_MAP_NOISE;
    if (std::any_of(mMapInstructions.begin(), mMapInstructions.end(), [](const auto& op) {
            return op.operation == native::MAP_RAMP;
        })) features |= native::FEATURE_MAP_RAMP;
    for (const native::Material& m : mMaterials) {
        if (m.iridescenceTarget) features |= native::FEATURE_IRIDESCENCE;
        if (m.backMaterial) {
            features |= native::FEATURE_MATERIAL_SIDES;
            continue;
        }
        if (m.diffuseLightSet || m.specularLightSet) features |= native::FEATURE_LOBE_LIGHT_SETS;
        if (used(m.transmission) || (m.flags & native::MATERIAL_OPACITY)) features |= native::FEATURE_GLASS;
        if (used(m.coat) || (m.adjustment && mAdjustments[m.adjustment - 1].specular[0] >= 0))
            features |= native::FEATURE_COAT;
        if (m.flags & native::MATERIAL_COAT_RETURNS) features |= native::FEATURE_COAT_RETURNS;
        if (used(m.fuzz) || m.fabric) features |= native::FEATURE_FUZZ;
        if (m.fuzzStructure) features |= native::FEATURE_FLAKES;
        if (m.flags & native::MATERIAL_FACETS) features |= native::FEATURE_FACETS;
        if (m.flags & native::MATERIAL_PIGMENT) features |= native::FEATURE_PIGMENT;
        if ((m.flags & native::MATERIAL_WALK) && !m.diffusion &&
            (m.crease.texture != -1 || m.crease.value.x > 0.f)) features |= native::FEATURE_CURVATURE;
        if (m.flags & native::MATERIAL_WALK_SPATIAL) features |= native::FEATURE_SPATIAL_GRAPH;
        if (m.diffusion) features |= native::FEATURE_DIFFUSION;
        if (m.flags & native::MATERIAL_LEGACY_WALK) features |= native::FEATURE_LEGACY_WALK;
        if (m.flags & native::MATERIAL_WALK) features |= native::FEATURE_WALK;
        if (used(m.translucency)) features |= native::FEATURE_TRANSLUCENCY;
        if (used(m.anisotropy) || m.filmTarget >= 3 || m.metalFilm >= 0 || m.conductorFilm >= 0 || m.dielectricFilm >= 0 ||
            (m.flags & (native::MATERIAL_POROUS | native::MATERIAL_PRESENCE | native::MATERIAL_DIRECTIONAL_NORMAL))) {
            features |= native::FEATURE_SURFACE_EXTRAS;
        }
    }
    if (mFilters.size() > 1) features |= native::FEATURE_LIGHT_EXTRAS;
    for (const native::Light& light : mLights) {
        if (light.type == native::LIGHT_MESH) features |= native::FEATURE_MESH_LIGHT;
        if (light.ies || light.type == native::LIGHT_SPOT || light.type == native::LIGHT_CYLINDER ||
            (light.flags & (native::LIGHT_SHAPED | native::LIGHT_MOVING | native::LIGHT_SPREAD))) features |= native::FEATURE_LIGHT_EXTRAS;
    }
    if (mFrame.lightPathStart) features |= native::FEATURE_LIGHT_PATHS;
    return features;
}

bool
NativeScene::bake(const FrameState& fs, const std::vector<NativeMeshInput>& meshes, uint32_t recordCount,
                  const std::function<bool()>& cancelled)
{
    mMeshes.assign(recordCount, native::Mesh{});
    std::vector<int> offsets;
    int floats = 0;
    for (int key : mAttributeKeys) {
        offsets.push_back(floats);
        floats += attributeChannels(key);
    }

    // A run of triangles is one unit of work
    struct Run { uint32_t mesh, first, last; };
    constexpr uint32_t runLength = 4096;
    std::vector<Run> runs;
    // A primvar may be animated even when the vertex buffer has one key.
    std::vector<bool> keyed(meshes.size());
    uint64_t corners = 0;
    const bool glitterObject = std::any_of(mGlitterData.begin(), mGlitterData.end(),
                                           [](const auto& data) { return data.space == 4; });
    for (uint32_t i = 0; i < meshes.size(); ++i) {
        const auto* user = static_cast<const geom::internal::BVHUserData*>(meshes[i].mUserData);
        if (!user) continue;
        if (glitterObject && user->mPrimitive->getRdlGeometry()) {
            float rows[12];
            nativeGlitterObjectRows(*user->mPrimitive->getRdlGeometry(), rows);
            mMeshes[meshes[i].mRecord].glitterObjectTransform = mAttributes.size() + 1;
            mAttributes.insert(mAttributes.end(), std::begin(rows), std::end(rows));
        }
        if (!validateInstanceMapMesh(user->mPrimitive)) return false;
        keyed[i] = meshes[i].mKeyStride != 0;
        if (!keyed[i] && floats && !meshes[i].mOldCorners) {
            const auto* source = dynamic_cast<const geom::internal::Mesh*>(user->mPrimitive);
            const auto* attrs = source ? source->getAttributes() : nullptr;
            if (attrs && attrs->getMaxTimeSampleCount() > 1) {
                for (int key : mAttributeKeys) {
                    if (attrs->isSupported(shading::AttributeKey(key)) && attrs->getTimeSampleCount(key) > 1) {
                        keyed[i] = true;
                        break;
                    }
                }
            }
        }
        if (user->mPrimitive->hasAutobump()) {
            const auto* source = dynamic_cast<const geom::internal::Mesh*>(user->mPrimitive);
            if (!source || source->autobumpKeyCount() > 2) {
                refuse("multi-segment or non-mesh autobump");
                return false;
            }
            const size_t count = source->autobumpVertexCount(), keys = source->autobumpKeyCount();
            if (!count || !keys || mAttributes.size() + 6 * count * keys >= ~0u) {
                refuse("invalid autobump vertex storage");
                return false;
            }
            native::Mesh& dest = mMeshes[meshes[i].mRecord];
            dest.bumpStart = uint32_t(mAttributes.size()) + 1;
            dest.bumpStep = keys == 2 ? uint32_t(6 * count) : 0;
            dest.bumpReference = source->getIsReference();
            mAttributes.resize(mAttributes.size() + 6 * count * keys);
            float* dst = mAttributes.data() + dest.bumpStart - 1;
            for (size_t key = 0; key < keys; ++key) {
                for (size_t v = 0; v < count; ++v) {
                    if (!(v % runLength) && cancelled()) return false;
                    Vec3f p, n;
                    source->autobumpVertex(v, key, p, n);
                    *dst++ = p.x; *dst++ = p.y; *dst++ = p.z;
                    *dst++ = n.x; *dst++ = n.y; *dst++ = n.z;
                }
            }
        }
        mMeshes[meshes[i].mRecord].firstCorner = uint32_t(corners);
        if (meshes[i].mKeyStride) {
            mMeshes[meshes[i].mRecord].cornerStride = 3u * meshes[i].mTriangles;
            corners += 3ull * meshes[i].mTriangles;
        }
        corners += 3ull * meshes[i].mTriangles;
        if (meshes[i].mOldCorners) continue;
        for (uint32_t t = 0; t < meshes[i].mTriangles; t += runLength) {
            runs.push_back({i, t, min(t + runLength, meshes[i].mTriangles)});
        }
    }
    if (corners > ~0u) refuse("more than a billion triangles");
    if (!mObstacles.empty()) return false;
    mCorners.resize(corners);

    // Each task owns the state of one render thread, which is idle by now
    std::vector<mcrt_common::ThreadLocalState*> states;
    mcrt_common::forEachTLS([&](mcrt_common::ThreadLocalState* tls) { states.push_back(tls); });
    std::atomic<uint32_t> nextRun{0};
    std::atomic<bool> stopped{false};
    std::atomic<bool> discreteMotion{false};
    std::vector<std::atomic<bool>> animated(meshes.size());
    std::vector<float> lastValues(std::find(keyed.begin(), keyed.end(), true) != keyed.end()
                                      ? meshes.size() * floats : 0);
    std::vector<std::atomic<bool>> varies(meshes.size());
    std::vector<float> firstValues(meshes.size() * floats);
    for (size_t i = 0; i < meshes.size(); ++i) {
        const NativeMeshInput& mesh = meshes[i];
        if (!mesh.mOldCorners) continue;
        std::copy_n(mesh.mOldCorners, 3ull * mesh.mTriangles, &mCorners[mMeshes[mesh.mRecord].firstCorner]);
        std::copy_n(mesh.mOldAttributes, floats, firstValues.data() + i * floats);
    }

    const auto visit = [&](mcrt_common::ThreadLocalState* tls, const NativeMeshInput& mesh, uint32_t triangle,
                           int corner, const auto& use, bool close = false) {
        const unsigned* index = mesh.mIndices + 3 * triangle;
        const auto point = [&](int k) {
            const float* v = mesh.mVertices + 4 * (index[k] + (close ? mesh.mKeyStride : 0));
            return Vec3f(v[0], v[1], v[2]);
        };
        const Vec3f a = point(0), ng = cross(point(1) - a, point(2) - a);
        // Seen from the front, so that nothing is turned over
        mcrt_common::Ray ray(point(corner) + ng, -ng, 0.f, 1.f, close ? 1.f : 0.f);
        const float u = corner == 1 ? 1.f : 0.f, v = corner == 2 ? 1.f : 0.f;
        const bool second = mesh.mQuad && (triangle & 1);
        ray.u = second ? 1.f - v : u;
        ray.v = second ? u + v : v;
        ray.primID = mesh.mQuad ? triangle / 2 : triangle;
        ray.geomID = mesh.mGeomID;
        ray.setNg(ng);
        ray.ext.userData = mesh.mUserData;
        SCOPED_MEM(&tls->mArena);
        shading::Intersection isect;
        geom::initIntersectionPhase1(isect, tls, ray, fs.mLayer);
        use(isect, ng);
    };

    const auto run = [&](const std::function<void(mcrt_common::ThreadLocalState*, const Run&)>& work) {
        nextRun = 0;
        tbb::parallel_for(size_t(0), states.size(), [&](size_t worker) {
            for (uint32_t r; !stopped && (r = nextRun++) < runs.size();) {
                if (cancelled()) stopped = true;
                else work(states[worker], runs[r]);
            }
        }, tbb::simple_partitioner());
        return !stopped;
    };

    // What the first corner of each mesh says
    if (floats) {
        for (size_t i = 0; i < meshes.size(); ++i) {
            animated[i] = false;
            varies[i] = meshes[i].mOldStride != 0;
            if (meshes[i].mOldCorners) continue;
            for (uint32_t t = 0; t < meshes[i].mTriangles && meshes[i].mUserData; ++t) {
                if (meshes[i].mAssignments[t] < 0) continue;
                visit(states[0], meshes[i], t, 0, [&](const shading::Intersection& isect, const Vec3f&) {
                    for (size_t k = 0; k < mAttributeKeys.size(); ++k) {
                        readAttribute(mAttributeKeys[k], mAttributeMissing[k], isect, &firstValues[i * floats + offsets[k]]);
                    }
                });
                if (keyed[i]) {
                    visit(states[0], meshes[i], t, 0, [&](const shading::Intersection& isect, const Vec3f&) {
                        for (size_t k = 0; k < mAttributeKeys.size(); ++k) {
                            readAttribute(mAttributeKeys[k], mAttributeMissing[k], isect, &lastValues[i * floats + offsets[k]]);
                        }
                    }, true);
                }
                break;
            }
        }
    }

    if (!run([&](mcrt_common::ThreadLocalState* tls, const Run& r) {
        const NativeMeshInput& mesh = meshes[r.mesh];
        native::Corner* out = mCorners.data() + mMeshes[mesh.mRecord].firstCorner + 3 * r.first;
        std::vector<float> values(floats);
        for (uint32_t t = r.first; t < r.last; ++t) {
            for (int c = 0; c < 3; ++c, ++out) {
                *out = native::Corner{};
                if (mesh.mAssignments[t] < 0) continue;
                if (keyed[r.mesh]) {
                    visit(tls, mesh, t, c, [&](const shading::Intersection& isect, const Vec3f& ng) {
                        const Vec3f n = isect.isEntering() || isZero(ng) ? isect.getN() : -isect.getN();
                        if (mesh.mKeyStride) out[3ull * mesh.mTriangles] = {packNormal(n), isect.getSt().x, isect.getSt().y};
                        for (size_t k = 0; k < mAttributeKeys.size(); ++k) {
                            readAttribute(mAttributeKeys[k], mAttributeMissing[k], isect, &values[offsets[k]]);
                        }
                    }, true);
                }
                visit(tls, mesh, t, c, [&](const shading::Intersection& isect, const Vec3f& ng) {
                    // A collapsed triangle has no side
                    const Vec3f n = isect.isEntering() || isZero(ng) ? isect.getN() : -isect.getN();
                    *out = {packNormal(n), isect.getSt().x, isect.getSt().y};
                    if (keyed[r.mesh] && floats) {
                        for (size_t k = 0; k < mAttributeKeys.size(); ++k) {
                            float open[3];
                            readAttribute(mAttributeKeys[k], mAttributeMissing[k], isect, open);
                            if (memcmp(open, values.data() + offsets[k], attributeChannels(mAttributeKeys[k]) * sizeof(float))) {
                                if (int(offsets[k]) == mFrame.cryptomatteAttribute ||
                                    shading::AttributeKey(mAttributeKeys[k]).getType() == rdl2::TYPE_INT) {
                                    discreteMotion.store(true, std::memory_order_relaxed);
                                }
                                animated[r.mesh].store(true, std::memory_order_relaxed);
                            }
                        }
                    }
                    if (!floats || varies[r.mesh].load(std::memory_order_relaxed)) return;
                    if (keyed[r.mesh] && memcmp(values.data(), &lastValues[r.mesh * floats], floats * sizeof(float))) {
                        varies[r.mesh].store(true, std::memory_order_relaxed);
                        return;
                    }
                    for (size_t k = 0; k < mAttributeKeys.size(); ++k) {
                        readAttribute(mAttributeKeys[k], mAttributeMissing[k], isect, &values[offsets[k]]);
                    }
                    if (memcmp(values.data(), &firstValues[r.mesh * floats], floats * sizeof(float))) {
                        varies[r.mesh].store(true, std::memory_order_relaxed);
                    }
                });
            }
        }
    })) return false;

    if (discreteMotion) {
        refuse("time-varying integer attributes or Cryptomatte IDs");
        return false;
    }
    if (!floats) return true;
    size_t size = mAttributes.size();
    for (size_t i = 0; i < meshes.size(); ++i) {
        native::Mesh& mesh = mMeshes[meshes[i].mRecord];
        mesh.firstAttribute = uint32_t(size);
        mesh.attributeStride = varies[i] ? floats : 0;
        const size_t keySize = varies[i] ? 3ull * meshes[i].mTriangles * floats : floats;
        mesh.attributeStep = animated[i] ? uint32_t(keySize) : 0;
        size += keySize * (animated[i] ? 2 : 1);
    }
    if (size > ~0u) {
        refuse("render outputs of too many different values");
        return false;
    }
    mAttributes.resize(size);
    for (size_t i = 0; i < meshes.size(); ++i) {
        if (!varies[i]) {
            const auto& mesh = mMeshes[meshes[i].mRecord];
            std::copy_n(&firstValues[i * floats], floats, &mAttributes[mesh.firstAttribute]);
            if (mesh.attributeStep) {
                std::copy_n(&lastValues[i * floats], floats, &mAttributes[mesh.firstAttribute + mesh.attributeStep]);
            }
        } else if (meshes[i].mOldCorners) {
            std::copy_n(meshes[i].mOldAttributes, 3ull * meshes[i].mTriangles * floats,
                        &mAttributes[mMeshes[meshes[i].mRecord].firstAttribute]);
        }
    }
    return run([&](mcrt_common::ThreadLocalState* tls, const Run& r) {
        if (!varies[r.mesh]) return;
        const NativeMeshInput& mesh = meshes[r.mesh];
        float* out = &mAttributes[mMeshes[mesh.mRecord].firstAttribute + 3ull * r.first * floats];
        for (uint32_t t = r.first; t < r.last; ++t) {
            for (int c = 0; c < 3; ++c, out += floats) {
                if (mesh.mAssignments[t] < 0) continue;
                const uint32_t step = mMeshes[mesh.mRecord].attributeStep;
                for (int key = 0; key <= int(step != 0); ++key) {
                    visit(tls, mesh, t, c, [&](const shading::Intersection& isect, const Vec3f&) {
                        for (size_t k = 0; k < mAttributeKeys.size(); ++k) {
                            readAttribute(mAttributeKeys[k], mAttributeMissing[k], isect, out + key * step + offsets[k]);
                        }
                    }, key != 0);
                }
            }
        }
    });
}

} // namespace rndr
} // namespace moonray
