// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#include "NativeScene.h"

#include <moonray/rendering/geom/IntersectionInit.h>
#include <moonray/rendering/geom/prim/BVHUserData.h>
#include <moonray/rendering/geom/prim/Primitive.h>
#include <moonray/rendering/mcrt_common/ThreadLocalState.h>
#include <moonray/rendering/pbr/camera/ProjectiveCamera.h>
#include <moonray/rendering/pbr/core/Aov.h>
#include <moonray/rendering/pbr/core/Constants.h>
#include <moonray/rendering/pbr/core/Scene.h>
#include <moonray/rendering/pbr/integrator/PathIntegrator.h>
#include <moonray/rendering/pbr/integrator/WalkMedium.h>
#include <moonray/rendering/pbr/light/Light.h>
#include <moonray/rendering/pbr/sampler/PixelFilter.h>
#include <moonray/rendering/shading/Intersection.h>
#include <moonray/rendering/shading/bsdf/Fresnel.h>

#include <scene_rdl2/scene/rdl2/rdl2.h>

#include <tbb/parallel_for.h>
#include <atomic>
#include <mutex>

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
        native::Slot result = {toNative(value), -1};
        const rdl2::SceneObject* map = binding(name);
        if (map && textured && !isBlack(value)) result.texture = mScene.addTexture(map, false);
        return result;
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

int
NativeScene::addTexture(const rdl2::SceneObject* map, bool normal)
{
    const auto known = mTextureIndices.find(map);
    if (known != mTextureIndices.end()) return known->second;

    const std::string& type = map->getSceneClass().getName();
    if (type != (normal ? "ImageNormalMap" : "ImageMap")) {
        refuse(type);
        return -1;
    }

    MaterialReader read(*this, map);
    for (const char* name : { "mip_bias", "offset", "scale", "input_texture_coordinates" }) read.requireUnbound(name);
    read.requireOff("texture_coordinates", "texture coordinates other than st");
    read.requireOff("saturation_enabled", "image saturation");
    read.requireOff("contrast_enabled", "image contrast");
    read.requireOff("TMI_control_enabled", "image temperature");
    read.requireOff("normal_encoding", "a normal map encoding");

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
    if (normal && (angle != 0.f || scale.x < 0.f || scale.y < 0.f)) refuse("a turned or mirrored normal map");
    texture.scaleX = scale.x;
    texture.scaleY = scale.y;
    texture.offsetX = offset.x;
    texture.offsetY = offset.y;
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
    texture.exponent = toNative(gamma ? read.get<rdl2::Rgb>("gamma_adjust", sWhite) : sWhite);
    texture.gain = toNative(gain ? read.get<rdl2::Rgb>("gain", sWhite) : sWhite);
    texture.offset = toNative(gain ? read.get<rdl2::Rgb>("offset_adjust", sBlack) : sBlack);
    texture.flags = (read.get<rdl2::Bool>("wrap_around", true) ? native::TEXTURE_WRAP : 0) |
                    (gamma || gain ? native::TEXTURE_COLOR : 0) |
                    (read.get<rdl2::Bool>("alpha_only", false) ? native::TEXTURE_ALPHA_ONLY : 0);

    const int index = mTextures.size();
    mTextures.push_back(texture);
    mImages.push_back(image);
    return mTextureIndices[map] = index;
}

int
NativeScene::addMaterial(const rdl2::Material* object)
{
    if (!object) return -1;
    const auto known = mMaterialIndices.find(object);
    if (known != mMaterialIndices.end()) return known->second;

    MaterialReader read(*this, object);
    const std::string& type = object->getSceneClass().getName();
    native::Material m = {};
    const auto off = MaterialReader::constant(0.f), on = MaterialReader::constant(1.f);
    m.emission = m.coat = m.coatRoughness = m.secondarySpecular = m.secondaryRoughness = m.diffuseRoughness = off;
    m.coatThickness = m.fuzz = m.fuzzRoughness = m.transmission = m.transmissionRoughness = off;
    m.translucency = m.translucencyColor = m.scatterDistance = off;
    m.coatColor = m.fuzzColor = m.transmissionColor = on;
    m.coatIor = 1.5f;
    m.normal = {{1.f, 1.f, 1.f}, -1};

    if (type == "UsdPreviewSurface") {
        if (read.get<rdl2::Float>("opacity", 1.f) != 1.f || read.binding("opacity")) refuse("opacity");
        if (read.binding("normal")) refuse("a normal map on UsdPreviewSurface");
        const Vec3f normal = read.get<rdl2::Vec3f>("normal", Vec3f(0.f, 0.f, 1.f));
        if (normal.x != 0.f || normal.y != 0.f) refuse("a constant normal");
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
        m.flags = 0;
    } else if (type == "DwaBaseMaterial") {
        const bool showSpecular = read.get<rdl2::Bool>("show_specular", true);
        const bool showDiffuse = read.get<rdl2::Bool>("show_diffuse", true);
        const bool eon = read.get<rdl2::Bool>("use_eon", false);
        const float metallic = read.get<rdl2::Float>("metallic", 0.f);
        const bool allMetal = metallic == 1.f && !read.binding("metallic");
        m.albedo = showDiffuse ? read.color("albedo", sWhite) : off;
        m.diffuseRoughness = read.scalar("diffuse_roughness", 0.f);
        m.specular = showSpecular ? read.scalar("specular", 1.f) : off;
        m.roughness = read.scalar("roughness", .5f);
        m.secondarySpecular = read.scalar("secondary_specular", 0.f);
        m.secondaryRoughness = read.scalar("secondary_roughness", .5f);
        m.metallic = read.scalar("metallic", 0.f);
        m.metallicColor = read.color("metallic_color", sWhite);
        m.metallicEdgeColor = read.color("metallic_edge_color", sWhite);
        m.ior = m.glassIor = max(read.get<rdl2::Float>("refractive_index", 1.5f), sEpsilon);
        read.requireUnbound("refractive_index");
        if (read.get<rdl2::Bool>("show_emission", false)) m.emission = read.color("emission", sWhite);

        const auto black = [&](const char* name) { return isBlack(read.get<rdl2::Rgb>(name, sBlack)); };
        const auto zero = [&](const char* name) { return read.get<rdl2::Float>(name, 0.f) == 0.f; };

        if (read.get<rdl2::Bool>("show_fuzz", false) && !zero("fuzz")) {
            m.fuzz = read.scalar("fuzz", 1.f);
            m.fuzzColor = read.color("fuzz_albedo", sWhite);
            m.fuzzRoughness = read.scalar("fuzz_roughness", .25f);
            if (read.get<rdl2::Bool>("use_ltc_sheen", false)) m.flags |= native::MATERIAL_LTC_FUZZ;
            if (read.get<rdl2::Bool>("use_absorbing_fuzz_fibers", false)) m.flags |= native::MATERIAL_ABSORBING_FUZZ;
            read.requireOff("fuzz_structure", "fuzz made of flakes or threads");
            read.requireOff("fuzz_normal", "a normal map on fuzz");
        }

        const bool coat = read.get<rdl2::Bool>("show_clearcoat", false) && !zero("clearcoat");
        if (coat) {
            m.coat = read.scalar("clearcoat", 1.f);
            m.coatRoughness = read.scalar("clearcoat_roughness", .1f);
            m.coatThickness = read.scalar("clearcoat_thickness", 0.f);
            m.coatColor = read.color("clearcoat_attenuation_color", Color(.5f));
            m.coatIor = max(read.get<rdl2::Float>("clearcoat_refractive_index", 1.5f), sEpsilon);
            m.flags |= native::MATERIAL_LAYERED_COAT;
            if (read.get<rdl2::Bool>("clearcoat_bending", true)) m.flags |= native::MATERIAL_BENDING_COAT;
            if (read.get<rdl2::Int>("clearcoat_model", 1) != 1) m.flags |= native::MATERIAL_BECKMANN_COAT;
            read.requireOff("clearcoat_darkening", "clearcoat darkening");
            read.requireOff("clearcoat_roughening", "clearcoat roughening");
            read.requireOff("clearcoat_internal_reflections", "reflections inside the clearcoat");
            read.requireOff("use_independent_clearcoat_normal", "a normal map on the clearcoat");
        }
        read.requireOff("show_glitter", "glitter");
        read.requireOff("physical_layers", "physical layers");
        read.requireOff("polished_pigment", "polished pigment");
        read.requireOff("microfacet_normals", "microfacet normals");
        read.requireOff("diffuse_lightset", "light sets on lobes");
        read.requireOff("specular_lightset", "light sets on lobes");
        if (metallic != 0.f) read.requireOff("metal_optics", "measured metal");
        read.requireOff("film_target", "thin films");
        if (showSpecular) {
            read.requireOff("anisotropy", "anisotropy");
            read.requireOff("iridescence", "iridescence");
            if (read.get<rdl2::Int>("specular_model", 1) != 1) m.flags |= native::MATERIAL_BECKMANN;
        }
        if (!allMetal) {
            if (read.get<rdl2::Bool>("show_transmission", true) && !zero("transmission")) {
                m.transmission = read.scalar("transmission", 0.f);
                m.transmissionColor = read.color("transmission_color", sWhite);
                if (read.get<rdl2::Bool>("use_independent_transmission_refractive_index", false)) {
                    m.glassIor = max(read.get<rdl2::Float>("independent_transmission_refractive_index", 1.5f), sEpsilon);
                }
                if (read.get<rdl2::Bool>("use_independent_transmission_roughness", false)) {
                    m.transmissionRoughness = read.scalar("independent_transmission_roughness", .5f);
                    m.flags |= native::MATERIAL_OWN_GLASS_ROUGHNESS;
                }
                if (read.get<rdl2::Bool>("use_dispersion", false)) read.requireOff("dispersion_abbe_number", "dispersion");
                read.requireOff("priority", "nested glass");
                if (coat) refuse("clearcoat on glass");
            }
            if (showDiffuse) {
                const bool walk = read.get<rdl2::Int>("bssrdf", 0) == 2;
                const int input = walk ? read.get<rdl2::Int>("walk_input", 0) : 0;
                const bool scatters = input ? read.binding("walk_distance_mm") || !black("walk_distance_mm")
                                            : !zero("scattering_radius") && !black("scattering_color");
                if (scatters && !walk) refuse("subsurface scattering by diffusion instead of random walk");
                // Its color depends on the number tables of the CPU
                if (scatters && walk && !input) refuse("the legacy random walk (use Walk Input: artist distance)");
                if (scatters && input) {
                    m.flags |= native::MATERIAL_WALK;
                    if (input == 2) m.flags |= native::MATERIAL_WALK_SINGLE_ALBEDO;
                    m.scatterDistance = read.color("walk_distance_mm", sWhite);
                    m.walkAnisotropy = read.get<rdl2::Float>("walk_anisotropy", 0.f);
                    m.walkExitIor = clamp(read.get<rdl2::Float>("walk_exit_ior", 1.f), 1.f, 2.5f);
                    m.walkExitRoughness = saturate(read.get<rdl2::Float>("walk_exit_roughness", 0.f));
                    read.requireUnbound("walk_interior_color");
                    read.requireUnbound("walk_interior_density");
                    read.requireOff("walk_fibers", "fibers below the surface");
                    if (read.get<rdl2::Rgb>("walk_interior_color", sWhite) != sWhite ||
                        read.get<rdl2::Float>("walk_interior_density", 1.f) != 1.f) {
                        refuse("a varying inside of a random walk");
                    }
                    if (read.get<rdl2::Bool>("resolve_self_intersections", true)) {
                        m.flags |= native::MATERIAL_WALK_OVERLAPS;
                    }
                    if (read.get<rdl2::Bool>("enable_sss_input_normal", false)) {
                        m.flags |= native::MATERIAL_WALK_NORMAL_MAP;
                    }
                    read.requireOff("crease_attenuation", "crease attenuation");
                    read.requireOff("sss_trace_set", "a trace set for subsurface scattering");
                }
                read.requireOff("use_porous_diffuse", "porous diffuse");
                if (!eon) read.requireOff("diffuse_roughness", "rough diffuse without EON");

                if (!black("diffuse_transmission_color") && !zero("diffuse_transmission")) {
                    m.translucency = read.scalar("diffuse_transmission", 1.f);
                    m.translucencyColor = read.color("diffuse_transmission_color", sBlack);
                    if (read.get<rdl2::Int>("diffuse_transmission_blending_behavior", 1) == 0) {
                        m.flags |= native::MATERIAL_COLOR_TRANSLUCENT;
                    }
                }
            }
        }
        if (read.get<rdl2::Float>("presence", 1.f) != 1.f || read.binding("presence")) refuse("presence");

        const float dial = read.get<rdl2::Float>("input_normal_dial", 1.f);
        const auto* normal = read.get<rdl2::SceneObject*>("input_normal", nullptr);
        if (normal && dial != 0.f) {
            read.requireUnbound("input_normal_dial");
            m.normal = {{dial, dial, dial}, addTexture(normal, true)};
            m.flags |= native::MATERIAL_NORMAL_MAP;
            read.requireOff("normal_AA_strategy", "normal map filtering");
        }
        if (eon) m.flags |= native::MATERIAL_EON;
        if (read.get<rdl2::Bool>("thin_geometry", false)) m.flags |= native::MATERIAL_THIN;
        if (!read.get<rdl2::Bool>("casts_caustics", false)) m.flags |= native::MATERIAL_NO_CAUSTICS;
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
        if (type == "RectLight") {
            l.type = native::LIGHT_RECT;
            l.halfWidth = .5f * read.get<rdl2::Float>("width", 1.f) * sx;
            l.halfHeight = .5f * read.get<rdl2::Float>("height", 1.f) * sy;
            l.area = 4.f * l.halfWidth * l.halfHeight;
        } else if (type == "DiskLight" || type == "SphereLight") {
            l.type = type == "DiskLight" ? native::LIGHT_DISK : native::LIGHT_SPHERE;
            l.halfHeight = read.get<rdl2::Float>("radius", 1.f) * sx;
            l.area = sPi * l.halfHeight * l.halfHeight;
        } else if (type == "DistantLight") {
            l.type = native::LIGHT_DISTANT;
            const float angle = .5f * deg2rad(max(read.get<rdl2::Float>("angular_extent", .53f), sEpsilon));
            const float s = scene_rdl2::math::sin(.5f * angle);
            l.versine = 2.f * s * s;
            l.cosAngle = scene_rdl2::math::cos(angle);
        } else {
            refuse(type);
            return;
        }
    }
    if (light.getDistribution() && l.type != native::LIGHT_ENV && l.type != native::LIGHT_RECT) {
        refuse("an image on " + type);
    }
    if (light.isMb()) refuse("motion blur");
    if (type != "EnvLight") {
        read.requireOff("use_shaping", "light shaping");
        read.requireOff("ies_file", "photometric lights");
        if (read.get<rdl2::Float>("spread", 1.f) < 1.f) refuse("light spread");
    }
    if (light.getIsRayTerminator()) refuse("lights that end rays");
    if (light.getMaxShadowDistance() > 0.f || light.getMinShadowDistance() > 0.f) refuse("shadow distances");

    const int sided = read.get<rdl2::Int>("sidedness", 0);
    if (sided == 1) l.flags |= native::LIGHT_REVERSE;
    if (sided == 2) l.flags |= native::LIGHT_TWO_SIDED;
    if (l.type == native::LIGHT_SPHERE && sided) refuse("a sphere light that shines inwards");

    l.radiance = toNative(light.getRadiance());
    l.diffuseScale = light.getLobeMultiplier(true);
    l.specularScale = light.getLobeMultiplier(false);
    l.visibility = light.getVisibilityMask();
    if (light.getIsVisibleInCamera()) l.flags |= native::LIGHT_IN_CAMERA;
    l.shadowColor = toNative(light.getShadowColor());
    l.minShadowDistance = light.getClearRadius();
    l.maxShadowDistance = l.minShadowDistance + light.getClearRadiusFalloffDistance();
    if (light.getClearRadiusFalloffDistance() > 0.f && light.getClearRadiusInterpolationType() != 0) {
        refuse("a curved shadow falloff");
    }
    if (!isBlack(light.getShadowColor()) || l.maxShadowDistance > 0.f) l.flags |= native::LIGHT_SAMPLED_ONLY;
    if (!fs.mIntegrator->getEnableShadowing()) l.flags |= native::LIGHT_NO_SHADOW;
    l.id = reinterpret_cast<uint64_t>(object);

    mLightIndices[&light] = mLights.size();
    mLights.push_back(l);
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
}

void
NativeScene::addAssignments(const FrameState& fs)
{
    const rdl2::Layer& layer = *fs.mLayer;
    std::map<const pbr::LightPtrList*, std::pair<uint32_t, uint32_t>> lists;
    for (int id = 0; id < layer.getAssignmentCount(); ++id) {
        native::Assignment assignment = {};
        assignment.material = -1;
        const auto part = layer.lookupGeomAndPart(id);
        if (part.first) {
            assignment.material = addMaterial(layer.lookupMaterial(id));
            if (layer.lookupVolumeShader(id)) refuse("volumes");
            if (const auto* filters = fs.mScene->getLightFilterLists(id)) {
                for (const pbr::LightFilterList* list : *filters) {
                    if (list && list->getLightFilterCount() > 0) refuse("light filters");
                }
            }
            const pbr::LightPtrList* lights = fs.mScene->getLightPtrList(id);
            if (lights) {
                auto known = lists.find(lights);
                if (known == lists.end()) {
                    const uint32_t first = mLightLists.size();
                    for (const pbr::Light* light : *lights) {
                        const auto index = mLightIndices.find(light);
                        if (index != mLightIndices.end()) mLightLists.push_back(index->second);
                    }
                    known = lists.emplace(lights, std::make_pair(first, uint32_t(mLightLists.size() - first))).first;
                }
                assignment.firstLight = known->second.first;
                assignment.lightCount = known->second.second;
            }
        }
        mAssignments.push_back(assignment);
    }
}

void
NativeScene::addLayers(const FrameState& fs)
{
    using namespace pbr;
    mFrame.layerFloats = 0;
    uint32_t attributeFloats = 0;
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
        } else if (type == AOV_TYPE_STATE_VAR) {
            switch (entry.id()) {
            case AOV_SCHEMA_ID_STATE_P: layer.source = native::LAYER_POSITION; break;
            case AOV_SCHEMA_ID_STATE_WP: layer.source = native::LAYER_WORLD_POSITION; break;
            case AOV_SCHEMA_ID_STATE_NG: layer.source = native::LAYER_NG; break;
            case AOV_SCHEMA_ID_STATE_N: layer.source = native::LAYER_N; break;
            case AOV_SCHEMA_ID_STATE_ST: layer.source = native::LAYER_ST; break;
            case AOV_SCHEMA_ID_STATE_DEPTH: layer.source = native::LAYER_DEPTH; break;
            default: refuse("a render output of surface derivatives, motion or wires"); break;
            }
        } else {
            refuse(type == AOV_TYPE_MATERIAL_AOV ? "material render outputs" : "light path render outputs");
        }
        mLayers.push_back(layer);
    }
    mFrame.layerCount = mLayers.size();
    if (fs.mRequiresDeepBuffer) refuse("deep images");
    if (fs.mRequiresCryptomatteBuffer) refuse("Cryptomatte");
    if (fs.mRequiresHeatMap) refuse("the heat map");
    if (fs.mDisplayFilterCount) refuse("display filters");
}

void
NativeScene::addCamera(const FrameState& fs)
{
    const pbr::Camera& camera = *fs.mScene->getCamera();
    if (camera.getRdlCamera()->getSceneClass().getName() != "PerspectiveCamera") {
        refuse(camera.getRdlCamera()->getSceneClass().getName());
        return;
    }
    const auto& perspective = static_cast<const pbr::ProjectiveCamera&>(camera);
    MaterialReader read(*this, camera.getRdlCamera());

    const Mat4f& toRender = camera.getCamera2Render();
    const auto axis = [&](int i) { return Vec3f(toRender[i][0], toRender[i][1], toRender[i][2]); };
    const Vec3f backward = axis(2);

    // The middle of the lens sees raster positions on a plane one unit away
    Vec3f eye;
    const auto through = [&](float px, float py, float time) {
        mcrt_common::RayDifferential ray;
        camera.createRay(&ray, px, py, time, .5f, .5f, false);
        eye = ray.getOrigin();
        return ray.getDirection() / -dot(ray.getDirection(), backward);
    };
    if (camera.getIsDofEnabled()) {
        read.requireOff("bokeh", "a shaped lens");
        mFrame.lensRadius = perspective.getDofLensRadius();
        mFrame.focusDistance = perspective.getDofFocusDistance();
    }
    const float w = fs.mWidth, h = fs.mHeight;
    if (camera.getMotionBlur()) {
        // Only a camera that moves blurs anything
        for (const float px : { 0.f, w }) {
            const Vec3f atStart = through(px, h * .3f, 0.f), eyeAtStart = eye;
            const Vec3f atEnd = through(px, h * .3f, 1.f);
            if (!isEqual(atStart, atEnd) || !isEqual(eyeAtStart, eye)) refuse("motion blur");
        }
    }
    const Vec3f origin = through(0.f, 0.f, 0.f);
    const Vec3f right = (through(w, 0.f, 0.f) - origin) / w, up = (through(0.f, h, 0.f) - origin) / h;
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

    if (dynamic_cast<const pbr::BoxPixelFilter*>(fs.mPixelFilter)) mFrame.filterType = 0;
    else if (dynamic_cast<const pbr::CubicBSplinePixelFilter*>(fs.mPixelFilter)) mFrame.filterType = 1;
    else if (dynamic_cast<const pbr::QuadraticBSplinePixelFilter*>(fs.mPixelFilter)) mFrame.filterType = 2;
    else refuse("a sharp pixel filter");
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
    mFrame.maxDepth = clamp(vars.get(rdl2::SceneVariables::sMaxDepth), 0, 250);
    mFrame.maxDiffuse = clamp(vars.get(rdl2::SceneVariables::sMaxDiffuseDepth), 0, 250);
    mFrame.maxGlossy = clamp(vars.get(rdl2::SceneVariables::sMaxGlossyDepth), 0, 250);
    mFrame.maxMirror = clamp(vars.get(rdl2::SceneVariables::sMaxMirrorDepth), 0, 250);
    mFrame.maxSubsurface = clamp(vars.get(rdl2::SceneVariables::sMaxSubsurfacePerPath), 0, 250);
    if (!vars.get(rdl2::SceneVariables::sEnableSSS)) mFrame.maxSubsurface = 0;
    mFrame.roughnessClamp = vars.get(rdl2::SceneVariables::sRoughnessClampingFactor);
    mFrame.clampValue = vars.get(rdl2::SceneVariables::sSampleClampingValue);
    mFrame.clampDepth = max(0, vars.get(rdl2::SceneVariables::sSampleClampingDepth));
    mFrame.rouletteThreshold = vars.get(rdl2::SceneVariables::sRussianRouletteThreshold);
    mFrame.shadowFix = int(fs.mShadowTerminatorFix);

    if (fs.mPixelSampleMap) refuse("a sample map");
    if (fs.mTextureBlur != 0.f) refuse("global texture blur");
    if (fs.mFastMode != FastRenderMode::NORMALS || fs.mRenderMode == RenderMode::PROGRESSIVE_FAST) {
        if (fs.mRenderMode == RenderMode::PROGRESSIVE_FAST) refuse("the fast preview mode");
    }
    if (fs.mRenderMode != RenderMode::BATCH && fs.mRenderMode != RenderMode::PROGRESSIVE) {
        refuse("checkpoints and real-time mode");
    }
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
readAttribute(int index, const shading::Intersection& isect, float* out)
{
    const shading::AttributeKey key(index);
    const bool given = isect.isProvided(key);
    switch (key.getType()) {
    case rdl2::TYPE_FLOAT:
        out[0] = given ? isect.getAttribute(shading::TypedAttributeKey<float>(key)) : pos_inf;
        break;
    case rdl2::TYPE_VEC2F: {
        const Vec2f v = given ? isect.getAttribute(shading::TypedAttributeKey<Vec2f>(key)) : Vec2f(pos_inf);
        out[0] = v.x; out[1] = v.y;
        break;
    }
    case rdl2::TYPE_VEC3F: {
        const Vec3f v = given ? isect.getAttribute(shading::TypedAttributeKey<Vec3f>(key)) : Vec3f(pos_inf);
        out[0] = v.x; out[1] = v.y; out[2] = v.z;
        break;
    }
    default: {
        const Color v = given ? isect.getAttribute(shading::TypedAttributeKey<rdl2::Rgb>(key)) : Color(pos_inf);
        out[0] = v.r; out[1] = v.g; out[2] = v.b;
    }
    }
}

int
attributeChannels(int index)
{
    switch (shading::AttributeKey(index).getType()) {
    case rdl2::TYPE_FLOAT: return 1;
    case rdl2::TYPE_VEC2F: return 2;
    default: return 3;
    }
}

} // anonymous namespace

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
    uint64_t corners = 0;
    for (uint32_t i = 0; i < meshes.size(); ++i) {
        const auto* user = static_cast<const geom::internal::BVHUserData*>(meshes[i].mUserData);
        if (!user) continue;
        if (user->mPrimitive->hasAutobump()) refuse("bump added to missing detail");
        mMeshes[meshes[i].mRecord].firstCorner = uint32_t(corners);
        corners += 3ull * meshes[i].mTriangles;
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
    std::vector<std::atomic<bool>> varies(meshes.size());
    std::vector<float> firstValues(meshes.size() * floats);

    const auto visit = [&](mcrt_common::ThreadLocalState* tls, const NativeMeshInput& mesh, uint32_t triangle,
                           int corner, const auto& use) {
        const unsigned* index = mesh.mIndices + 3 * triangle;
        const auto point = [&](int k) {
            const float* v = mesh.mVertices + 4 * index[k];
            return Vec3f(v[0], v[1], v[2]);
        };
        const Vec3f a = point(0), ng = cross(point(1) - a, point(2) - a);
        // Seen from the front, so that nothing is turned over
        mcrt_common::Ray ray(point(corner) + ng, -ng, 0.f, 1.f);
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
            varies[i] = false;
            for (uint32_t t = 0; t < meshes[i].mTriangles && meshes[i].mUserData; ++t) {
                if (meshes[i].mAssignments[t] < 0) continue;
                visit(states[0], meshes[i], t, 0, [&](const shading::Intersection& isect, const Vec3f&) {
                    for (size_t k = 0; k < mAttributeKeys.size(); ++k) {
                        readAttribute(mAttributeKeys[k], isect, &firstValues[i * floats + offsets[k]]);
                    }
                });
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
                visit(tls, mesh, t, c, [&](const shading::Intersection& isect, const Vec3f& ng) {
                    // A collapsed triangle has no side
                    const Vec3f n = isect.isEntering() || isZero(ng) ? isect.getN() : -isect.getN();
                    *out = {packNormal(n), isect.getSt().x, isect.getSt().y};
                    if (!floats || varies[r.mesh].load(std::memory_order_relaxed)) return;
                    for (size_t k = 0; k < mAttributeKeys.size(); ++k) {
                        readAttribute(mAttributeKeys[k], isect, &values[offsets[k]]);
                    }
                    if (memcmp(values.data(), &firstValues[r.mesh * floats], floats * sizeof(float))) {
                        varies[r.mesh].store(true, std::memory_order_relaxed);
                    }
                });
            }
        }
    })) return false;

    if (!floats) return true;
    size_t size = 0;
    for (size_t i = 0; i < meshes.size(); ++i) {
        native::Mesh& mesh = mMeshes[meshes[i].mRecord];
        mesh.firstAttribute = uint32_t(size);
        mesh.attributeStride = varies[i] ? floats : 0;
        size += varies[i] ? 3ull * meshes[i].mTriangles * floats : floats;
    }
    if (size > ~0u) {
        refuse("render outputs of too many different values");
        return false;
    }
    mAttributes.resize(size);
    for (size_t i = 0; i < meshes.size(); ++i) {
        if (!varies[i]) {
            std::copy_n(&firstValues[i * floats], floats, &mAttributes[mMeshes[meshes[i].mRecord].firstAttribute]);
        }
    }
    return run([&](mcrt_common::ThreadLocalState* tls, const Run& r) {
        if (!varies[r.mesh]) return;
        const NativeMeshInput& mesh = meshes[r.mesh];
        float* out = &mAttributes[mMeshes[mesh.mRecord].firstAttribute + 3ull * r.first * floats];
        for (uint32_t t = r.first; t < r.last; ++t) {
            for (int c = 0; c < 3; ++c, out += floats) {
                if (mesh.mAssignments[t] < 0) continue;
                visit(tls, mesh, t, c, [&](const shading::Intersection& isect, const Vec3f&) {
                    for (size_t k = 0; k < mAttributeKeys.size(); ++k) {
                        readAttribute(mAttributeKeys[k], isect, out + offsets[k]);
                    }
                });
            }
        }
    });
}

} // namespace rndr
} // namespace moonray
