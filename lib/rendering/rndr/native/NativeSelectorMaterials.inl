// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

namespace {

constexpr unsigned kSelectorWalk = 3;

unsigned
selectorSubsurface(const native::Material& material)
{
    if (material.backMaterial) return material.diffusion;
    if (material.flags & native::MATERIAL_WALK) return material.diffusion ? material.diffusion : kSelectorWalk;
    return 0;
}

bool
usesSelectorLobes(const native::Material& material)
{
    return material.layers >= 0 || material.metalFilm >= 0 ||
           material.conductorFilm >= 0 || material.dielectricFilm >= 0;
}

} // namespace

int
NativeScene::addSelector(const rdl2::Material* object, const std::string& type)
{
    using namespace native;
    const MaterialReader read(*this, object);
    int& index = mMaterialIndices[object];
    index = -1; // A selector reached again while resolving its inputs is invalid.
    read.requireOff("sss_trace_set", "a DWA selector with an explicit subsurface trace set");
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
        const Material& material = mMaterials[childIndex];
        if (material.backMaterial) refuse("nested two-sided DWA material selection"); // Phase 1 gate.
        if (material.frontMaterial < 0) {
            refuse("an empty DWA switch as a selector child");
            return -1;
        }
        if (usesSelectorLobes(material)) refuse(type + " with layered or filmed child shading"); // Phase 1 gate.
        MaterialReader(*this, child).requireOff("prevent_light_culling", "a selector child preventing light culling");
        return childIndex;
    };

    const auto packChild = [&](int base, unsigned profile) {
        Material child = mMaterials[base];
        bool copy = usesSelectorLobes(child) || (child.flags & MATERIAL_PIGMENT);
        if (child.flags & MATERIAL_WALK) {
            if (profile != selectorSubsurface(child)) {
                if (profile == kSelectorWalk) {
                    refuse("a DWA selector switching legacy diffusion to random walk");
                    return -1;
                }
                if (child.flags & MATERIAL_LEGACY_WALK) {
                    child.diffusion = profile;
                } else {
                    // A custom-walk child fills walk distance, leaving the
                    // radius used by the selector's diffusion profile black.
                    child.flags &= ~uint32_t(MATERIAL_WALK);
                }
                copy = true;
            }
        }
        if (!copy) return base;
        // Selectors resolve the child's parameters and invoke generic lobe
        // creation, bypassing DwaBase's film, physical layers and pigment shade.
        child.layers = child.metalFilm = child.conductorFilm = child.dielectricFilm = -1;
        child.filmTarget = 0;
        child.flags &= ~uint32_t(MATERIAL_PIGMENT);
        child.correctionSource = base + 1; // Copy the child's light sets after assignment packing.
        const int packed = mMaterials.size();
        mMaterials.push_back(child);
        return packed;
    };

    if (type == "DwaSwitchMaterial") {
        const int choice = read.get<rdl2::Int>("choice", 0);
        if (choice < 0 || choice >= 64) {
            refuse("DwaSwitchMaterial choice outside 0 to 63");
            return -1;
        }
        const std::string name = "material" + std::to_string(choice);
        if (!read.get<rdl2::SceneObject*>(name.c_str(), nullptr)) {
            refuse(type + " requires a valid DWA child on " + name); // Phase 1 gate.
            Material empty = {};
            empty.frontMaterial = -1;
            index = mMaterials.size();
            mMaterials.push_back(empty);
            return index;
        }
        const int child = addChild(name.c_str());
        if (child < 0) return -1;
        if (mMaterials[child].backMaterial) return index = child;
        return index = packChild(child, selectorSubsurface(mMaterials[child]));
    }

    const int front = addChild("front_material");
    const int back = addChild("back_material");
    if (front < 0 || back < 0) return -1;
    const auto& a = mMaterials[front];
    const auto& b = mMaterials[back];
    const unsigned frontProfile = selectorSubsurface(a);
    const unsigned backProfile = selectorSubsurface(b);
    if (frontProfile != backProfile) refuse("two-sided scattering with different subsurface profiles"); // Phase 1 gate.

    const uint32_t differing = a.flags ^ b.flags;
    const auto beckmann = [](const Material& m) {
        return (m.backMaterial || m.specular.texture != -1 || !isZero(m.specular.value.x)) &&
               (m.flags & MATERIAL_BECKMANN);
    };
    const bool frontBeckmann = beckmann(a);
    const bool backBeckmann = beckmann(b);
    Material sided = {};
    sided.flags = MATERIAL_THIN;
    sided.fiberRoughness = max(a.fiberRoughness, b.fiberRoughness);
    sided.diffusion = !frontProfile || !backProfile ? max(frontProfile, backProfile) : frontProfile;
    if (frontProfile && backProfile && frontProfile != backProfile) {
        const int fallback = read.get<rdl2::Int>("fallback_bssrdf", 0);
        if (fallback < 0 || fallback > 2) {
            refuse("an invalid two-sided subsurface fallback");
            return -1;
        }
        sided.diffusion = fallback + 1;
    }
    if (frontBeckmann != backBeckmann ? read.get<rdl2::Int>("fallback_specular_model", 1) == 0 : frontBeckmann) {
        sided.flags |= MATERIAL_BECKMANN;
    }
    if (differing & MATERIAL_BECKMANN_COAT
            ? read.get<rdl2::Int>("fallback_outer_specular_model", 1) == 0
            : a.flags & MATERIAL_BECKMANN_COAT) {
        sided.flags |= MATERIAL_BECKMANN_COAT;
    }
    if (differing & MATERIAL_BENDING_COAT
            ? read.get<rdl2::Bool>("fallback_clearcoat_use_bending", true)
            : a.flags & MATERIAL_BENDING_COAT) {
        sided.flags |= MATERIAL_BENDING_COAT;
    }
    // C++ uses the innermost two-sided lobe uniforms. ISPC passes the outer
    // uniforms through. Flatten the same-entering branch when they agree.
    for (const int child : {front, back}) {
        const auto& nested = mMaterials[child];
        if (!nested.backMaterial) continue;
        if ((nested.flags ^ sided.flags) & kSidedUniformFlags || nested.diffusion != sided.diffusion) {
            refuse("nested DWA selectors with different scalar and vector lobe uniforms");
            return -1;
        }
    }
    const int first = a.backMaterial ? a.frontMaterial - 1 : front;
    const int second = b.backMaterial ? b.backMaterial - 1 : back;
    if ((mMaterials[first].flags ^ mMaterials[second].flags) & MATERIAL_NO_CAUSTICS) {
        refuse("DwaTwoSidedMaterial with mixed caustic settings");
        return -1;
    }
    const int packedFront = packChild(first, sided.diffusion);
    const int packedBack = packChild(second, sided.diffusion);
    if (packedFront < 0 || packedBack < 0) return -1;
    sided.frontMaterial = packedFront + 1;
    sided.backMaterial = packedBack + 1;
    index = mMaterials.size();
    mMaterials.push_back(sided);
    return index;
}
