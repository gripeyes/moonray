// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

inline void prepareHairGlints(const MaterialReader& read, native::HairScatteringSlots& scattering,
                              std::vector<native::MapInstruction>& instructions)
{
    using namespace native;
    scattering.flags |= HAIR_SCATTER_GLINT;
    scattering.glintRoughness = read.scalar("glint_roughness", .5f);
    scattering.glintMinTwists = read.scalar("glint_min_twists", 1.5f);
    scattering.glintMaxTwists = read.scalar("glint_max_twists", 2.5f);
    scattering.glintEccentricity = read.scalar("glint_eccentricity", .85f);
    scattering.glintSaturation = read.scalar("glint_saturation", .5f);
    const auto& lo = scattering.glintMinTwists;
    const auto& hi = scattering.glintMaxTwists;
    scattering.glintTag = {toNative(sBlack), -1};
    if (lo.texture == -1 && hi.texture == -1 && isEqual(lo.value.x, hi.value.x)) return;

    MapInstruction missing = {}, scatter = {};
    missing.input = {toNative(sBlack), -1};
    scatter.operation = MAP_PRIMVAR;
    scatter.input = {toNative(sWhite), -1};
    scatter.colorA = shading::StandardAttributes::sScatterTag.getIndex();
    scatter.colorB = 1;
    scatter.amountInput = 0;
    scatter.flags = MAP_END;
    scattering.glintTag = {toNative(sWhite), -2 - int(instructions.size())};
    instructions.push_back(missing);
    instructions.push_back(scatter);
}

inline bool prepareHairReflection(const MaterialReader& read, native::Material& material,
                                  const rdl2::SceneVariables& variables,
                                  std::vector<native::MapInstruction>& instructions)
{
    const int fresnel = read.get<rdl2::Int>("fresnel_type", 1);
    const float ior = read.get<rdl2::Float>("refractive_index", 1.45f);
    if (fresnel < 0 || fresnel > 2 || !(ior > 1.f)) {
        return false;
    }

    prepareHairCommon(read, material);
    material.hairModel = native::HAIR_REFLECTION;
    material.albedo = material.hairBack = read.color("hair_color", sWhite);
    material.hairRoughness = read.scalar("primary_specular_roughness", .5f);
    material.hairShift = read.scalar("primary_specular_offset", -3.f);
    material.hairTint = read.color("primary_specular_tint", sWhite);
    material.hairIor = ior;
    material.hairFresnel = fresnel;
    auto& scattering = material.hairScattering;
    if (!read.get<rdl2::Bool>("use_optimized_sampling", true) ||
        variables.get(rdl2::SceneVariables::sDisableOptimizedHairSampling)) {
        scattering.flags |= native::HAIR_SCATTER_SEPARATE;
    }
    if (fresnel == 2) scattering.cuticleThickness = read.scalar("cuticle_layer_thickness", .1f);
    if (read.get<rdl2::Bool>("show_primary_specular", true)) scattering.flags |= native::HAIR_SCATTER_R;
    if (read.get<rdl2::Bool>("show_multiple_scattering", true)) scattering.flags |= native::HAIR_SCATTER_TRRT;
    if (read.get<rdl2::Bool>("show_secondary_specular", true)) {
        scattering.flags |= native::HAIR_SCATTER_TRT;
        scattering.secondaryTint = read.color("secondary_specular_tint", sWhite);
        scattering.secondaryShift = read.scalar("secondary_specular_offset", -4.5f);
        if (read.get<rdl2::Bool>("use_independent_secondary_specular_roughness", false)) {
            scattering.flags |= native::HAIR_INDEPENDENT_TRT;
            scattering.secondaryRoughness = read.scalar("independent_secondary_specular_roughness", .4f);
        }
        if (read.get<rdl2::Bool>("show_hair_glint", false)) prepareHairGlints(read, scattering, instructions);
    }
    scattering.transmissionAzimuthalRoughness = read.scalar("transmission_azimuthal_roughness", 1.f);
    if (read.get<rdl2::Bool>("show_transmission", true)) {
        scattering.flags |= native::HAIR_SCATTER_TT;
        scattering.transmissionTint = read.color("transmission_tint", sWhite);
        scattering.transmissionShift = read.scalar("transmission_offset", -1.5f);
        scattering.transmissionSaturation = read.scalar("direct_transmission_saturation", 1.f);
        if (read.get<rdl2::Bool>("use_independent_transmission_roughness", false)) {
            scattering.flags |= native::HAIR_INDEPENDENT_TT;
            scattering.transmissionRoughness = read.scalar("independent_transmission_roughness", .1f);
        }
    }
    return true;
}
