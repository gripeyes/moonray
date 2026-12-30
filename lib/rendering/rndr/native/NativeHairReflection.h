// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

inline bool prepareHairReflection(const MaterialReader& read, native::Material& material,
                                  const rdl2::SceneVariables& variables)
{
    const int fresnel = read.get<rdl2::Int>("fresnel_type", 1);
    const float ior = read.get<rdl2::Float>("refractive_index", 1.45f);
    // Glints and the individual-lobe sampler still need CPU comparisons.
    if (read.get<rdl2::Bool>("show_hair_glint", false) ||
        !read.get<rdl2::Bool>("use_optimized_sampling", true) ||
        variables.get(rdl2::SceneVariables::sDisableOptimizedHairSampling) ||
        fresnel < 0 || fresnel > 2 || !(ior > 1.f)) {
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
