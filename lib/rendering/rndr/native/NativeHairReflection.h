// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

inline bool prepareHairReflection(const MaterialReader& read, native::Material& material,
                                  const rdl2::SceneVariables& variables)
{
    // This candidate evaluates only the authored primary reflection. Keep
    // refusing every combination that needs the other scattering lobes.
    const int fresnel = read.get<rdl2::Int>("fresnel_type", 1);
    const float ior = read.get<rdl2::Float>("refractive_index", 1.45f);
    if (!read.get<rdl2::Bool>("show_primary_specular", true) ||
        read.get<rdl2::Bool>("show_secondary_specular", true) ||
        read.get<rdl2::Bool>("show_transmission", true) ||
        read.get<rdl2::Bool>("show_multiple_scattering", true) ||
        read.get<rdl2::Bool>("show_hair_glint", false) ||
        !read.get<rdl2::Bool>("use_optimized_sampling", true) ||
        variables.get(rdl2::SceneVariables::sDisableOptimizedHairSampling) ||
        fresnel < 0 || fresnel > 1 || !(ior > 1.f)) {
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
    return true;
}
