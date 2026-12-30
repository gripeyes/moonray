// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

constexpr bool kTestHairDiffuseMaterial = false;
constexpr bool kTestHairMaterialV3 = false;

inline void prepareHairCommon(const MaterialReader& read, native::Material& material)
{
    material.flags |= native::MATERIAL_THIN;
    if (!read.get<rdl2::Bool>("casts_caustics", false)) material.flags |= native::MATERIAL_NO_CAUSTICS;
    if (read.get<rdl2::Float>("presence", 1.f) != 1.f || read.binding("presence")) {
        material.presence = read.scalar("presence", 1.f);
        material.flags |= native::MATERIAL_PRESENCE;
    }
    if (read.get<rdl2::Bool>("show_emission", false)) {
        material.emission = read.color("emission", sWhite);
        material.flags |= native::MATERIAL_DWA_EMISSION;
    }
}

inline bool prepareHairDiffuse(const MaterialReader& read, native::Material& material, unsigned legacyTrials)
{
    prepareHairCommon(read, material);
    material.hairModel = native::HAIR_DIFFUSE;
    const bool independent = read.get<rdl2::Bool>("use_independent_front_and_back_hair_color", false);
    material.albedo = read.color(independent ? "front_hair_color" : "hair_color", sWhite);
    material.hairBack = independent ? read.color("back_hair_color", sWhite) : material.albedo;
    const bool scattering = (read.binding("subsurface_blend") ||
                             read.get<rdl2::Float>("subsurface_blend", 1.f) > 0.f) &&
                            (read.binding("scattering_color") ||
                             !isBlack(read.get<rdl2::Rgb>("scattering_color", sWhite))) &&
                            (read.binding("scattering_radius") ||
                             read.get<rdl2::Float>("scattering_radius", 0.f) > 0.f);
    if (!scattering) return true;
    const int model = read.get<rdl2::Int>("bssrdf", 0);
    if (model < 0 || model > 1 || legacyTrials > 64) return false;
    read.requireOff("sss_trace_set", "hair subsurface trace sets");
    if (read.get<rdl2::Bool>("enable_sss_input_normal", false))
        read.requireOff("input_normal", "a hair subsurface normal map");
    material.diffusion = model + 1;
    material.flags |= native::MATERIAL_WALK | native::MATERIAL_LEGACY_WALK;
    material.scatterDistance = read.color("scattering_color", sWhite);
    material.walkDensity = read.scalar("scattering_radius", 0.f);
    material.hairSubsurface = read.scalar("subsurface_blend", 1.f);
    material.walkExitIor = 1.f;
    return true;
}
