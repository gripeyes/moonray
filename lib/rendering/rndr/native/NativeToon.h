// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Included by NativeScene.cc after MaterialReader and the ramp-control headers.
namespace {

bool readToonRamp(const MaterialReader& read, int model, std::vector<float>& curves,
                 native::ToonData& toon)
{
    using namespace native;
    toon.version = model;
    if (model == 0) {
        toon.terminatorShift = read.scalar("terminator_shift", .05f);
        toon.flatness = read.scalar("diffuse_flatness", 0.f);
        toon.falloff = read.scalar("diffuse_flatness_falloff", 0.f);
        return true;
    }
    if (model != 1 && model != 2) return false;
    toon.extendRamp = read.get<rdl2::Bool>("extend_ramp", false);
    auto positions = read.get<rdl2::FloatVector>("positions", {});
    auto colors = read.get<rdl2::RgbVector>("colors", {});
    const auto modes = read.get<rdl2::IntVector>("interpolations", {});
    if (positions.empty() || positions.size() > ispc::RAMP_MAX_POINTS ||
        positions.size() != colors.size() || positions.size() != modes.size()) return false;
    const float inputScale = read.get<rdl2::Float>("ramp_input_scale", 1.f);
    if (!std::isfinite(inputScale) || inputScale <= 0.f) return false;
    toon.inputScale = read.scalar("ramp_input_scale", 1.f);

    ispc::RampInterpolatorMode interpolators[ispc::RAMP_MAX_POINTS];
    for (size_t i = 0; i < positions.size(); ++i) {
        const auto offset = "ramp_position_offset" + std::to_string(i);
        const auto multiplier = "ramp_color_multiplier" + std::to_string(i);
        if (read.binding(offset.c_str()) || read.binding(multiplier.c_str())) return false;
        positions[i] += read.get<rdl2::Float>(offset.c_str(), 0.f);
        colors[i] = colors[i] * read.get<rdl2::Rgb>(multiplier.c_str(), sWhite);
        const auto& c = colors[i];
        if (!std::isfinite(positions[i]) || !std::isfinite(c.r) || !std::isfinite(c.g) || !std::isfinite(c.b) ||
            modes[i] < RAMP_STEP || modes[i] > RAMP_MONOTONE_CUBIC) return false;
        interpolators[i] = static_cast<ispc::RampInterpolatorMode>(modes[i]);
    }

    shading::ColorRampControl ramp;
    ramp.init(positions.size(), positions.data(), colors.data(), interpolators,
              ispc::COLOR_RAMP_CONTROL_SPACE_RGB, false);
    const auto& points = *ramp.asIspc();
    toon.rampOffset = curves.size();
    toon.rampCount = points.mNumEntries;
    for (int i = 0; i < points.mNumEntries; ++i) {
        const auto& c = points.mOutputs[i];
        const auto& slope = points.mSlopes[i];
        curves.insert(curves.end(), {points.mInputs[i], c.r, c.g, c.b,
            float(points.mInterpolators[i]), slope.r, slope.g, slope.b});
    }
    return true;
}

} // namespace
