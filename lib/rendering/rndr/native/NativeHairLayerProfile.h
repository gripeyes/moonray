// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

template <class Append>
inline bool prepareHairLayerProfile(const MaterialReader& read, native::Material& first,
                                    const native::Material& second, native::Slot mask, int space,
                                    std::vector<native::MapInstruction>& instructions, Append appendInstruction)
{
    using namespace native;
    if (!first.diffusion && !second.diffusion) return true;
    const int fallback = read.get<rdl2::Int>("fallback_bssrdf", 0) + 1;
    if (fallback < 1 || fallback > 2) return false;

    const auto prepare = [&](MapOperation operation, Slot& output) {
        std::vector<MapInstruction> program;
        const auto append = [&](MapInstruction op) { return appendInstruction(program, op); };
        const auto emit = [&](Slot slot) { return inlineMaterialSlot(instructions, slot, append); };
        const auto clampInput = [&](Slot slot, bool unit) {
            const int input = emit(slot);
            if (input < 0) return input;
            MapInstruction op = {};
            clampHairInput(op, !unit, input);
            return append(op);
        };
        const auto radius = [&](const Material& source) {
            if (!source.diffusion) return emit({toNative(sBlack), -1});
            if (source.hairScattering.flags & HAIR_SCATTER_RESOLVED_RADIUS) return emit(source.scatterDistance);
            MapInstruction multiply = {};
            multiply.input = {toNative(sWhite), -1};
            multiply.operation = MAP_MULTIPLY;
            multiply.colorA = clampInput(source.scatterDistance, true);
            multiply.colorB = clampInput(source.walkDensity, false);
            if (multiply.colorA < 0 || multiply.colorB < 0) return -1;
            return append(multiply);
        };
        MapInstruction blend = {};
        blend.operation = operation;
        blend.input = {toNative(sWhite), -1};
        blend.flags = space == 1 ? MAP_DWA_HSV : space == 2 ? MAP_DWA_HSL : 0u;
        blend.colorA = radius(first);
        blend.colorB = radius(second);
        blend.lowerInput = clampInput(first.hairSubsurface, true);
        blend.upperInput = clampInput(second.hairSubsurface, true);
        blend.amountInput = emit(mask);
        if (blend.colorA < 0 || blend.colorB < 0 || blend.lowerInput < 0 || blend.upperInput < 0 ||
            blend.amountInput < 0 || append(blend) < 0) return false;
        if (!allocateMapRegisters(program) && !scheduleMap(program)) return false;
        program.back().flags |= MAP_END;
        output = {toNative(sWhite), -2 - int(instructions.size())};
        instructions.insert(instructions.end(), program.begin(), program.end());
        return true;
    };

    Slot radius, weight;
    if (!prepare(MAP_HAIR_LAYER_RADIUS, radius) || !prepare(MAP_HAIR_LAYER_WEIGHT, weight)) return false;
    first.scatterDistance = radius;
    first.hairSubsurface = weight;
    first.walkExitIor = 1.f;
    if (!first.diffusion) first.diffusion = second.diffusion;
    else if (second.diffusion && first.diffusion != second.diffusion) first.diffusion = fallback;
    first.flags |= MATERIAL_WALK | MATERIAL_LEGACY_WALK;
    first.hairScattering.flags |= HAIR_SCATTER_RESOLVED_RADIUS;
    return true;
}
