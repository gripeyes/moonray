// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "NativeHairLayerProfile.h"

int
NativeScene::addHairWrapper(const rdl2::Material* object, bool layer)
{
    using namespace native;
    MaterialReader read(*this, object);
    const auto fail = [&](const char* reason) { refuse(reason); return -1; };
    const auto readInput = [&](const char* attribute) {
        const auto* child = read.get<rdl2::SceneObject*>(attribute, nullptr);
        if (!child || !(child->getType() & rdl2::INTERFACE_DWABASEHAIRLAYERABLE)) return -1;
        return addMaterial(child->asA<rdl2::Material>());
    };
    const int first = readInput(layer ? "hair_material_B" : "input_hair_material");
    if (first < 0 || (mMaterials[first].hairModel != HAIR_DIFFUSE &&
                      (layer || mMaterials[first].hairModel != HAIR_REFLECTION)))
        return fail("unsupported or cyclic hair input");
    if (!layer && !read.get<rdl2::Bool>("on", true)) return first;
    const bool foreground = layer && read.get<rdl2::SceneObject*>("hair_material_A", nullptr);
    const int second = foreground ? readInput("hair_material_A") : -1;
    if (foreground && (second < 0 || mMaterials[second].hairModel != HAIR_DIFFUSE))
        return fail("unsupported or cyclic foreground hair input");
    if (layer && !foreground) return first;

    Material out = mMaterials[first];
    if (!layer) out.correctionSource = first + 1;
    const Material other = second < 0 ? out : mMaterials[second];
    const int space = layer ? read.get<rdl2::Int>("blend_color_space", 0) : 0;
    if (space < 0 || space > 2) return fail("invalid hair blend color space");
    const Slot mask = layer ? read.scalar("mask", 1.f) : Slot{};
    const auto appendInstruction = [&](std::vector<MapInstruction>& program, MapInstruction op) {
        return appendMapInstruction(program, op);
    };
    if (layer && !prepareHairLayerProfile(read, out, other, mask, space, mMapInstructions, appendInstruction))
        return fail("unsupported hair layer subsurface profile");
    if (!(other.flags & MATERIAL_NO_CAUSTICS)) out.flags &= ~MATERIAL_NO_CAUSTICS;
    out.flags |= other.flags & MATERIAL_PRESENCE;
    using Field = Slot Material::*;
    const auto prepare = [&](Field field) {
        const bool emission = field == &Material::emission;
        const bool presence = field == &Material::presence;
        std::vector<MapInstruction> program;
        const auto append = [&](MapInstruction op) { return appendMapInstruction(program, op); };
        const auto emit = [&](Slot slot) { return inlineMaterialSlot(mMapInstructions, slot, append); };
        const auto input = [&](Slot slot) {
            const int value = emit(slot);
            if (value < 0) return value;
            MapInstruction op = {};
            clampHairInput(op, emission, value);
            return append(op);
        };
        const int base = input(out.*field);
        if (base < 0) return false;
        if (layer) {
            MapInstruction blend = {};
            blend.input = {toNative(sWhite), -1};
            blend.operation = MAP_DWA_MIX;
            blend.amount = 1.f;
            blend.thresholdMax = -1.f;
            blend.colorA = base;
            blend.colorB = input(other.*field);
            blend.amountInput = emit(mask);
            blend.lowerInput = blend.upperInput = -1;
            if (!presence) blend.flags = space == 1 ? MAP_DWA_HSV : space == 2 ? MAP_DWA_HSL : 0u;
            if (blend.colorB < 0 || blend.amountInput < 0 || append(blend) < 0) return false;
        } else if (prepareHairCorrection(read, emission, base, emit, append) < 0) {
            return false;
        }
        if (!allocateMapRegisters(program) && !scheduleMap(program)) return false;
        program.back().flags |= MAP_END;
        out.*field = {toNative(sWhite), -2 - int(mMapInstructions.size())};
        mMapInstructions.insert(mMapInstructions.end(), program.begin(), program.end());
        return true;
    };
    if (!prepare(&Material::albedo) || !prepare(&Material::hairBack) || !prepare(&Material::emission) ||
        (layer && (out.flags & MATERIAL_PRESENCE) && !prepare(&Material::presence))) {
        return fail("hair parameter program exceeds native map limits");
    }
    const int index = mMaterials.size();
    mMaterials.push_back(out);
    return index;
}
