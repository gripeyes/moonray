// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

constexpr bool kTestHairColorCorrectMaterial = false;
constexpr bool kTestHairLayerMaterial = false;

inline void clampHairInput(native::MapInstruction& op, bool emission, int input)
{
    op.operation = native::MAP_HAIR_CLAMP;
    op.input = {toNative(sWhite), -1};
    op.flags = emission ? 0u : native::MAP_UNIT_CLAMP;
    op.colorA = input;
}

template <class Emit, class Append>
int prepareHairCorrection(const MaterialReader& read, bool emission, int input, Emit emit, Append append)
{
    using namespace native;
    MapInstruction op = {};
    op.input = {toNative(sWhite), -1};
    op.operation = MAP_HAIR_GRADE;
    op.flags = emission ? 0u : MAP_UNIT_CLAMP;
    op.colorA = input;
    op.colorB = emit(read.scalar("hue_shift", 0.f));
    op.amountInput = emit(read.scalar("mix", 1.f));
    op.lowerInput = emit(read.scalar("saturation", 1.f));
    const auto tmi = read.get<rdl2::Bool>("TMI_enabled", false) ? read.get<rdl2::Rgb>("TMI", sBlack) : sBlack;
    op.upperInput = emit({toNative(tmi), -1});
    op.gammaInput = emit(read.scalar("gain", 1.f));
    if (op.colorB < 0 || op.amountInput < 0 || op.lowerInput < 0 || op.upperInput < 0 || op.gammaInput < 0) return -1;
    return append(op);
}
