// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Keep the existing map refusals until the CPU render comparisons pass.
constexpr bool kTestHairMap = false;
constexpr bool kTestHairColumnMap = false;
constexpr bool kTestHairColorPresetsMap = false;

inline bool isCandidateHairMap(const std::string& type)
{
    return (kTestHairMap && type == "HairMap") ||
           (kTestHairColumnMap && type == "HairColumnMap") ||
           (kTestHairColorPresetsMap && type == "HairColorPresetsMap");
}

template <class Operand, class Append>
bool prepareHairMap(const MaterialReader& read, const std::string& type, const Color& multiplier,
                    native::MapInstruction& op, Operand operand, Append append)
{
    using namespace native;
    if (type == "HairColorPresetsMap") {
        static const Color presets[] = {
            {0.0008f, 0.0008f, 0.0007f}, {0.1669f, 0.1562f, 0.1502f},
            {0.829f, 0.640525f, 0.418645f}, {0.5f, 0.392323f, 0.250527f},
            {0.287f, 0.18693f, 0.09499f}, {0.50543f, 0.17491f, 0.07663f},
            {0.6196f, 0.10853f, 0.04877f}, {0.3577f, 0.0866f, 0.0696f},
            {0.3804f, 0.1175f, 0.056614f}, {0.1115f, 0.056614f, 0.036655f},
            {0.1449f, 0.07382f, 0.05112f}, {0.05261f, 0.03341f, 0.01774f},
            {0.1175f, 0.08513f, 0.0469f}, {0.4159f, 0.2555f, 0.157f},
            {0.07806f, 0.05459f, 0.05459f}
        };
        const unsigned choice = read.get<rdl2::Int>("color", 0);
        const Color preset = choice < sizeof(presets) / sizeof(*presets) ? presets[choice] : sBlack;
        op.input.value = toNative(multiplier * preset);
        return true;
    }
    if (type == "HairColumnMap") {
        MapInstruction missing = {};
        missing.input = {toNative(Color(-1.f)), -1};
        MapInstruction scatter = {};
        scatter.operation = MAP_PRIMVAR;
        scatter.input = {toNative(sWhite), -1};
        scatter.colorA = shading::StandardAttributes::sScatterTag.getIndex();
        scatter.colorB = 1;
        scatter.amountInput = append(missing);
        if (scatter.amountInput < 0) return false;
        op.operation = MAP_HAIR_COLUMN;
        op.amountInput = append(scatter);
        return op.amountInput >= 0;
    }
    op.operation = MAP_HAIR_LENGTH;
    op.colorA = operand("base_color");
    op.colorB = operand("tip_color");
    op.lowerInput = operand("bias");
    op.upperInput = operand("gain");
    op.amountInput = operand("column_uv_color");
    return op.colorA >= 0 && op.colorB >= 0 && op.lowerInput >= 0 &&
           op.upperInput >= 0 && op.amountInput >= 0;
}
