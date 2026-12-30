// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// This node has seven bindable inputs. Separate the geometric classification
// from palette selection so both operations use the existing graph operands.
template <class Reader, class AddOperand, class Append>
int addNativeToonMap(const Reader& read, native::MapInstruction palette, AddOperand operand, Append append)
{
    native::MapInstruction feature{};
    feature.operation = native::MAP_TOON_FEATURE;
    feature.input = {{1.f, 1.f, 1.f}, -1};
    feature.amount = read.template get<rdl2::Int>("mode", 2);
    feature.colorA = operand("outline_threshold");
    feature.colorB = operand("outline_scale");
    feature.lowerInput = operand("crease_threshold");
    feature.upperInput = operand("crease_scale");
    if (std::min({feature.colorA, feature.colorB, feature.lowerInput, feature.upperInput}) < 0) return -1;

    palette.operation = native::MAP_TOON_COLOR;
    palette.amountInput = append(feature);
    palette.lowerInput = operand("fill_color");
    palette.colorA = operand("outline_color");
    palette.colorB = operand("crease_color");
    if (std::min({palette.amountInput, palette.lowerInput, palette.colorA, palette.colorB}) < 0) return -1;
    return append(palette);
}
