// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

int
NativeScene::addSwitchMap(const rdl2::SceneObject* map, native::MapInstruction& op, const Color& value,
                         unsigned depth, std::vector<native::MapInstruction>& program)
{
    const MaterialReader read(*this, map);
    const float choice = read.get<rdl2::Float>("choice", 0.f);
    const float rounded = std::round(choice);
    // Scalar and ISPC round half-way choices differently.
    if ((!isZero(choice) && read.binding("choice")) ||
        !(rounded >= -2147483648.f && rounded < 2147483648.f) ||
        (choice > 0.f && rounded - choice == .5f && static_cast<int>(rounded) % 2)) {
        refuse(map->getSceneClass().getName() + " with varying, ambiguous or invalid choice");
        return -1;
    }

    const int selected = std::max(0, static_cast<int>(rounded)) % 64;
    const auto name = "input" + std::to_string(selected);
    if (map->getSceneClass().getName() == "SwitchColorMap")
        return addMapInstruction(read.binding(name.c_str()), value * read.get<rdl2::Rgb>(name.c_str(), sWhite),
                                 depth + 1, program);

    const float factor = read.get<rdl2::Float>(name.c_str(), 1.f);
    const auto* binding = isZero(factor) ? nullptr : read.binding(name.c_str());
    if (!binding) return addMapInstruction(nullptr, value * factor, depth + 1, program);

    const int input = addMapInstruction(binding, sWhite, depth + 1, program);
    if (input < 0) return -1;
    op.operation = native::MAP_CHANNEL_COLOR;
    op.colorA = op.colorB = op.amountInput = input;
    op.thresholdMin = op.thresholdMax = op.amount = factor;
    return appendMapInstruction(program, op);
}
