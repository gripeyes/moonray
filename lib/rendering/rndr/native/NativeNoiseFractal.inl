// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

bool
NativeScene::qualifyNoiseLevelBinding(const MaterialReader& read)
{
    const float factor = read.get<rdl2::Float>("max_level", 1.f);
    if (!std::isfinite(factor)) return false;
    if (isZero(factor)) return true;

    const auto* binding = read.binding("max_level");
    const auto& type = binding->getSceneClass().getName();
    const MaterialReader child(*this, binding);
    const auto bounded = [factor](const Color& color) {
        // Upper-bound the magnitude for every summation order. Preserve
        // headroom at the native loop limit for floating-point rounding.
        const double magnitude = std::abs(double(color.r)) + std::abs(double(color.g)) + std::abs(double(color.b));
        return magnitude < std::numeric_limits<float>::max() &&
               std::abs(double(factor)) * magnitude < 3.0 * (native::kNoiseMaxLevels - .001f);
    };
    if (type == "ConstantScalarMap") return bounded(Color(child.get<rdl2::Float>("scalar_value", 1.f)));
    if (type == "ConstantColorMap") return bounded(child.get<rdl2::Rgb>("color_value", sWhite));
    if (type == "CheckerboardMap")
        return bounded(child.get<rdl2::Rgb>("color_A", sBlack)) &&
               bounded(child.get<rdl2::Rgb>("color_B", sWhite));
    return false;
}

bool
NativeScene::addNoiseFractal(const MaterialReader& read, unsigned depth,
                            std::vector<native::MapInstruction>& program, native::MapInstruction& op)
{
    native::MapInstruction controls = {};
    controls.input = {toNative(sWhite), -1};
    controls.operation = native::MAP_CHANNEL_COLOR;
    controls.thresholdMin = read.get<rdl2::Float>("lacunarity", 2.f);
    controls.thresholdMax = read.get<rdl2::Float>("persistence", .5f);
    controls.colorA = addMapInstruction(isZero(controls.thresholdMin) ? nullptr : read.binding("lacunarity"),
                                        sWhite, depth, program);
    controls.colorB = addMapInstruction(isZero(controls.thresholdMax) ? nullptr : read.binding("persistence"),
                                        sWhite, depth, program);
    controls.amount = read.get<rdl2::Float>("max_level", 1.f);
    controls.amountInput = addMapInstruction(isZero(controls.amount) ? nullptr : read.binding("max_level"),
                                             sWhite, depth, program);
    if (controls.colorA < 0 || controls.colorB < 0 || controls.amountInput < 0) return false;
    op.noiseFractalInput = appendMapInstruction(program, controls);
    return op.noiseFractalInput >= 0;
}
