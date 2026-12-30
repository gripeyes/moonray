// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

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
    controls.amountInput = addMapInstruction(nullptr, sWhite, depth, program);
    if (controls.colorA < 0 || controls.colorB < 0 || controls.amountInput < 0) return false;
    op.noiseFractalInput = appendMapInstruction(program, controls);
    return op.noiseFractalInput >= 0;
}
