// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

bool
NativeScene::addNoiseRemap(const MaterialReader& read, unsigned depth,
                           std::vector<native::MapInstruction>& program, native::MapInstruction& op)
{
    native::MapInstruction controls = {};
    controls.input = {toNative(sWhite), -1};
    controls.operation = native::MAP_PACK;
    controls.colorA = addMapOperand(read, "amplitude", depth, program);
    controls.colorB = addMapOperand(read, "bias", depth, program);
    controls.amountInput = addMapOperand(read, "gain", depth, program);
    if (controls.colorA < 0 || controls.colorB < 0 || controls.amountInput < 0) return false;
    op.upperInput = appendMapInstruction(program, controls);
    if (op.upperInput < 0) return false;
    op.noiseFractalInput = -1;
    op.noiseEdgesInput = -1;
    if (op.flags & native::MAP_NOISE_SMOOTH) {
        op.noiseEdgesInput = addMapOperand(read, "smoothstep", depth, program);
        if (op.noiseEdgesInput < 0) return false;
    }
    return true;
}
