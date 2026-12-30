// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

bool
NativeScene::addNoiseDomain(const MaterialReader& read, unsigned depth,
                           std::vector<native::MapInstruction>& program, native::MapInstruction& op)
{
    native::MapInstruction controls = {};
    controls.input = {toNative(sWhite), -1};
    controls.operation = native::MAP_PACK;
    controls.colorA = addMapOperand(read, "frequency_multiplier", depth, program);
    controls.colorB = addMapOperand(read, "distortion", depth, program);
    if (controls.colorA < 0 || controls.colorB < 0) return false;
    controls.amountInput = controls.colorB;
    op.noiseDomainInput = appendMapInstruction(program, controls);
    op.flags |= native::MAP_NOISE_DOMAIN;
    return op.noiseDomainInput >= 0;
}
