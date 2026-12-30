// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

bool
NativeScene::addNoiseTransform(const MaterialReader& read, unsigned depth,
                              std::vector<native::MapInstruction>& program, native::MapInstruction& op,
                              int transformOrder, int rotationOrder)
{
    using namespace native;
    MapInstruction transform = {};
    transform.input = {toNative(sWhite), -1};
    transform.operation = MAP_NOISE_TRANSFORM;
    transform.lowerInput = op.lowerInput;
    transform.upperInput = transformOrder * 6 + rotationOrder;
    transform.amountInput = (op.lowerInput == NOISE_INPUT || op.lowerInput == NOISE_REFERENCE) ? op.amountInput : -1;
    transform.colorA = addMapOperand(read, "translation", depth, program);
    transform.colorB = addMapOperand(read, "rotation", depth, program);
    transform.noiseScaleInput = addMapOperand(read, "scale", depth, program);
    if (transform.colorA < 0 || transform.colorB < 0 || transform.noiseScaleInput < 0) return false;
    transform.noiseTransformDomainInput = (op.flags & MAP_NOISE_DOMAIN) ? op.noiseDomainInput : -1;
    transform.thresholdMax = read.get<rdl2::Float>("frequency_multiplier", 1.f);
    op.amountInput = appendMapInstruction(program, transform);
    op.lowerInput = op.lowerInput == NOISE_REFERENCE ? NOISE_TRANSFORMED_REFERENCE : NOISE_TRANSFORMED;
    return op.amountInput >= 0;
}
