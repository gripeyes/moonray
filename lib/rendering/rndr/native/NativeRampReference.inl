// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

int
NativeScene::addRampReferencePosition(std::vector<native::MapInstruction>& program)
{
    // RampMap consumes ref_P in its authored space. State::getRefP returns
    // zero when the key is absent, and RampMap ignores its success flag.
    native::MapInstruction fallback = {};
    fallback.input = {toNative(sBlack), -1};
    const int missing = appendMapInstruction(program, fallback);
    if (missing < 0) return -1;

    native::MapInstruction position = {};
    position.operation = native::MAP_PRIMVAR;
    position.input = {toNative(sWhite), -1};
    position.colorA = shading::StandardAttributes::sRefP.getIndex();
    position.colorB = 3;
    position.amountInput = missing;
    return appendMapInstruction(program, position);
}
