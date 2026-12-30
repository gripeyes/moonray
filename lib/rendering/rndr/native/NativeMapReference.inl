// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

int
NativeScene::addMapReferencePosition(std::vector<native::MapInstruction>& program,
                                      const Color& missingValue)
{
    // State::getRefP supplies zero on a missing position. RampMap consumes
    // it directly, while NoiseMap_v2 returns before evaluating the noise.
    native::MapInstruction fallback = {};
    fallback.input = {toNative(missingValue), -1};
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

void
NativeScene::appendNoiseReferenceFallback(const rdl2::SceneObject* map)
{
    const auto& variables = map->getSceneClass().getSceneContext()->getSceneVariables();
    const Color fatal = variables.get(rdl2::SceneVariables::sFatalColor);
    mCurves.insert(mCurves.end(), {fatal.r, fatal.g, fatal.b});
}
