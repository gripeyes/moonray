// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

int
NativeScene::addInstanceObjectMap(const rdl2::SceneObject* map, native::MapInstruction& op,
                                  unsigned depth, std::vector<native::MapInstruction>& program)
{
    // TransformSpaceMap's schema. Point and vector differ only in translation.
    constexpr int world = 2, instanceObject = 6, point = 0, vector = 1;
    const MaterialReader read(*this, map);
    const int type = read.get<rdl2::Int>("input_type", -1);
    if (read.get<rdl2::Int>("from_space", -1) != instanceObject ||
        read.get<rdl2::Int>("to_space", -1) != world || (type != point && type != vector)) {
        refuse("TransformSpaceMap");
        return -1;
    }
    op.operation = native::MAP_INSTANCE_OBJECT;
    op.lowerInput = type;
    op.amountInput = addMapOperand(read, "input", depth + 1, program);
    return op.amountInput < 0 ? -1 : appendMapInstruction(program, op);
}

void
NativeScene::resolveInstanceMapAttributes(uint32_t offset)
{
    // The full Mat4f lives only in the instance rows after the mesh channels.
    for (auto& op : mMapInstructions) {
        if (op.operation != native::MAP_INSTANCE_OBJECT) continue;
        op.colorA = offset;
        if (mInstanceObjectAttributeKeys.empty()) {
            mInstanceObjectAttributeKeys = mAttributeKeys;
            mInstanceObjectAttributeKeys.push_back(shading::StandardAttributes::sInstanceObjectTransform.getIndex());
        }
    }
}

const std::vector<int>&
NativeScene::instanceAttributeKeys() const
{
    return mInstanceObjectAttributeKeys.empty() ? mAttributeKeys : mInstanceObjectAttributeKeys;
}

bool
NativeScene::validateInstanceMapMesh(const geom::internal::Primitive* primitive)
{
    if (mInstanceObjectAttributeKeys.empty()) return true;
    const auto* mesh = dynamic_cast<const geom::internal::Mesh*>(primitive);
    const auto* attrs = mesh ? mesh->getAttributes() : nullptr;
    if (!attrs || !attrs->isSupported(shading::StandardAttributes::sInstanceObjectTransform)) return true;
    refuse("mesh instance_object_transform");
    return false;
}
