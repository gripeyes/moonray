// Copyright 2023-2024 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0


#include <scene_rdl2/scene/rdl2/rdl2.h>

using namespace scene_rdl2;

RDL2_DSO_ATTR_DECLARE

    rdl2::AttributeKey<rdl2::Bool>      attrNormalized;
    rdl2::AttributeKey<rdl2::Bool>      attrApplySceneScale;
    rdl2::AttributeKey<rdl2::Float>     attrRadius;
    rdl2::AttributeKey<rdl2::Int>       attrSidedness;
    DECLARE_ATTR_KEYS_CLEAR_RADIUS

    rdl2::AttributeKey<rdl2::Bool> attrUseShaping;
    rdl2::AttributeKey<rdl2::Float> attrEmissionFocus;
    rdl2::AttributeKey<rdl2::Rgb> attrFocusTint;
    rdl2::AttributeKey<rdl2::Float> attrConeSoftness;
    rdl2::AttributeKey<rdl2::Float> attrConeAngle;

    rdl2::AttributeKey<rdl2::Bool> attrUseIes;
    rdl2::AttributeKey<rdl2::String> attrIesFile;
    rdl2::AttributeKey<rdl2::Float> attrIesAngleScale;
    rdl2::AttributeKey<rdl2::Bool> attrIesNormalize;

RDL2_DSO_ATTR_DEFINE(rdl2::Light)

    attrUseIes = sceneClass.declareAttribute<rdl2::Bool>("use_ies", false);
    sceneClass.setMetadata(attrUseIes, "comment", "Apply a directional photometric profile.");
    sceneClass.setGroup("Properties", attrUseIes);
    attrIesFile = sceneClass.declareAttribute<rdl2::String>("ies_file", "", rdl2::FLAGS_FILENAME);
    sceneClass.setMetadata(attrIesFile, "comment", "LM-63 photometry file.");
    sceneClass.setGroup("Properties", attrIesFile);
    attrIesAngleScale = sceneClass.declareAttribute<rdl2::Float>("ies_angle_scale", 0.f);
    sceneClass.setMetadata(attrIesAngleScale, "comment", "Scale polar angles from the forward or reverse pole. Zero preserves the file.");
    sceneClass.setGroup("Properties", attrIesAngleScale);
    attrIesNormalize = sceneClass.declareAttribute<rdl2::Bool>("ies_normalize", false);
    sceneClass.setMetadata(attrIesNormalize, "comment", "Normalize integrated directional intensity.");
    sceneClass.setGroup("Properties", attrIesNormalize);


    attrNormalized = sceneClass.declareAttribute<rdl2::Bool>("normalized", true);
    sceneClass.setMetadata(attrNormalized, rdl2::SceneClass::sComment,
        "When set to true, the size of the light can be changed without altering the amount of total energy "
        "cast into the scene. This is achieved via scaling the light's radiance by the reciprocal of its "
        "surface area. When set to false, the radiance is used as-is, regardless of surface area.");

    attrApplySceneScale = sceneClass.declareAttribute<rdl2::Bool>("apply_scene_scale", true);
    sceneClass.setMetadata(attrApplySceneScale, "comment", "apply scene scale variable when normalized");
    sceneClass.setMetadata(attrApplySceneScale, rdl2::SceneClass::sComment,
        "Whether to apply scene scale variable when normalized.");

    attrRadius = sceneClass.declareAttribute<rdl2::Float>("radius", 1.0f);
    sceneClass.setMetadata(attrRadius, rdl2::SceneClass::sComment,
        "Radius of the sphere.");
  
    attrSidedness = sceneClass.declareAttribute<rdl2::Int>("sidedness", 0, rdl2::FLAGS_ENUMERABLE);
    sceneClass.setEnumValue(attrSidedness, 0, "regular");
    sceneClass.setEnumValue(attrSidedness, 1, "reverse");
    sceneClass.setMetadata(attrSidedness, rdl2::SceneClass::sComment,
        "When set to 0 (regular), light is emitted from the outward-facing surface of the sphere. "
        "When set to 1 (reverse), light is emitted from the inward-facing surface of the sphere. "
        "There is no mode for emitting from both surfaces at the same time, but two sphere lights "
        "of opposing sidedness can be combined to achieve this effect.");

    attrUseShaping = sceneClass.declareAttribute<rdl2::Bool>("use_shaping", false);
    sceneClass.setMetadata(attrUseShaping, rdl2::SceneClass::sComment,
        "Keep the sphere in reflections and shape its emission about local minus Z.");
    attrEmissionFocus = sceneClass.declareAttribute<rdl2::Float>("emission_focus", 0.0f);
    sceneClass.setMetadata(attrEmissionFocus, rdl2::SceneClass::sComment,
        "Higher values focus the light along its normal. Zero keeps a broad beam.");
    attrFocusTint = sceneClass.declareAttribute<rdl2::Rgb>("focus_tint", rdl2::Rgb(0.f, 0.f, 0.f));
    sceneClass.setMetadata(attrFocusTint, rdl2::SceneClass::sComment,
        "Off-axis multiplier with Use Shaping. Black keeps the focus falloff. White cancels focus.");
    attrConeSoftness = sceneClass.declareAttribute<rdl2::Float>("cone_softness", 0.0f);
    sceneClass.setMetadata(attrConeSoftness, rdl2::SceneClass::sComment,
        "Fraction of the cone softened at its edge, from zero to one.");

    attrConeAngle = sceneClass.declareAttribute<rdl2::Float>("cone_angle", 90.f);
    sceneClass.setMetadata(attrConeAngle, "comment", "Off-axis cutoff in degrees from 0 to 180.");
    DECLARE_ATTRS_CLEAR_RADIUS

    sceneClass.setGroup("Properties", attrNormalized);
    sceneClass.setGroup("Properties", attrApplySceneScale);
    sceneClass.setGroup("Properties", attrRadius);
    sceneClass.setGroup("Properties", attrUseShaping);
    sceneClass.setGroup("Properties", attrEmissionFocus);
    sceneClass.setGroup("Properties", attrFocusTint);
    sceneClass.setGroup("Properties", attrConeSoftness);
    sceneClass.setGroup("Properties", attrConeAngle);
    SET_ATTR_GRP_CLEAR_RADIUS

RDL2_DSO_ATTR_END

