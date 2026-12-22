// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT
//
// CYNSDF_PROGRAM(name, source, entryPoint, profile, capabilities, defines)

CYNSDF_PROGRAM(sdf_query_fp16,           "sdf_query_distance.slang",      "main", "spirv_1_6", "",                       "")
CYNSDF_PROGRAM(sdf_query_dp4a,           "sdf_query_distance.slang",      "main", "spirv_1_6", "sm_6_4",                 "CYNSDF_DP4A=1")
CYNSDF_PROGRAM(sdf_query_coopvec,        "sdf_query_distance.slang",      "main", "spirv_1_6", "spvCooperativeVectorNV", "CYNSDF_COOPVEC=1 CYNSDF_COOPVEC_SDF_FAST=1")
CYNSDF_PROGRAM(sdf_collision_fp16,       "sdf_particle_collision.slang",  "main", "spirv_1_6", "",                       "")
CYNSDF_PROGRAM(sdf_collision_coopvec,    "sdf_particle_collision.slang",  "main", "spirv_1_6", "spvCooperativeVectorNV", "CYNSDF_COOPVEC=1 CYNSDF_COOPVEC_SDF_FAST=1")
CYNSDF_PROGRAM(sdf_shadow_ao_fp16,       "sdf_soft_shadow_ao.slang",      "main", "spirv_1_6", "",                       "")
CYNSDF_PROGRAM(sdf_shadow_ao_coopvec,    "sdf_soft_shadow_ao.slang",      "main", "spirv_1_6", "spvCooperativeVectorNV", "CYNSDF_COOPVEC=1 CYNSDF_COOPVEC_SDF_FAST=1")
CYNSDF_PROGRAM(sdf_raycast_fp16,         "sdf_raycast.slang",             "main", "spirv_1_6", "",                       "")
CYNSDF_PROGRAM(sdf_raycast_coopvec,      "sdf_raycast.slang",             "main", "spirv_1_6", "spvCooperativeVectorNV", "CYNSDF_COOPVEC=1 CYNSDF_COOPVEC_SDF_FAST=1")
CYNSDF_PROGRAM(sdf_csg_eval_fp16,        "sdf_csg_eval.slang",            "main", "spirv_1_6", "",                       "")
CYNSDF_PROGRAM(sdf_csg_eval_coopvec,     "sdf_csg_eval.slang",            "main", "spirv_1_6", "spvCooperativeVectorNV", "CYNSDF_COOPVEC=1 CYNSDF_COOPVEC_SDF_FAST=1")
CYNSDF_PROGRAM(sdf_pack_eikonal_batch,   "sdf_pack_eikonal_batch.slang",  "main", "spirv_1_6", "",                       "")
CYNSDF_PROGRAM(sdf_eikonal_loss,         "sdf_eikonal_loss.slang",        "main", "spirv_1_6", "",                       "")
CYNSDF_PROGRAM(sdf_indirect_dispatch,    "sdf_indirect_dispatch.slang",   "main", "spirv_1_6", "",                       "")
