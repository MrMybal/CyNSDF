# Copyright (c) 2026 CyNSDF Contributors
# SPDX-License-Identifier: MIT

add_executable(cynsdf-tests-vulkan
    main.cpp
    test_vk_parity.cpp
    test_vk_bake_and_quality.cpp
    test_vk_collisions_shadows_csg.cpp
)
target_link_libraries(cynsdf-tests-vulkan PRIVATE cynsdf::bake cynsdf::vk cynnl::vk_headless doctest::doctest)
get_target_property(_cynsdf_spv_dir cynsdf_vk CYNSDF_SPIRV_OUTPUT_DIR)
target_compile_definitions(cynsdf-tests-vulkan PRIVATE CYNSDF_SPIRV_DIR="${_cynsdf_spv_dir}")
cynsdf_configure_target(cynsdf-tests-vulkan)
add_test(NAME cynsdf-tests-vulkan COMMAND cynsdf-tests-vulkan)
