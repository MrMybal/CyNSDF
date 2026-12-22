# Copyright (c) 2026 CyNSDF Contributors
# SPDX-License-Identifier: MIT

add_executable(cynsdf-tests-vulkan
    main.cpp
    test_vk_parity.cpp
    test_vk_bake_and_quality.cpp
    test_vk_collisions_shadows_csg.cpp
    test_vk_shadow_ao.cpp
    test_vk_csg.cpp
    test_vk_raycast.cpp
)
target_link_libraries(cynsdf-tests-vulkan PRIVATE cynsdf::bake cynsdf::vk cynnl::vk_headless doctest::doctest)
get_target_property(_cynsdf_spv_dir cynsdf_vk CYNSDF_SPIRV_OUTPUT_DIR)

# Test kernels calling the public functions of cynsdf.slang the way an application would.
set(_test_spirv_dir "${CMAKE_CURRENT_BINARY_DIR}/spirv")
set(CYNNL_SLANG_WARNINGS_AS_ERRORS ${CYNSDF_WARNINGS_AS_ERRORS})
set(_test_spirv_files "")
foreach(_kernel IN ITEMS public_shadow_ao public_raycast_bda public_csg)
    cynnl_add_slang_shader(
        NAME ${_kernel}
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${_kernel}.slang"
        ENTRY main
        STAGE compute
        PROFILE spirv_1_6
        NAMESPACE "cynsdf_test::shaders"
        INCLUDE_DIRS "${PROJECT_SOURCE_DIR}/shaders/public"
        EXTRA_ARGS -fvk-use-scalar-layout
        OUTPUT_DIR "${_test_spirv_dir}"
        OUTPUT_HEADER "${_test_spirv_dir}/${_kernel}_spv.hpp"
        DEPENDS ${CYNSDF_PUBLIC_SLANG_DEPS}
    )
    list(APPEND _test_spirv_files "${_test_spirv_dir}/${_kernel}.spv")
endforeach()
add_custom_target(cynsdf_test_spirv DEPENDS ${_test_spirv_files})
add_dependencies(cynsdf-tests-vulkan cynsdf_test_spirv)

target_compile_definitions(cynsdf-tests-vulkan PRIVATE
    CYNSDF_SPIRV_DIR="${_cynsdf_spv_dir}"
    CYNSDF_TEST_SPIRV_DIR="${_test_spirv_dir}")
cynsdf_configure_target(cynsdf-tests-vulkan)
add_test(NAME cynsdf-tests-vulkan COMMAND cynsdf-tests-vulkan)
