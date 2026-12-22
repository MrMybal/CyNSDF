cmake_minimum_required(VERSION 3.23)

project(CyNSDF
    VERSION 0.1.0
    DESCRIPTION "Cy Neural Signed Distance Field - Real-time 3D neural SDF library on CyNNL 0.4.0 (C++20 + Slang + Vulkan 1.3/1.4)"
    LANGUAGES C CXX
)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(CYNSDF_ENABLE_VULKAN       "Build Vulkan 1.3/1.4 + Slang runtime (cynsdf::vk)"         ON)
option(CYNSDF_EMBED_SPIRV         "Embed compiled SPIR-V compute shaders into cynsdf_vk"      ON)
option(CYNSDF_BUILD_TOOLS         "Build cynsdf-bake CLI tool"                                ${PROJECT_IS_TOP_LEVEL})
option(CYNSDF_BUILD_TESTS         "Build unit and parity tests"                               ${PROJECT_IS_TOP_LEVEL})
option(CYNSDF_BUILD_BENCHMARKS    "Build Vulkan benchmarks (requires Vulkan)"                 ${PROJECT_IS_TOP_LEVEL})
option(CYNSDF_WARNINGS_AS_ERRORS  "Treat compiler warnings as errors on CyNSDF targets"       OFF)
option(CYNSDF_INSTALL             "Generate install rules and the CyNSDF CMake package"       ${PROJECT_IS_TOP_LEVEL})

set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL" CACHE PATH
    "Path to CyNNL 0.4.0 source directory (used when CyNNL is not found via find_package)")

set(CYNSDF_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public"
    CACHE PATH "Directory containing CyNSDF public inline Slang modules (import cynsdf;)")

if(PROJECT_IS_TOP_LEVEL)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

include(GNUInstallDirs)

# ---------------------------------------------------------------------------
# Resolve CyNNL 0.4.0 (zero duplication; never modifies CyNNL)
# ---------------------------------------------------------------------------
if(NOT TARGET cynnl::core)
    set(_cynsdf_cynnl_found FALSE)
    if(EXISTS "${CYNNL_DIR}/CMakeLists.txt")
        # Mirror Vulkan enablement into CyNNL subproject without building CyNNL's own tests/benches
        set(CYNNL_ENABLE_VULKAN ${CYNSDF_ENABLE_VULKAN} CACHE BOOL "" FORCE)
        set(CYNNL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(CYNNL_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
        set(CYNNL_INSTALL OFF CACHE BOOL "" FORCE)
        add_subdirectory("${CYNNL_DIR}" "${CMAKE_BINARY_DIR}/_deps/cynnl" EXCLUDE_FROM_ALL)
        set(_cynsdf_cynnl_found TRUE)
        message(STATUS "CyNSDF: using CyNNL from directory ${CYNNL_DIR}")
    else()
        if(CYNSDF_ENABLE_VULKAN)
            find_package(CyNNL 0.4 CONFIG REQUIRED COMPONENTS core vk)
        else()
            find_package(CyNNL 0.4 CONFIG REQUIRED COMPONENTS core)
        endif()
        set(_cynsdf_cynnl_found TRUE)
        message(STATUS "CyNSDF: using CyNNL from find_package(CyNNL 0.4)")
    endif()
endif()

# Expose public Slang modules
file(GLOB CYNSDF_PUBLIC_SLANG_DEPS CONFIGURE_DEPENDS "${CYNSDF_PUBLIC_SLANG_DIR}/*.slang")
list(SORT CYNSDF_PUBLIC_SLANG_DEPS)
set(CYNSDF_PUBLIC_SLANG_DEPS "${CYNSDF_PUBLIC_SLANG_DEPS}" CACHE INTERNAL "CyNSDF public Slang modules")
set_property(GLOBAL PROPERTY CYNSDF_PUBLIC_SLANG_DIR "${CYNSDF_PUBLIC_SLANG_DIR}")
set_property(GLOBAL PROPERTY CYNSDF_PUBLIC_SLANG_DEPS "${CYNSDF_PUBLIC_SLANG_DEPS}")

# ---------------------------------------------------------------------------
# Compiler warning helper (PRIVATE, never leaks)
# ---------------------------------------------------------------------------
function(cynsdf_configure_target target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus /utf-8)
        if(CMAKE_GENERATOR MATCHES "Visual Studio")
            target_compile_options(${target_name} PRIVATE /MP)
        endif()
        if(CYNSDF_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE /WX)
        endif()
        target_compile_definitions(${target_name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
        if(CYNSDF_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE -Werror)
        endif()
    endif()
endfunction()

# ---------------------------------------------------------------------------
# doctest for tests (reuse CyNNL's bundled MIT doctest when available)
# ---------------------------------------------------------------------------
if(CYNSDF_BUILD_TESTS AND NOT TARGET doctest::doctest)
    set(_cynsdf_doctest_dir "${CYNNL_DIR}/third_party/doctest")
    if(EXISTS "${_cynsdf_doctest_dir}/doctest.h")
        add_library(cynsdf_doctest INTERFACE)
        target_include_directories(cynsdf_doctest SYSTEM INTERFACE "${CYNNL_DIR}/third_party")
        add_library(doctest::doctest ALIAS cynsdf_doctest)
    else()
        find_package(doctest REQUIRED)
    endif()
endif()

# ---------------------------------------------------------------------------
# Generated <cynsdf/version.hpp>
# ---------------------------------------------------------------------------
set(CYNSDF_GENERATED_INCLUDE_DIR "${PROJECT_BINARY_DIR}/include")
configure_file(include/cynsdf/version.hpp.in "${CYNSDF_GENERATED_INCLUDE_DIR}/cynsdf/version.hpp" @ONLY)

# ---------------------------------------------------------------------------
# Target: cynsdf_core (ALIAS cynsdf::core, pure C++20, zero Vulkan)
# ---------------------------------------------------------------------------
add_library(cynsdf_core STATIC
    src/core/types.cpp
    src/core/coarse_grid.cpp
    src/core/asset.cpp
    src/core/mesh_sdf.cpp
    src/core/analytic_sdf.cpp
    src/core/eikonal_loss.cpp
    src/core/csg.cpp
    src/core/cpu_session.cpp
)
add_library(cynsdf::core ALIAS cynsdf_core)

target_include_directories(cynsdf_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CYNSDF_GENERATED_INCLUDE_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(cynsdf_core PUBLIC cxx_std_20)
target_link_libraries(cynsdf_core PUBLIC cynnl::core)
set_target_properties(cynsdf_core PROPERTIES
    EXPORT_NAME core
    DEBUG_POSTFIX d
    CYNSDF_PUBLIC_SLANG_DIR "${CYNSDF_PUBLIC_SLANG_DIR}"
    CYNSDF_PUBLIC_SLANG_DEPS "${CYNSDF_PUBLIC_SLANG_DEPS}"
)
cynsdf_configure_target(cynsdf_core)

# ---------------------------------------------------------------------------
# Target: cynsdf_vk (ALIAS cynsdf::vk, optional Vulkan 1.3/1.4 + Slang)
# ---------------------------------------------------------------------------
if(CYNSDF_ENABLE_VULKAN AND TARGET cynnl::vk AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vk/CMakeLists.txt")
    add_subdirectory(src/vk)
endif()

# ---------------------------------------------------------------------------
# Target: cynsdf_bake (ALIAS cynsdf::bake, CPU + optional GPU baker)
# ---------------------------------------------------------------------------
add_library(cynsdf_bake STATIC
    src/bake/baker.cpp
)
add_library(cynsdf::bake ALIAS cynsdf_bake)
target_include_directories(cynsdf_bake
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CYNSDF_GENERATED_INCLUDE_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(cynsdf_bake PUBLIC cxx_std_20)
target_link_libraries(cynsdf_bake PUBLIC cynsdf::core)
if(CYNSDF_ENABLE_VULKAN AND TARGET cynsdf::vk)
    target_link_libraries(cynsdf_bake PUBLIC cynsdf::vk)
    if(TARGET cynnl::vk_headless)
        target_link_libraries(cynsdf_bake PRIVATE cynnl::vk_headless)
        target_compile_definitions(cynsdf_bake PUBLIC CYNSDF_HAS_VULKAN_BAKER=1)
    endif()
else()
    target_compile_definitions(cynsdf_bake PUBLIC CYNSDF_HAS_VULKAN_BAKER=0)
endif()
set_target_properties(cynsdf_bake PROPERTIES EXPORT_NAME bake DEBUG_POSTFIX d)
cynsdf_configure_target(cynsdf_bake)

# ---------------------------------------------------------------------------
# CLI Tool: cynsdf-bake
# ---------------------------------------------------------------------------
if(CYNSDF_BUILD_TOOLS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/cynsdf_bake_cli.cpp")
    add_executable(cynsdf-bake tools/cynsdf_bake_cli.cpp)
    target_link_libraries(cynsdf-bake PRIVATE cynsdf::bake)
    cynsdf_configure_target(cynsdf-bake)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(CYNSDF_BUILD_TESTS)
    enable_testing()

    add_executable(cynsdf-tests-cpu
        tests/cpu/main.cpp
        tests/cpu/test_asset_crc32.cpp
        tests/cpu/test_mesh_sdf.cpp
        tests/cpu/test_eikonal_grad.cpp
        tests/cpu/test_csg_and_session.cpp
        tests/cpu/test_raycast.cpp
        tests/cpu/test_bake_cpu.cpp
    )
    target_link_libraries(cynsdf-tests-cpu PRIVATE cynsdf::bake doctest::doctest)
    cynsdf_configure_target(cynsdf-tests-cpu)
    add_test(NAME cynsdf-tests-cpu COMMAND cynsdf-tests-cpu)

    if(CYNSDF_ENABLE_VULKAN AND TARGET cynsdf::vk AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan/CMakeLists.txt")
        add_subdirectory(tests/vulkan)
    endif()
endif()

# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
if(CYNSDF_BUILD_BENCHMARKS AND CYNSDF_ENABLE_VULKAN AND TARGET cynsdf::vk AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/CMakeLists.txt")
    add_subdirectory(bench)
endif()

# ---------------------------------------------------------------------------
# Install / Export (enabled when CyNNL is imported via find_package or installed)
# ---------------------------------------------------------------------------
set(_cynsdf_can_export FALSE)
if(TARGET cynnl::core)
    get_target_property(_cynnl_aliased cynnl::core ALIASED_TARGET)
    if(NOT _cynnl_aliased)
        set(_cynsdf_can_export TRUE) # Imported target from find_package(CyNNL)
    endif()
endif()
if(CYNSDF_INSTALL AND _cynsdf_can_export)
    include(CMakePackageConfigHelpers)

    set(CYNSDF_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/CyNSDF" CACHE STRING "")
    set(CYNSDF_INSTALL_SLANGDIR "${CMAKE_INSTALL_DATADIR}/cynsdf/slang" CACHE STRING "")

    set(_cynsdf_install_targets cynsdf_core cynsdf_bake)
    set(_cynsdf_cfg_vulkan FALSE)
    if(TARGET cynsdf_vk)
        set(_cynsdf_cfg_vulkan TRUE)
        list(APPEND _cynsdf_install_targets cynsdf_vk)
    endif()

    install(TARGETS ${_cynsdf_install_targets}
        EXPORT CyNSDFTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )

    install(DIRECTORY include/cynsdf
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        FILES_MATCHING PATTERN "*.hpp"
    )
    install(FILES "${CYNSDF_GENERATED_INCLUDE_DIR}/cynsdf/version.hpp"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/cynsdf"
    )
    install(DIRECTORY "${CYNSDF_PUBLIC_SLANG_DIR}/"
        DESTINATION "${CYNSDF_INSTALL_SLANGDIR}"
        FILES_MATCHING PATTERN "*.slang"
    )
    install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/cynsdf/licenses" RENAME CyNSDF-LICENSE)

    install(EXPORT CyNSDFTargets
        NAMESPACE cynsdf::
        FILE CyNSDFTargets.cmake
        DESTINATION "${CYNSDF_INSTALL_CMAKEDIR}"
    )
    configure_package_config_file(cmake/CyNSDFConfig.cmake.in
        "${PROJECT_BINARY_DIR}/CyNSDFConfig.cmake"
        INSTALL_DESTINATION "${CYNSDF_INSTALL_CMAKEDIR}"
        PATH_VARS CYNSDF_INSTALL_SLANGDIR
    )
    write_basic_package_version_file("${PROJECT_BINARY_DIR}/CyNSDFConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMinorVersion
    )
    install(FILES
        "${PROJECT_BINARY_DIR}/CyNSDFConfig.cmake"
        "${PROJECT_BINARY_DIR}/CyNSDFConfigVersion.cmake"
        DESTINATION "${CYNSDF_INSTALL_CMAKEDIR}"
    )
endif()
