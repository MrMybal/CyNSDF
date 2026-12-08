# Copyright (c) 2026 CyNSDF Contributors
# SPDX-License-Identifier: MIT

add_executable(cynsdf-bench main.cpp)
target_link_libraries(cynsdf-bench PRIVATE cynsdf::bake cynsdf::vk cynnl::vk_headless)
cynsdf_configure_target(cynsdf-bench)
