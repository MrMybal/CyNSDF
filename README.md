<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="docs/TechnicalReference.md">Technical reference</a><br>
      <a href="https://github.com/MrMybal/CyNSDF">Repository</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>Cy Neural Signed Distance Field</strong><br>
      <sub>C++20 · CPU · Vulkan 1.3 · Slang</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.1.0</strong></a><br><strong>Source build</strong></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNSDF</h1>

**CyNSDF** converts a triangle mesh or an analytic shape into a signed distance field. A simulation can query how far a particle lies from a surface, while a renderer can use the same asset for shadows and ambient occlusion.

> **0.1.0** · Very thin geometry may escape raycasts. See the [version notes and limitations](VERSION.md) and the [issue tracker](https://github.com/MrMybal/CyNSDF/issues).

| Surface normals of the arch, torus and overhang | Soft shadows from the same field |
|:---:|:---:|
| [![Surface normals of the arch, torus and overhang](assets/screenshots/sdf_normals.png)](assets/screenshots/sdf_normals.png) | [![Soft shadows from the same field](assets/screenshots/sdf_soft_shadows.png)](assets/screenshots/sdf_soft_shadows.png) |

## From geometry to distance queries

`cynsdf-bake` accepts a Wavefront OBJ or a built-in shape and writes a `.cynsdf` asset. A coarse grid rejects distant regions quickly. A neural field estimates distances near the surface.

- **Collision.** Query distances for a batch of particles and evaluate normals where contact occurs.
- **Picking.** Use `CpuSdfSession::raycast` or `raycastBatch` for the first entry into a solid. The GPU equivalents are `recordRaycast` and `cynsdfRaycast`.
- **Rendering.** Combine transformed instances with union, intersection or subtraction. Use the resulting field for soft shadows and ambient occlusion in a raster renderer.

---

## Installation

Build from source with a C++20 compiler, CMake 3.23 or newer and Ninja. On Windows, use an x64 Visual Studio developer shell. The CPU path runs without a GPU, Vulkan or Slang.

Use [CyNNL 0.4.2](https://github.com/MrMybal/CyNNL) in a sibling directory. The library also accepts CyNNL 0.4.0 as its minimum version.

## Source, build and required libraries

### Build and test on CPU

Start in an empty directory. If you already have CyNNL, skip its clone and point `CYNNL_DIR` to the existing checkout.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNSDF.git
cd CyNSDF
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNNL_DIR=../CyNNL -DCYNSDF_ENABLE_VULKAN=OFF -DCYNSDF_INSTALL=OFF
cmake --build build/cpu
ctest --test-dir build/cpu --output-on-failure
```

### Bake a sphere

```sh
./build/cpu/cynsdf-bake --analytic sphere --backend cpu --preset tiny --steps 4 --batch 256 --output build/cpu/sphere.cynsdf
```

This short run writes `build/cpu/sphere.cynsdf`. Use `--analytic cave_scene` for the illustrated geometry or replace `--analytic sphere` with `--input model.obj`. Omit the four-step limit for normal training.

### Integrate with your renderer

Link `cynsdf::core` for queries, `cynsdf::bake` for asset generation and `cynsdf::vk` for GPU dispatch. Import `cynsdf` in Slang to query distances and normals directly from a shader.

<details>
<summary><strong>Build the optional Vulkan backend</strong></summary>

Use a Vulkan 1.3 or newer device and driver with the features required by your chosen backend. Put `slangc` on `PATH` or set `CYNNL_SLANGC_PATH` to the executable. The commands below disable automatic compiler downloads.

```sh
cmake -S . -B build/vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNNL_DIR=../CyNNL -DCYNSDF_ENABLE_VULKAN=ON -DCYNNL_FETCH_SLANG=OFF -DCYNSDF_INSTALL=OFF
cmake --build build/vk
ctest --test-dir build/vk --output-on-failure
```

By default the library embeds SPIR-V. Set `-DCYNSDF_EMBED_SPIRV=OFF` to load shader binaries at runtime.

</details>

---

## License

CyNSDF is distributed under the [MIT License](LICENSE). Keep the copyright and permission notices when redistributing the code.

### Libraries and tools

| Component · source | License · terms | Use and scope |
|---|---|---|
| [CyNNL 0.4.2](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | Neural network runtime on CPU and, optionally, Vulkan. |
| [Vulkan-Headers 1.4.350](https://github.com/MrMybal/CyNNL/tree/main/third_party/vulkan-headers) | [Apache-2.0 OR MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/vulkan-headers/LICENSE.md) | Vulkan declarations for GPU builds. |
| [volk 1.4.350](https://github.com/MrMybal/CyNNL/tree/main/third_party/volk) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/volk/LICENSE.md) | Loads Vulkan entry points in GPU builds. |
| [doctest 2.4.11](https://github.com/MrMybal/CyNNL/tree/main/third_party/doctest) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/doctest/LICENSE.txt) | Test suites only. |
| [Slang 2026.23.1](https://github.com/shader-slang/slang/tree/v2026.23.1) | [Apache-2.0 WITH LLVM-exception](https://github.com/shader-slang/slang/blob/v2026.23.1/LICENSE) | Compiles GPU shaders to SPIR-V at build time. |

## References and links

- [Technical reference, examples and measurements](docs/TechnicalReference.md)
- [CPU queries and raycasts](include/cynsdf/core/cpu_session.hpp)
- [Mesh and analytic baker](include/cynsdf/bake/baker.hpp)
- [Vulkan session](include/cynsdf/vk/vk_session.hpp)
- [Public Slang module](shaders/public/cynsdf.slang)
- [CyNNL dependency notices](https://github.com/MrMybal/CyNNL/blob/main/third_party/README.md)
- [Version notes](VERSION.md)
- [Source repository](https://github.com/MrMybal/CyNSDF)
- [Issues](https://github.com/MrMybal/CyNSDF/issues)
