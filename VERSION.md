# CyNSDF 0.1.0

[English](VERSION.md) · [Français](VERSION.fr.md) · [README](README.md) · [MIT](LICENSE)

The [CMake project](CMakeLists.txt) declares source version **0.1.0**. The notes below cover the current source tree.

## Changes since the initial implementation

- Raycasts return the first entry point into a solid and its normal. CPU and Vulkan sessions both support batches.
- Mesh preparation rejects invalid indices and non-finite vertices. It corrects reversed parts and handles degenerate triangles when deciding the sign.
- Collision, shadow and occlusion queries account for scene scale. The coarse grid no longer darkens soft shadows.
- A particle whose centre is deep inside a solid leaves it in one collision pass, on the CPU and the GPU. It went back and forth between two faces and could stay inside. Ordinary contacts are resolved as before.
- Distant instances can be skipped during solid modelling. GPU evaluation ignores instances whose asset is missing.

## Integration limits

A ray can miss a solid thinner than one thousandth of the domain size. Check the smallest feature you need to pick or collide with against the chosen domain. The short example in the README checks file creation only.

See the [technical reference](docs/TechnicalReference.md) for examples and the [issue tracker](https://github.com/MrMybal/CyNSDF/issues) for current reports.
