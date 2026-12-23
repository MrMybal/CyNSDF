# CyNSDF — Cy Neural Signed Distance Field

[Source version 0.1.0](CMakeLists.txt) · [GitHub](https://github.com/MrMybal/CyNSDF) · [License](LICENSE)

**CyNSDF** is a standalone, engine-agnostic, MIT-licensed real-time **3D Neural Signed Distance Field** library built on [**CyNNL 0.4.0**](https://github.com/MrMybal/CyNNL), written in **100% C++20 + Slang + Vulkan 1.3/1.4** (zero Python, zero PyTorch, zero CUDA), with an offline C++20 baker (**CPU & GPU**) and headless CPU-only CI support.

## Key Capabilities

1. **Massive GPU Particle Collisions** — Evaluate `100,000` to `1,000,000+` particles directly against complex 3D geometry in a single `d = sdf(p)` inference (plus 4-point tetrahedral normals only on contact), accelerated by an $O(1)$ FP16 `CoarseGrid3D` early-out structure without any triangle BVH.
2. **Cone-Traced Soft Shadows & Long-Range SDF Ambient Occlusion (Zero Hardware RT Cores)** — Compute soft penumbra shadows (`8–16` sphere/cone-tracing steps) and long-range 3D AO (`4–6` samples along the surface normal) from a standard G-Buffer (`WorldPos`, `WorldNormal`) on Raster / ARM64 / Desktop GPUs.
3. **Compact Implicit Geometry & Smooth Multi-Instance CSG** — `15×–88×` smaller than dense `256³` FP16 grids (`124×–706×` smaller than `512³` FP16 grids), with smooth CSG operators (`cynsdfSmin`, `cynsdfSmax`, `cynsdfOpSubtract`, `cynsdfOpIntersect`) and rigid per-instance `worldToLocal` transforms evaluated directly via Vulkan BDA (`CynnlInlineAddresses`).
4. **Raycasts** — First point where a ray enters the solid, with its normal (shots, picking, cameras): `CpuSdfSession::raycast` / `raycastBatch`, `VkSdfSession::recordRaycast`, and `cynsdfRaycast` in your own shaders. Solids thinner than 1/1000 of the domain can be missed.

---

## Architecture

### Hybrid Representation (Coarse Bounds + Neural SDF)
- **Isotropic Domain (`SdfDomain`)**: Maps world-space AABB coordinates into $[0, 1]^3$ using uniform isotropic scaling (`domainScale = max(extent.x, extent.y, extent.z)`), preserving the exact Eikonal identity $\|\nabla_{p_{\text{norm}}} \hat{d}\| = \|\nabla_{p_{\text{world}}} d_{\text{world}}\|$.
- **`CoarseGrid3D`**: Compact FP16 3D signed-distance grid (`16³` = 8 KiB for `Tiny`, `32³` = 64 KiB for `Balanced`/`Ultra`) with a conservative error bound (`cellHalfDiag + maxInterpError`) for $O(1)$ collision early-out and empty-space skipping during cone tracing.
- **Neural SDF (`CyNNL 0.4.0`)**: `MultiResHashGrid3D` (FP16 `half2` fused lookups) + smooth `SiLU` Tiny MLP (`Tiny 2×16`, `Balanced 2×32`, `Ultra 3×64`), evaluated inline via `cynnlEvalInline` (`FP16`, `DP4a`, and `VK_NV_cooperative_vector` `CoopVec` via `CynnlInlineBuffers` or `CynnlInlineAddresses` BDA).
- **`.cynsdf` Versioned Binary Format (v1)**: Little-endian, 64-byte aligned non-overlapping sections (`META`, `CGRD`, `CNNL`, `METR`), IEEE 802.3 CRC32 on header, payload, and every section; zero Vulkan dependency in `cynsdf::core`.

### Split Forward/Backward Eikonal Training on CyNNL 0.4.0
CyNSDF trains without modifying CyNNL by packing $B$ stratified SDF points (`60%` near-surface $|d|<0.02$, `30%` mid-band, `10%` uniform volume) plus $4E$ regular tetrahedral vertices ($q_j + h k_m$) into a single batch of $B + 4E$ inputs:

$$\mathcal{L} = \frac{1}{B}\sum_{i=0}^{B-1} w(d_i)\,\text{Huber}_\delta\!\left(\hat{d}(p_i) - d_i\right) + \frac{\lambda_{\text{eik}}}{E}\sum_{j=0}^{E-1}\left(\sqrt{\|\nabla_{\text{tetra}} \hat{d}(q_j)\|^2 + \varepsilon} - 1\right)^2$$

Analytical output gradients $\partial \mathcal{L} / \partial y_s$ are fed directly into `CpuNetwork::trainStepFromOutputGrad` (CPU) and `VkNetwork::recordTrainForward` $\to$ `sdf_eikonal_loss.slang` $\to$ `VkNetwork::recordTrainBackward` (GPU), with the same learning rates on both (constant, or a cosine decay down to `BakeOptions::minLearningRateFactor`) and full central finite-difference gradient verification.

---

## CMake Targets & Integration

```cmake
# Consume CyNSDF via add_subdirectory or find_package(CyNSDF CONFIG)
# CyNNL 0.4.0 is resolved via -DCYNNL_DIR=../CyNNL or find_package(CyNNL 0.4 CONFIG)
```

| Target | Alias | Description |
| :--- | :--- | :--- |
| `cynsdf_core` | `cynsdf::core` | Pure C++20 (zero Vulkan). `.cynsdf` + CRC32, `CoarseGrid3D`, clean-room `.obj` parser + BVH exact signed distance (angle-weighted pseudonormals & solid-angle winding number), analytic scenes, SDF+Eikonal loss & finite-diff checker, smooth CSG, `CpuSdfSession`. |
| `cynsdf_bake` | `cynsdf::bake` | Offline CPU & GPU baker (`bakeSdf`, `bakeMeshSdf`, `bakeAnalyticSdf`). |
| `cynsdf_vk` | `cynsdf::vk` | Non-owning Vulkan 1.3/1.4 + Slang runtime (`ExternalVkContext`, `StagingRange`, `SpirvLibrary`, `CYNSDF_EMBED_SPIRV=OFF` supported). `VkSdfSession`, `bakeSdfGpu`, `shaders/public/cynsdf.slang`. |
| `cynsdf-bake` | — | CLI tool for baking `.obj` meshes or built-in analytic scenes into `.cynsdf`. |
| `cynsdf-tests-cpu` | — | Headless CPU unit, `.obj` SDF, Eikonal finite-diff gradient, CSG & baking tests. |
| `cynsdf-tests-vulkan` | — | Cross-vendor GPU parity (`FP16`, `DP4a`, `CoopMat`, `CoopVec`), GPU baking, 100k collisions, soft shadows/AO & BDA CSG tests. |
| `cynsdf-bench` | — | Compression, 100k/1M collision, 1080p soft shadow/AO benchmarks & `.ppm` dumper. |

### Build Instructions

#### Headless CPU-Only Build (CI / Zero Vulkan)
```bash
cmake -S . -B build/cpu-release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCYNNL_DIR=../CyNNL \
  -DCYNSDF_ENABLE_VULKAN=OFF \
  -DCYNSDF_BUILD_TESTS=ON \
  -DCYNSDF_BUILD_TOOLS=ON \
  -DCYNSDF_WARNINGS_AS_ERRORS=ON
cmake --build build/cpu-release --parallel
ctest --test-dir build/cpu-release --output-on-failure
```

#### Full Vulkan 1.3/1.4 + Slang Build
```bash
cmake -S . -B build/vk-release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCYNNL_DIR=../CyNNL \
  -DCYNSDF_ENABLE_VULKAN=ON \
  -DCYNSDF_BUILD_TESTS=ON \
  -DCYNSDF_BUILD_BENCHMARKS=ON \
  -DCYNSDF_WARNINGS_AS_ERRORS=ON
cmake --build build/vk-release --parallel
ctest --test-dir build/vk-release --output-on-failure
```

> Set `-DCYNSDF_EMBED_SPIRV=OFF` to omit embedded SPIR-V from `cynsdf_vk` and load `<name>.spv` at runtime via `cynsdf::vk::SpirvLibrary::loadDirectory()`.

---

## CLI Usage (`cynsdf-bake`)

```bash
# Bake a Wavefront .obj mesh (auto-selects GPU if available, else CPU)
cynsdf-bake --input model.obj --preset balanced --backend auto --output model.cynsdf

# Bake the built-in multi-object CaveOverhangScene (arch + torus + overhang)
cynsdf-bake --analytic cave_scene --preset balanced --steps 2000 --output cave.cynsdf
```

---

## Inline Slang Integration (`shaders/public/cynsdf.slang`)

```slang
import cynsdf; // compile with -profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name
               // add -DCYNSDF_COOPVEC=1 -capability spvCooperativeVectorNV for CoopVec

float d = cynsdfEvalDistance(domain, nnDesc, net, coarseGrid, worldPos, true);
float3 n = cynsdfEvalNormalTetra(domain, nnDesc, net, worldPos, 0.0);
CynsdfRayHit hit = cynsdfRaycast(domain, nnDesc, net, coarseGrid, ray, raycastParams);
float shadow = cynsdfTraceSoftShadow(domain, nnDesc, net, coarseGrid, worldPos, n, shadowParams);
float ao = cynsdfEvalAo(domain, nnDesc, net, coarseGrid, worldPos, n, shadowParams);

// Multi-instance smooth CSG over BDA CynsdfAssetGpuDesc[]; instances of a missing asset are skipped
float csgD = cynsdfEvalCsgDistance(gAssets, assetCount, gInstances, instanceCount, worldPos, false);
```

---

## Benchmarks & Validation Results

Measured with `cynsdf-bench` using hardware Vulkan timestamps (`VkTimestampProfiler`) on **NVIDIA GeForce RTX 3090** (`CoopVec`, Vulkan 1.4.341) and **AMD Radeon(TM) Graphics** (2-CU integrated GPU, `FP16`, Vulkan 1.4.315).

### 1. Compression & Quality (`CaveOverhangScene`: Pierced Arch + Tilted Torus + Cave Overhang)

| Preset | MLP + HashGrid3D | `.cynsdf` Size | vs `256³` FP16 (32 MiB) | vs `512³` FP16 (256 MiB) | Surface MAE (norm) | Eikonal $\|\|\nabla\hat{d}\|-1\|$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Tiny** | `2×16` SiLU + 8L (`2¹³`) + `16³` coarse | **371.0 KiB** | **88.3×** | **706.6×** | `0.00140` | `0.0962` |
| **Balanced** | `2×32` SiLU + 10L (`2¹⁴`) + `32³` coarse | **941.4 KiB** | **34.8×** | **278.5×** | `0.00131` | `0.0910` |
| **Ultra** | `3×64` SiLU + 12L (`2¹⁵`) + `32³` coarse | **2109.8 KiB** | **15.5×** | **124.2×** | `0.00137` | `0.0867` |

### 2. Massive GPU Particle Collisions (`100k` & `1M` Particles)

| Preset | Particles | RTX 3090 NoEarlyOut (`CoopVec`) | RTX 3090 `CoarseGrid3D` (`CoopVec`) | AMD Radeon iGPU NoEarlyOut (`FP16`) | AMD Radeon iGPU `CoarseGrid3D` (`FP16`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Tiny** | `100,000` | `0.86 ms` | **`0.77 ms`** (`1.11×`) | `24.06 ms` | **`21.87 ms`** (`1.10×`) |
| **Tiny** | `1,000,000` | `1.82 ms` | **`1.44 ms`** (`1.27×`) | `231.33 ms` | **`212.59 ms`** (`1.09×`) |
| **Balanced** | `100,000` | `0.29 ms` | **`0.24 ms`** (`1.21×`) | `61.76 ms` | **`52.15 ms`** (`1.18×`) |
| **Balanced** | `1,000,000` | `2.40 ms` | **`2.17 ms`** (`1.11×`) | `607.51 ms` | **`518.25 ms`** (`1.17×`) |
| **Ultra** | `100,000` | `0.79 ms` | **`0.65 ms`** (`1.21×`) | `177.75 ms` | **`155.27 ms`** (`1.14×`) |
| **Ultra** | `1,000,000` | `9.23 ms` | **`7.28 ms`** (`1.27×`) | `1719.60 ms` | **`1499.74 ms`** (`1.15×`) |

### 3. Cone-Traced Soft Shadows (12 steps) + SDF AO (5 steps) — Raster, Zero Hardware RT

| Preset | Resolution | RTX 3090 (`CoopVec`) | RTX 3090 Throughput | AMD Radeon iGPU (`FP16`) |
| :--- | :--- | ---: | ---: | ---: |
| **Tiny** | `1080p Half (960×540)` | `4.39 ms` | `118.0 Mpx/s` | `151.25 ms` |
| **Balanced** | `1080p Half (960×540)` | **`2.74 ms`** | **`188.9 Mpx/s`** | `307.52 ms` |
| **Ultra** | `1080p Half (960×540)` | `9.29 ms` | `55.8 Mpx/s` | `888.93 ms` |
| **Tiny** | `1080p Full (1920×1080)` | **`4.53 ms`** | **`457.5 Mpx/s`** | `530.99 ms` |
| **Balanced** | `1080p Full (1920×1080)` | **`6.10 ms`** | **`339.8 Mpx/s`** | `1065.39 ms` |
| **Ultra** | `1080p Full (1920×1080)` | `19.65 ms` | `105.5 Mpx/s` | `1054.89 ms` |

### 4. Cross-Vendor Test & Parity Summary
- **`cynsdf-tests-cpu`**: **21/21 test cases (2,480/2,480 assertions)** passed — `.cynsdf` CRC32 & corruption checks, exact `.obj` BVH SDF interior/exterior sign (inward-facing, flat, unwelded, open and invalid meshes included), central finite-difference gradient check on SDF+Eikonal loss & CyNNL `MultiResHashGrid3D + SiLU MLP` parameters, CSG & session, raycasts, independence from the unit of length, CPU baking convergence.
- **`cynsdf-tests-vulkan` (NVIDIA RTX 3090)**: **11/11 test cases (3,194/3,194 assertions)** passed — CPU/GPU parity across `FP16` (`maxDiff=0.00043`), `DP4a` (`0.00313`), `CoopVec` (`0.00092`), `CoopMat` (`0.00057`), BDA CSG (`0.00097`), raycasts, `SpirvLibrary` & `StagingRange`, GPU baking (`CaveOverhangScene` MAE `0.00122`, `OrganicGyroid` MAE `0.00139`), `100,000` particles (`0` residual penetrations), Soft Shadows (`MAE=0.0336`) & AO (`MAE=0.0076`).
- **`cynsdf-tests-vulkan` (AMD Radeon)**: **11/11 test cases (3,188/3,188 assertions)** passed — `FP16` (`0.00046`), `DP4a` (`0.00270`), `CoopMat` (`0.00236`), BDA CSG (`0.00036`), GPU baking (`0.00120` / `0.00141`), `100,000` particles (`0` residual penetrations), Soft Shadows (`0.0307`) & AO (`0.0074`).

### 5. Visual Verification Dumps (`cynsdf-bench --dump-images <dir>`)
Running `cynsdf-bench --dump-images <dir>` generates:
- `sdf_normals.ppm` — World-space 4-point tetrahedral normals of the neural `CaveOverhangScene` (`640×360`)
- `sdf_soft_shadows.ppm` — Cone-traced soft shadows + direct lighting without hardware RT (`640×360`)
- `sdf_ao.ppm` — Long-range SDF ambient occlusion (`640×360`)
- `sdf_csg_demo.ppm` — Multi-instance smooth CSG demo (`Arch ∪_s Torus \ _s Torus`) via Vulkan BDA (`400×300`)
- `sdf_slice_error.ppm` — 2D cross-section isolines (left) + normalized $|\hat{d} - d_{\text{exact}}|$ error heatmap (right, `512×256`)

---

## License

MIT License — see [LICENSE](LICENSE).
