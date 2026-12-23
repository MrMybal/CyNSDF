<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="docs/TechnicalReference.md">Référence technique (EN)</a><br>
      <a href="https://github.com/MrMybal/CyNSDF">Dépôt GitHub</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>Cy Neural Signed Distance Field</strong><br>
      <sub>C++20 · CPU · Vulkan 1.3 · Slang</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.1.0</strong></a><br><strong>À compiler</strong></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNSDF</h1>

**CyNSDF** convertit un maillage triangulé ou une forme analytique en champ de distance signée. Une simulation peut mesurer la distance entre une particule et une surface. Le moteur de rendu peut réutiliser le même fichier pour les ombres et l’occlusion ambiante.

> **0.1.0** · Les rayons peuvent manquer les surfaces très fines. Consultez les [notes de version et limites](VERSION.fr.md) et le [suivi des problèmes](https://github.com/MrMybal/CyNSDF/issues).

| Normales de l’arche, du tore et du surplomb | Ombres douces issues du même champ |
|:---:|:---:|
| [![Normales de l’arche, du tore et du surplomb](assets/screenshots/sdf_normals.png)](assets/screenshots/sdf_normals.png) | [![Ombres douces issues du même champ](assets/screenshots/sdf_soft_shadows.png)](assets/screenshots/sdf_soft_shadows.png) |

## De la géométrie aux requêtes de distance

`cynsdf-bake` lit un fichier Wavefront OBJ ou une forme intégrée et produit un fichier `.cynsdf`. Une grille grossière écarte rapidement les régions éloignées. Un champ neuronal estime les distances près de la surface.

- **Collision.** Interrogez les distances d’un lot de particules et calculez les normales aux points de contact.
- **Sélection.** Utilisez `CpuSdfSession::raycast` ou `raycastBatch` pour trouver le premier point d’entrée dans un solide. Sur GPU, utilisez `recordRaycast` ou `cynsdfRaycast`.
- **Rendu.** Combinez des instances transformées par union, intersection ou soustraction. Exploitez le champ obtenu pour les ombres douces et l’occlusion ambiante dans un moteur de rastérisation.

---

## Installation

Compilez les sources avec un compilateur C++20, CMake 3.23 ou plus récent et Ninja. Sous Windows, utilisez un terminal développeur Visual Studio x64. La version CPU fonctionne sans GPU, Vulkan ni Slang.

Placez [CyNNL 0.4.2](https://github.com/MrMybal/CyNNL) dans un dossier voisin. La version minimale acceptée est CyNNL 0.4.0.

## Sources, compilation et bibliothèques nécessaires

### Compiler et tester sur CPU

Partez d’un dossier vide. Si vous avez déjà CyNNL, ignorez la première commande et indiquez son dossier dans `CYNNL_DIR`.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNSDF.git
cd CyNSDF
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNNL_DIR=../CyNNL -DCYNSDF_ENABLE_VULKAN=OFF -DCYNSDF_INSTALL=OFF
cmake --build build/cpu
ctest --test-dir build/cpu --output-on-failure
```

### Préparer une sphère

```sh
./build/cpu/cynsdf-bake --analytic sphere --backend cpu --preset tiny --steps 4 --batch 256 --output build/cpu/sphere.cynsdf
```

Cet essai court produit `build/cpu/sphere.cynsdf`. Utilisez `--analytic cave_scene` pour la géométrie illustrée ou remplacez `--analytic sphere` par `--input model.obj`. Retirez la limite de quatre étapes pour un entraînement normal.

### Intégrer la bibliothèque au moteur

Liez `cynsdf::core` pour les requêtes, `cynsdf::bake` pour la création de fichiers et `cynsdf::vk` pour les calculs GPU. Importez `cynsdf` dans Slang pour interroger directement les distances et les normales dans un shader.

<details>
<summary><strong>Compiler la version Vulkan facultative</strong></summary>

Utilisez un périphérique et un pilote Vulkan 1.3 ou ultérieur offrant les fonctions nécessaires au mode choisi. Ajoutez `slangc` au `PATH` ou indiquez son exécutable dans `CYNNL_SLANGC_PATH`. Les commandes ci-dessous désactivent le téléchargement automatique du compilateur.

```sh
cmake -S . -B build/vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNNL_DIR=../CyNNL -DCYNSDF_ENABLE_VULKAN=ON -DCYNNL_FETCH_SLANG=OFF -DCYNSDF_INSTALL=OFF
cmake --build build/vk
ctest --test-dir build/vk --output-on-failure
```

La bibliothèque intègre le SPIR-V par défaut. Utilisez `-DCYNSDF_EMBED_SPIRV=OFF` pour charger les fichiers de shaders à l’exécution.

</details>

---

## Licence

CyNSDF est distribué sous [licence MIT](LICENSE). Conservez les mentions de copyright et d’autorisation lors de la redistribution du code.

### Bibliothèques et outils

| Composant · source | Licence · texte | Rôle et périmètre |
|---|---|---|
| [CyNNL 0.4.2](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | Exécution des réseaux sur CPU et, en option, sur Vulkan. |
| [Vulkan-Headers 1.4.350](https://github.com/MrMybal/CyNNL/tree/main/third_party/vulkan-headers) | [Apache-2.0 OU MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/vulkan-headers/LICENSE.md) | Déclarations Vulkan pour la compilation GPU. |
| [volk 1.4.350](https://github.com/MrMybal/CyNNL/tree/main/third_party/volk) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/volk/LICENSE.md) | Chargement des fonctions Vulkan pour le GPU. |
| [doctest 2.4.11](https://github.com/MrMybal/CyNNL/tree/main/third_party/doctest) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/doctest/LICENSE.txt) | Suites de tests uniquement. |
| [Slang 2026.23.1](https://github.com/shader-slang/slang/tree/v2026.23.1) | [Apache-2.0 WITH LLVM-exception](https://github.com/shader-slang/slang/blob/v2026.23.1/LICENSE) | Compile les shaders GPU en SPIR-V pendant la construction. |

## Références et liens

- [Référence technique, exemples et mesures (EN)](docs/TechnicalReference.md)
- [Requêtes CPU et intersections](include/cynsdf/core/cpu_session.hpp)
- [Préparation des maillages et des formes analytiques](include/cynsdf/bake/baker.hpp)
- [Session Vulkan](include/cynsdf/vk/vk_session.hpp)
- [Module Slang public](shaders/public/cynsdf.slang)
- [Notices des dépendances de CyNNL](https://github.com/MrMybal/CyNNL/blob/main/third_party/README.md)
- [Notes de version](VERSION.fr.md)
- [Dépôt GitHub](https://github.com/MrMybal/CyNSDF)
- [Issues](https://github.com/MrMybal/CyNSDF/issues)
