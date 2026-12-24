# CyNSDF 0.1.0

[English](VERSION.md) · [Français](VERSION.fr.md) · [README](README.fr.md) · [MIT](LICENSE)

Le [projet CMake](CMakeLists.txt) déclare la version **0.1.0**. Ces notes décrivent les sources actuelles.

## Évolutions depuis la première implémentation

- Les rayons renvoient le premier point d’entrée dans un solide et sa normale. Les sessions CPU et Vulkan traitent les requêtes par lots.
- La préparation rejette les indices invalides et les sommets non finis. Elle corrige les parties retournées et tient compte des triangles dégénérés lors du calcul du signe.
- Les collisions, les ombres et l’occlusion tiennent compte de l’échelle de la scène. La grille grossière ne fonce plus les ombres douces.
- Une particule dont le centre est au fond d’un solide en sort en un passage de collision, sur CPU et sur GPU. Elle allait d’une face à l’autre et pouvait rester dedans. Les contacts ordinaires sont résolus comme avant.
- Les opérations entre solides peuvent ignorer les instances éloignées. Le GPU ignore les instances dont la ressource manque.

## Limites d’intégration

Un rayon peut manquer un solide dont l’épaisseur est inférieure à un millième de la taille du domaine. Comparez au domaine choisi la plus petite forme à détecter pour les sélections ou les collisions. L’exemple court du README vérifie uniquement la création du fichier.

Consultez les exemples de la [référence technique en anglais](docs/TechnicalReference.md) et le [suivi des problèmes](https://github.com/MrMybal/CyNSDF/issues) pour les signalements en cours.
