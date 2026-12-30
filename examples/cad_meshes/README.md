# EMFieldBench CAD Surface Mesh Examples (`.stl` / `.obj`)

Ready-to-import, RWG-validated antenna surface meshes for testing **`File ▸ Import 3D Surface Mesh (.stl / .obj)…`** or `emfieldbench import-mesh`.

| File | Format / Unit | Design Freq | Feed Method | Mesh Complexity | Verified `rwg_surface` `Zin` |
| :--- | :--- | ---: | :--- | :--- | :--- |
| `bowtie_2450mhz_mm.stl` | ASCII STL (`mm`) | `2450 MHz` | Nearest XYZ `(0, 0, 0)` | 58 tris · 71 RWG edges | `219.1 + 153.2j Ω` |
| `strip_dipole_2450mhz_mm_binary.stl` | Binary STL (`mm`) | `2450 MHz` | Nearest XYZ `(0, 0, 0)` | 24 tris · 23 RWG edges | `69.5 - 7.1j Ω` |
| `dipole_two_group_2450mhz_mm.obj` | Wavefront OBJ (`mm`) | `2450 MHz` | Two-Group Bridge (`arm_a`, `arm_b`) | 48 tris · 58 RWG edges | `71.8 - 4.1j Ω` |
| `vivaldi_5800mhz_mm.stl` | ASCII STL (`mm`) | `5800 MHz` | Nearest XYZ `(0.00336, -0.03721, 0)` m | 376 tris · 489 RWG edges | `139.4 - 72.4j Ω` |
| `biconical_3d_3000mhz_mm.obj` | Wavefront OBJ (`mm`) | `3000 MHz` | Two-Group Bridge (`lower_cone`, `upper_cone`) | 240 tris · 348 RWG edges | `100.6 - 56.9j Ω` |

## Quick CLI Examples

```bash
# 1. Import 2.45 GHz ASCII STL bowtie (nearest center feed)
emfieldbench import-mesh examples/cad_meshes/bowtie_2450mhz_mm.stl bowtie.emfb.json \
  --unit mm --freq 2.45e9 --feed-xyz 0 0 0

# 2. Import 3D axisymmetric biconical OBJ with automatic 12-edge ring bridge feed
emfieldbench import-mesh examples/cad_meshes/biconical_3d_3000mhz_mm.obj biconical.emfb.json \
  --unit mm --freq 3.0e9 --bridge-groups lower_cone upper_cone

# 3. Solve any imported CAD project with RWG surface MoM
emfieldbench solve biconical.emfb.json --backend rwg_surface
```
