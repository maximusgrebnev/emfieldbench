# EMFieldBench CAD Surface Mesh Examples (`.stl` / `.obj`)

Ready-to-import, strictly 2-manifold, RWG-validated antenna surface meshes for testing **`File ▸ Import 3D Surface Mesh (.stl / .obj)…`**, `emfieldbench import-mesh`, or AI Copilot `em_import_cad_mesh`.

All `.obj` examples below include two named face groups (`feed_ground` / `radiating_elements` or `feed_lower` / `feed_upper`) so **Two-Group Bridge feed detection** automatically finds every single port on import — zero manual feed coordinates required.

## 1. Basic Single-Element & Linear CAD Benchmarks

| File | Format / Unit | Design Freq | Feed Method | Mesh Complexity | Verified `rwg_surface` `Zin` |
| :--- | :--- | ---: | :--- | :--- | :--- |
| `bowtie_2450mhz_mm.stl` | ASCII STL (`mm`) | `2450 MHz` | Nearest XYZ `(0, 0, 0)` | 58 tris · 71 RWG edges · 1 port | `219.1 + 153.2j Ω` |
| `strip_dipole_2450mhz_mm_binary.stl` | Binary STL (`mm`) | `2450 MHz` | Nearest XYZ `(0, 0, 0)` | 24 tris · 23 RWG edges · 1 port | `69.5 - 7.1j Ω` |
| `dipole_two_group_2450mhz_mm.obj` | Wavefront OBJ (`mm`) | `2450 MHz` | Two-Group Bridge (`arm_a`, `arm_b`) | 48 tris · 58 RWG edges · 1 port | `71.8 - 4.1j Ω` |
| `vivaldi_5800mhz_mm.stl` | ASCII STL (`mm`) | `5800 MHz` | Nearest XYZ `(0.00336, -0.03721, 0)` m | 376 tris · 489 RWG edges · 1 port | `139.4 - 72.4j Ω` |
| `biconical_3d_3000mhz_mm.obj` | Wavefront OBJ (`mm`) | `3000 MHz` | Two-Group Bridge (`lower_cone`, `upper_cone`) | 240 tris · 348 RWG edges · 12-edge ring | `100.6 - 56.9j Ω` |

## 2. Scanned CP / Dual-Pol Phased Arrays (Active SWR + `em_s_params` + AR + Scan Taper)

| File | Design Freq | Auto-Bridge Ports | Mesh Complexity | Equal-Phase Baseline | CP-Phased (`em_align`) | Worst `\|S21\|` |
| :--- | ---: | ---: | :--- | :--- | :--- | ---: |
| `sotm_phased_array_2x2_10000mhz_mm.obj` | `10.0 GHz` | `8` (4× H/V) | 1040 tris · 1428 RWG | `Z=45.8+1.8j Ω`, `SWR 1.10`, `12.23 dBi`, `F/B 14.2 dB` | `SWR 1.75`, `12.24 dBi`, `AR 6.82 dB` (Ellip R) | `-10.1 dB` |
| `hex_patch_aesa_7el_10000mhz_mm.obj` | `10.0 GHz` | `14` (7× H/V) | 1680 tris · 2330 RWG | `Z=61.9+23.9j Ω`, `SWR 1.61`, `15.28 dBi`, `F/B 16.7 dB` | `SWR 2.32`, `15.25 dBi`, `AR 4.04 dB` (Ellip R) | `-17.8 dB` |
| `vivaldi_eggcrate_2x2_5800mhz_mm.obj` | `5.8 GHz` | `12` (6X + 6Y) | 2120 tris · 2764 RWG | `Z=162.0-11.1j Ω`, `SWR 3.26`, `11.37 dBi`, `F/B 16.1 dB` | `SWR 3.03`, `11.37 dBi`, `F/B 16.6 dB`, **`RHCP AR 0.03 dB`** | `-18.6 dB` |

## 3. Wideband CP Subarrays & Corrugated GNSS Cavity (Impedance BW + AR / XPD + F/B)

| File | Design Freq | Auto-Bridge Ports | Mesh Complexity | Verified Performance (`rwg_surface`) | Worst `\|S21\|` |
| :--- | ---: | ---: | :--- | :--- | ---: |
| `patch_seq_rot_array_2x2_5800mhz_mm.obj` | `5.8 GHz` | `4` (0°/90°/180°/270°) | 1608 tris · 2280 RWG | Seq-rot `em_align`: `SWR 2.06`, `11.28 dBi`, `F/B 17.6 dB`, **`LHCP AR 0.00 dB`** | `-26.1 dB` |
| `stacked_patch_array_2x2_5800mhz_mm.obj` | `5.8 GHz` | `4` (dual-layer seq-rot) | 2272 tris · 3224 RWG | Seq-rot `em_align`: `SWR 4.56`, `10.69 dBi`, `F/B 11.5 dB`, **`RHCP AR 0.00 dB`** | `-31.2 dB` |
| `gnss_choke_patch_1575mhz_mm.obj` | `1575.42 MHz` | `1` (corrugated 2-ring) | 1762 tris · 2603 RWG | `Z=82.1+48.5j Ω`, `SWR 2.41`, `10.50 dBi`, **`F/B 28.5 dB`**, **`RHCP AR 1.79 dB`** (`XPD 19.8 dB`) | — |
| `patch_truncated_cp_2450mhz_mm.obj` | `2.45 GHz` | `1` (real-ground ready) | 498 tris · 699 RWG | `Z=85.6+49.1j Ω`, `SWR 2.45`, `9.25 dBi`, `F/B 17.9 dB`, **`RHCP AR 0.18 dB`** (`XPD 39.5 dB`) | — |

## 4. Design-for-Yield Over Real Ground (`em_optimize` + `em_tolerance`)

Because Monte Carlo wire tolerance (`em_tolerance`) operates on thin-wire models over lossy real ground, a dedicated ready-to-open project lives alongside these CAD meshes:

- **[`examples/design_for_yield/yagi_3el_435mhz_realgnd_yield.emfb.json`](../design_for_yield/yagi_3el_435mhz_realgnd_yield.emfb.json)**
  - **Setup:** 3-element 435 MHz Yagi (`radius = 1.8 mm`, `15 seg/wire`) mounted `1.2 m` above lossy real ground (`εr = 13`, `σ = 5 mS/m`) with encoded limits (`SWR ≤ 1.5`, `Gain ≥ 9.0 dBi`, `F/B ≥ 10.0 dB`).
  - **Nominal baseline:** `Z = 38.8 + 39.5j Ω`, `SWR = 2.46`, `Gain = 13.21 dBi`, `F/B = 22.0 dB` → **`0.0%` Monte Carlo yield** (`0/40`) under `±4 mm` normal wire-length manufacturing tolerance (`wire_length:1..3:0.004:normal`).
  - **Why it is hard:** Optimizing only the driven dipole length reaches `SWR = 1.51` (`Z = 33.3 + 2.9j Ω`) and only **`52.5%` yield** (`21/40`); achieving **`≥ 95%` yield** requires co-optimizing reflector/director spacing and lengths to raise `R_in` near `50 Ω` with margin against real-ground coupling.

## Quick CLI Examples

```bash
# 1. Import 2.45 GHz ASCII STL bowtie (nearest center feed)
emfieldbench import-mesh examples/cad_meshes/bowtie_2450mhz_mm.stl bowtie.emfb.json \
  --unit mm --freq 2.45e9 --feed-xyz 0 0 0

# 2. Import 10 GHz 2x2 SOTM dual-pol phased array (auto-detects all 8 ports)
emfieldbench import-mesh examples/cad_meshes/sotm_phased_array_2x2_10000mhz_mm.obj sotm.emfb.json \
  --unit mm --freq 10.0e9 --bridge-groups feed_ground radiating_elements

# 3. Import 1575.42 MHz L1 GNSS 2-ring choke-ring RHCP patch (auto-detects 1 port)
emfieldbench import-mesh examples/cad_meshes/gnss_choke_patch_1575mhz_mm.obj gnss.emfb.json \
  --unit mm --freq 1575.42e6 --bridge-groups feed_ground radiating_elements

# 4. Solve any imported CAD project with RWG surface MoM
emfieldbench solve sotm.emfb.json --backend rwg_surface
```

## AI Copilot Benchmark Prompts

1. **Scanned CP / Dual-Pol Phased Array (`sotm_phased_array_2x2_10000mhz_mm.obj`, `hex_patch_aesa_7el_10000mhz_mm.obj`, `vivaldi_eggcrate_2x2_5800mhz_mm.obj`):**
   > Import this CAD phased array (`unit=mm`, design frequency from filename), compute full multi-port S-parameters (`em_s_params`), then use `em_align` and `em_optimize` to achieve RHCP (`AR < 3 dB`), active `SWR ≤ 2.0`, and low sidelobes while steering the main beam from `0°` out to `45°` scan angle. Report active SWR, worst `|S21|`, gain, and AR at `0°`, `30°`, and `45°`.
2. **Wideband CP Subarray (`patch_seq_rot_array_2x2_5800mhz_mm.obj`, `stacked_patch_array_2x2_5800mhz_mm.obj`, `gnss_choke_patch_1575mhz_mm.obj`):**
   > Import this CP CAD antenna, apply sequential RHCP/LHCP phasing (`em_align`) if multi-port, and co-optimize impedance bandwidth (`SWR ≤ 2.0`), circular-polarization purity (`AR < 3 dB` / `XPD > 15 dB`), and `F/B` simultaneously across the band (`±5%` around design frequency).
3. **Design-for-Yield (`examples/design_for_yield/yagi_3el_435mhz_realgnd_yield.emfb.json`):**
   > Run `em_check_limits` and `em_tolerance` (`±4 mm` normal tolerance on all 3 wire lengths, 40 trials) over the configured real ground, then use `em_optimize` + `em_tolerance` iteratively until Monte Carlo manufacturing yield reaches `≥ 95%` against all encoded limits (`SWR ≤ 1.5`, `Gain ≥ 9 dBi`, `F/B ≥ 10 dB`).
