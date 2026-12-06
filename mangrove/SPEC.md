# Mangrove Hex Tile Set Specification

Modular 3D hexagonal terrain tiles generated with `ulam` from `common.ulam`.

## 1. Geometry & Seam Invariants

- **Orientation & Scale**: Regular hexagon centered at `(0, 0, 0)` in Y-up coordinates:
  - Vertices along `±Z` (`z = ±2 * APOTHEM / sqrt(3)`).
  - Flat edges along `±X` (`x = ±APOTHEM`), with `APOTHEM = 6.0` (6m center-to-side).
- **Edge Indices (6-bit mask, clockwise in screen-space yaw)**:
  - `0`: `+X` (E, `0°`), `1`: SE (`60°`), `2`: SW (`120°`), `3`: `-X` (W, `180°`), `4`: NW (`240°`), `5`: NE (`300°`).
- **Canonical Heights (before `align_glb_y.py` `+0.52` shift)**:
  - `GROUND_Y = 0.28`: Dry mudbank height along all inactive (land) edges and land-adjacent corners.
  - `WATER_Y = -0.03`: Flat/tidal water surface height across all river mouths, coast water edges, and open water.
  - `BED_Y = -0.34`: Submerged channel/shoreline mudbed height.
  - `BOT_Y = -0.52`: Solid hex base skirt floor (for land/river/coast tiles).
- **Receiver-Only Materials**:
  - Ground (`receiver_ground`), skirt (`receiver_skirt`), and water (`receiver_water`) are prefixed `receiver_` so `baker` excludes them from sun-caster shadows and dilates their edges during sprite baking.

## 2. Tile Families

1. **Sparse Mangrove & River Network (`tile_00_none`, `tile_01_single` .. `tile_13_six`)**:
   - 14 rotational equivalence classes of 6-bit river neighbor masks.
   - Identical river cross-section at every active edge; organic curved channels, sloped mudbanks, tidal water, mangrove trees, pneumatophores, and propagules.
2. **Dense Mangrove & Transitions (`dense_00_none`, `dense_trans_01_single` .. `dense_trans_13_six`)**:
   - 14 variants: dense interior grove (`dense_00_none`) plus 13 sparse-to-dense edge transition tiles matching the 13 non-zero canonical neighbor masks.
3. **Open Water (`water_00_open`)**:
   - Flat hexagonal water receiver surface at `WATER_Y = -0.03` (no skirt, no trees).
4. **Coast Shoreline (`coast_01_single` .. `coast_13_six`)**:
   - 13 rotational equivalence classes where active bits in the 6-bit mask indicate open-water neighbors.
   - Active (water) edges drop smoothly from `GROUND_Y` to `BED_Y` with flat water at `WATER_Y` extending to the edge; corners shared with inactive (land) edges stay at `GROUND_Y` for seamless land stitching, while corners between two adjacent water edges submerge to `BED_Y`.
5. **River Mouth (`mouth_01_straight`, `mouth_02_bay`, `mouth_03_corner_cw`, `mouth_04_corner_ccw`)**:
   - 4 canonical estuary variants where a river enters at edge `3` (`W`) and flares into open-water coast edge(s) (`{E}`, `{E, SE, NE}`, `{E, SE}`, `{E, NE}`).

## 3. Generating & Baking

```fish
# Compile all .ulam entrypoints to assets/source/*.glb
for f in ulam/mangrove/tile_*.ulam ulam/mangrove/dense_*.ulam ulam/mangrove/water_*.ulam ulam/mangrove/coast_*.ulam ulam/mangrove/mouth_*.ulam
    set name (basename $f .ulam)
    ulam ulam/mangrove/common.ulam $f -o assets/source/$name.glb --seed=1
end

# Run the asset & baking pipeline (see specs/baking.md)
./scripts/align_glb_y.py assets/source
./scripts/optimize_3d.py
./scripts/optimize_impostors.py
cargo build --release --bin baker
for f in assets/3d/*.glb
    ./scripts/bake.fish $f
end
```
