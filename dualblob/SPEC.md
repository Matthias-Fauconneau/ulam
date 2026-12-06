# Essential Hexagonal Dual-Blob Tile Set Specification

Modular 3D hexagonal estuary/saltmarsh tiles generated with `ulam` from `ulam/dualblob/common.ulam`.

## 1. Geometry & Seam Invariants

- **Orientation & Scale**: Regular hexagon centered at `(0, 0, 0)` in Y-up coordinates (`APOTHEM = 6.0`, flat edges along `±X`, vertices at `R = 2 * APOTHEM / sqrt(3)`).
- **6-Bit Edge Mask (`edge_mask`, clockwise in screen-space yaw)**:
  - `0`: `+X` (E, `0°`), `1`: SE (`60°`), `2`: SW (`120°`), `3`: `-X` (W, `180°`), `4`: NW (`240°`), `5`: NE (`300°`).
- **6-Bit Vertex Mask (`vert_mask`)**:
  - Vertex `v` sits at `(v + 0.5) * 60°` between edge `v` and `(v + 1) % 6`.
  - `W-W` corners between adjacent water edges are `W` (`BED_Y`); `L-W` corners are flush `L` (`GROUND_Y`); `L-L` corners are `L` unless marked `W` as a corner nick.
- **Canonical Heights (before `asset-tools align` Y-shift to `min_y = 0`)**:
  - `GROUND_Y = 0.28`, `WATER_Y = -0.03`, `BED_Y = -0.36` (paper-thin tiles with no `dual_skirt`, so subpixel seam gaps are exposed to the hole detector rather than hidden).
- **Ecological Zonation**:
  - Deep indigo water (`rgb(0.014, 0.022, 0.085)` to `rgb(0.028, 0.052, 0.135)` in shallows).
  - Pneumatophore carpets on water-bearing tiles (spanning submerged high-tide zones up onto the shore); irregular, gnarled grey mangroves (*Avicennia marina*, `features/mangrove_01..06`) placed procedurally as feature overlays along tidal shorelines.
  - `Arthrocnemum`, `Suaeda`, `Salicornia`, and golden savanna grass drifts inland; *Vachellia tortilis* (`features/vachellia_tortilis_01..06`) placed procedurally as feature overlays on full-land variants (`db_02_full_land`, `db_02b_full_land_grove`, `db_02d_full_land_meadow`).

## 2. Tile Variants (24 Dual-Blob Tiles)

- `db_01_full_water` (`63, 63`): `WWWWWW`
- `db_02_full_land`, `db_02b_full_land_grove`, `db_02d_full_land_meadow` (`0, 0`): `LLLLLL`
- `db_03_half_plane` (`7, 3`), `db_04_convex_coast` (`15, 7`), `db_05_concave_bay` (`3, 1`), `db_06_straight_channel` (`54, 18`), `db_07_land_tongue` (`55, 51`), `db_08_water_pocket` (`1, 0`)
- Corner-nick variants: `db_09_land_corner_nick` (`0, 1`), `db_10_convex_bevel` (`15, 23`), `db_11_half_plane_nick_left` (`7, 11`), `db_12_half_plane_nick_right` (`7, 19`), `db_13_concave_bay_nick` (`3, 9`), `db_23_half_plane_nick_both` (`7, 27`)
- `L-W` bevel variants: `db_24..26` (`7, 7/35/39`), `db_27..29` (`3, 3/33/35`), `db_30..32` (`15, 15/39/47`), `db_33..35` (`1, 1/32/33`)
- Doglegs, coves, bifurcations, bends, delta: `db_14_dogleg_left` (`58, 24`), `db_15_dogleg_right` (`44, 4`), `db_16_angled_cove_left` (`8, 0`), `db_17_angled_cove_right` (`4, 0`), `db_18_bifurcation_left` (`52, 16`), `db_19_bifurcation_right` (`24, 8`), `db_20_double_bends` (`36, 0`), `db_21_birdsfoot_delta` (`42, 0`), `db_22_bend120` (`5, 0`)

## 3. Compiling, Gallery & Baking

```bash
# Watch gallery incrementally while compiling
./scripts/gallery.py -i assets/source -o gallery.png -c 8 --watch &

for f in ulam/dualblob/db_*.ulam; do
  name=$(basename "$f" .ulam)
  ulam ulam/dualblob/common.ulam "$f" -o "assets/source/$name.glb" --seed=1
done

cargo run --release -p asset-tools -- align assets/source
cargo run --release -p asset-tools -- optimize-3d
cargo run --release -p asset-tools -- optimize-impostors
cargo build --release --bin baker
for f in assets/3d/*.glb; do ./scripts/bake.fish "$f"; done
```
