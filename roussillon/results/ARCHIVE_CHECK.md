# Article vs. released archive

Article: Dall'Alba et al. (2020), HESS 24, 4997–5013, doi:10.5194/hess-24-4997-2020.
Archive: Zenodo doi:10.5281/zenodo.4110278 (one file, `roussillon_mps_2020_dallalba.zip`, MD5
`4d598a59c64bf5eb28362987dceba432`, CC BY 4.0), used unmodified.

All archive values come from `scripts/inspect_archive.py`, which writes `archive_measurements.json`.
Article values are quoted from the sections given in the table.

| Item | Article | Released archive | Verdict |
|---|---|---|---|
| Grid size (Sec. 3.4) | 407 × 504 × 125 cells, 100 × 100 × 2 m | Both grids (`simulation_grid`, `simulation_grid_transfo`) are 407 × 504 × **110** (x, y, z). The cell size is not stored in the files. | Differs |
| Active cells (Sec. 3.4, 4.1) | 3,753,230 in the Pliocene grid | Original grid **2,725,208**. Flattened grid, used for simulation: **3,824,771**. | Differs for both grids |
| Training image (Sec. 3.3) | 100 × 125 cells | `ti_roussillon.gslib`: **100 × 150** cells, two variables (facies 0–5, trend 0–1) | Differs |
| Trend construction (Sec. 3.5) | 12 representative 2-D maps; the first is assigned to layers 0–9, the second to 10–19, and so on | **11** maps, each repeated over exactly 10 layers. Layers within a group are identical; adjacent groups differ by at least 0.12. | Consistent with the method (11 groups for 110 layers) |
| Trend range (Sec. 3.5) | The training-image trend is rescaled to 0–1; the simulation-grid trend has "a similar range" | Active cells: **−0.25 to 1.34**; 1.3 % of active cells lie outside 0–1 | Differs slightly |
| Trend direction (Sec. 3) | The trend mimics "sediment transport from the sediment sources, in the west of the basin, to the coast". The training-image trend goes from the sources (0, left) to the seashore (1). | The simulation-grid trend **decreases from west to east**: mean 0.77 in the western third, 0.22 in the eastern third. Fans in the training image sit at low trend values (mean 0.11). | **Reversed** |
| Fan location, released realizations | Fans near the sediment sources, in the west of the basin (Sec. 2.1, 3) | Both released realizations have their fans in the west: 23–29 % of the western third, 1–3 % of the eastern third | Consistent with the article |
| Hard data (Sec. 3.2) | 52 well logs plus mapped fan outcrops; 3,500 interpreted points | 52 boreholes. `hd_merge.csv`: **4,935** unique points: 4,068 from boreholes and 867 from the geological map (all 867 are alluvial fan, facies 4). | Differs |
| Rotation (Sec. 3.6) | ±10° tolerance | Two maps exactly 20° apart (`rotation`) | Consistent |
| Realizations (Sec. 4.4) | Two sets of 50 simulations | One realization per strategy, plus probability and entropy volumes | Partial release; not a contradiction |
| Archive README | Cites `hd_merge_transfo.csv`, `rotation_maps.gslib`, `jupyter/01_ti.ipynb` | Not present (the files are `hd_merge.csv` and `rotation_map.pickle`; there is no `jupyter/` folder) | Documentation gap |

## Orientation and the INV1 trend

West and east follow from the grid geometry in `vendor/` (origin E 664,328 m / N 6,153,000 m,
Lambert-93, 100 m cells).

* With columns ordered west to east, 4,404 of the 4,935 conditioning points fall into active cells.
  With the x axis reversed, only 1,054 do. The orientation is therefore not in doubt.
* The exact cell-by-cell alignment of the conditioning data is less certain. At the mapped cells,
  55 % of the points agree with the released realization.

With the released simulation-grid trend, our pilot runs place the alluvial fans in the east. The
mean left-minus-right fan fraction is −0.70 (`summary.json`). This is opposite to the article and to
both released realizations. Replacing the trend by `1 − trend` on active cells (INV1) gives +0.76.

INV1 matches the direction in which the article defines the trend, but it is not confirmed as the
original preprocessing.
