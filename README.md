# Lunar Rover Path Planning with a Genetic Algorithm

CS3501 Introduction to Artificial Intelligence, Track A (Genetic Algorithms).

A genetic algorithm plans a rover path between two lunar south pole sites on
real NASA terrain. It minimises a cost made of path length, driving energy,
slope risk, distance in permanent shadow, and a penalty for every cell steeper
than 20°. The GA is compared with the straight line and with A* on the same
cost map.

**Live replay:** https://enghlaa46.github.io/lunar-rover-ga-path-planner/
shows the GA evolving generation by generation on the real terrain for the three
test cases, recorded from the runs below.

## Files

| File | What it is |
|---|---|
| `lunar_rover_ga.py` | The whole program (one file) |
| `terrain_data.npz` | Terrain windows cut from the NASA LOLA GeoTIFFs (1.8 MB) |
| `requirements.txt` | Python packages (numpy, matplotlib) |
| `results/` | Figures, tables and logs produced by the program |
| `docs/` | The replay web page (GitHub Pages) and its data |
| `web/export_replay.py` | Re-runs the same GA runs and exports the replay data for `docs/` |

## How to run

Python 3.9 or newer.

```bash
pip install -r requirements.txt
```

```bash
python lunar_rover_ga.py
```

This runs the 3 test cases (3 GA runs per method and case, about 75 s in
total) and writes everything to `results/`. Other options:

```bash
python lunar_rover_ga.py --case TC2 --seeds 1
```

```bash
python lunar_rover_ga.py --rebuild-data --dem LDEM_80S_80MPP_ADJ.tif --psr LPSR_80S_20MPP_ADJ.tif
```

`--rebuild-data` cuts `terrain_data.npz` again from the original GeoTIFFs
(181 MB and 154 MB, not included). The program reads them with its own
small TIFF reader, so no GIS library is needed.

## Test cases

The start and goal coordinates are the final site coordinates of the Lunar
Landing Site Navigator (`docs/data/sites.json`).

| Case | Start | Goal | Straight distance |
|---|---|---|---|
| TC1 | de Gerlache rim (88.66481° S, 68.37728° W) | Shackleton rim (89.77967° S, 156.35098° W) | 40.9 km |
| TC2 | Haworth rim (86.54001° S, 1.37588° W) | Malapert massif (85.98451° S, 2.23948° E) | 18.3 km |
| TC3 | Shackleton rim | Haworth rim | 111.0 km |

## Results

Every case was run 3 times per GA version (population 150, 150 generations).
"Best cost" is the best of the 3 runs; lower is better.

| Case | Route | Method | Best cost | Mean cost ± std | Length (km) | Energy (kJ) | PSR (km) | Obstacle cells | Max slope (deg) | Runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| TC1 | de Gerlache rim → Shackleton rim | Straight line | 147570 |  | 41.85 | 4686 | 5.35 | 18 | 23.9 |  |
| TC1 | de Gerlache rim → Shackleton rim | A* | 55210 |  | 46.38 | 4557 | 0.0 | 0 | 18.6 | 0.1 |
| TC1 | de Gerlache rim → Shackleton rim | GA (A*-seeded) | 52818 | 52878 ± 45 | 43.45 | 4378 | 0.0 | 0 | 18.3 | 3.5 |
| TC1 | de Gerlache rim → Shackleton rim | GA (random init) | 52802 | 52824 ± 29 | 43.39 | 4396 | 0.0 | 0 | 18.3 | 3.5 |
| TC2 | Haworth rim → Malapert massif | Straight line | 80830 |  | 18.75 | 2977 | 0.18 | 11 | 22.9 |  |
| TC2 | Haworth rim → Malapert massif | A* | 26923 |  | 20.8 | 3082 | 0.0 | 0 | 19.9 | 0.0 |
| TC2 | Haworth rim → Malapert massif | GA (A*-seeded) | 26061 | 26064 ± 2 | 19.96 | 3018 | 0.0 | 0 | 19.9 | 3.0 |
| TC2 | Haworth rim → Malapert massif | GA (random init) | 26057 | 26058 ± 1 | 19.96 | 3018 | 0.0 | 0 | 19.9 | 3.0 |
| TC3 | Shackleton rim → Haworth rim | Straight line | 488700 |  | 112.52 | 11627 | 18.71 | 67 | 25.6 |  |
| TC3 | Shackleton rim → Haworth rim | A* | 150563 |  | 116.71 | 11865 | 17.06 | 0 | 20.0 | 1.3 |
| TC3 | Shackleton rim → Haworth rim | GA (A*-seeded) | 147256 | 147306 ± 49 | 114.33 | 11575 | 17.36 | 0 | 20.0 | 4.3 |
| TC3 | Shackleton rim → Haworth rim | GA (random init) | 147259 | 152761 ± 3900 | 114.58 | 11601 | 17.43 | 0 | 20.0 | 4.0 |

- The straight line crosses 11–67 cells steeper than 20° in every case; A* and
  the GA cross none.
- The GA reaches 2.2–4.3 % lower cost than A*, with paths 2.0–6.3 % shorter,
  because its waypoint segments are not limited to 8 grid directions.

![Convergence of all three cases](results/summary_convergence.png)

| TC1 | TC2 | TC3 |
|---|---|---|
| ![TC1 path map](results/TC1/path_map_TC1.png) | ![TC2 path map](results/TC2/path_map_TC2.png) | ![TC3 path map](results/TC3/path_map_TC3.png) |

Yellow: GA, magenta: A*, dashed cyan: straight line, red: slope > 20°,
blue: permanently shadowed regions, green triangle: start, red star: goal.

## Output (`results/`)

| File | Content |
|---|---|
| `TCx/convergence_TCx.png` | Best cost per generation (3 seeds, A*-seeded and random-init GA, A* line) |
| `TCx/path_map_TCx.png` | Straight line, A* and best GA path on the terrain, with obstacles and shadow |
| `TCx/results_TCx.json` | All numbers of the case (metrics, parameters, waypoints) |
| `TCx/convergence_TCx.csv` | Best cost per generation for every run |
| `summary_table.csv` / `.md` | One table for all cases and methods |
| `summary_convergence.png` | Convergence of all cases, cost divided by the A* cost |
| `run_log.txt` | Console output of the run |

## Data

* LRO LOLA `LDEM_80S_80MPP_ADJ` (elevation, 80 m/pixel) and
  `LPSR_80S_20MPP_ADJ` (permanently shadowed regions, 20 m/pixel),
  NASA PGDA product 90: https://pgda.gsfc.nasa.gov/products/90
  (Barker, M. K., et al. 2023, Planetary Science Journal 4, 183,
  doi:10.3847/PSJ/acf3e1).
* Site coordinates: Lunar Landing Site Navigator, NASA Space Apps Challenge
  2026, https://enghlaa46.github.io/lunar-landing-site-navigator/
