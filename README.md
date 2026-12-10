# Lunar Rover Path Planning with a Genetic Algorithm

CS3501 Introduction to Artificial Intelligence, Track A (Genetic Algorithms).

A genetic algorithm plans a rover path between two lunar south pole sites on
real NASA terrain. It minimises a cost made of path length, driving energy,
slope risk, distance in permanent shadow, and a penalty for every cell steeper
than 20°. The GA is compared with the straight line and with A* on the same
cost map.

## Files

| File | What it is |
|---|---|
| `lunar_rover_ga.py` | The whole program (one file) |
| `terrain_data.npz` | Terrain windows cut from the NASA LOLA GeoTIFFs (1.8 MB) |
| `requirements.txt` | Python packages (numpy, matplotlib) |
| `results/` | Figures, tables and logs produced by the program |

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
