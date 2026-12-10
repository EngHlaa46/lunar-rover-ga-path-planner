#!/usr/bin/env python3
"""Export the data for the web replay (docs/) from the real GA runs.

Re-runs exactly the GA runs of lunar_rover_ga.py (same seeds, same code)
and records, for every generation, the best path and a few runners-up, so
the web page can replay the evolution. It also draws one terrain image per
test case (shaded relief, slopes > 20 deg in red, permanent shadow in blue).

Usage (from the repository root):
    python web/export_replay.py

Writes docs/data/TC1.json ... TC3.json and docs/img/TC1.jpg ... TC3.jpg.
The final costs are checked against results/TCx/results_TCx.json.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lunar_rover_ga as ga  # noqa: E402

DOCS = ROOT / "docs"
TOP_K = 10          # runners-up drawn behind the best path
N_SEEDS = 3         # same as the default run of lunar_rover_ga.py


class RecordingPlanner(ga.GeneticPlanner):
    """GeneticPlanner.run() with a recorder; identical random calls."""

    def run(self, seeds=(), generations=ga.GENERATIONS,
            pop_size=ga.POP_SIZE):
        pop = [np.array(s, int).reshape(-1, 2) for s in seeds]
        while len(pop) < pop_size:
            pop.append(self.random_ind())
        frames = []
        for gen in range(generations + 1):
            fit = np.array([ga.evaluate(self.t, p)[0] for p in pop])
            order = np.argsort(fit)
            frames.append(self.frame(pop, fit, order))
            if gen == generations:
                break
            new = [pop[i] for i in order[:ga.ELITE]]
            while len(new) < pop_size:
                child = self.crossover(self.tournament(pop, fit),
                                       self.tournament(pop, fit))
                new.append(self.mutate(child))
            pop = new
        return frames

    def frame(self, pop, fit, order):
        best = pop[order[0]]
        _, tot, _ = ga.evaluate(self.t, best)
        seen, others = {best.tobytes()}, []
        for i in order[1:]:
            key = pop[i].tobytes()
            if key not in seen:
                seen.add(key)
                others.append(pop[i].ravel().tolist())
            if len(others) == TOP_K:
                break
        return {"cost": round(float(fit[order[0]]), 1),
                "median": round(float(np.median(fit)), 1),
                "L": round(tot["L"] / 1e3, 2), "E": round(tot["E"]),
                "S": round(tot["S"] / 1e3, 2), "P": int(tot["P"]),
                "best": best.ravel().tolist(), "others": others}


def terrain_image(t, scale):
    """Shaded relief with steep cells (red) and permanent shadow (blue)."""
    shade = ga.hillshade(t.Z)
    base = (40 + 200 * shade).astype(np.uint8)
    rgb = np.stack([base] * 3, axis=-1).astype(float)
    big = np.array(Image.fromarray(rgb.astype(np.uint8)).resize(
        (t.W * scale, t.H * scale), Image.BICUBIC), float)
    up = np.ones((scale, scale), bool)
    psr = np.kron(t.SHADOW, up)[..., None]
    obst = np.kron(t.OBST, up)[..., None]
    big = np.where(psr, 0.45 * big + 0.55 * np.array([40, 120, 255]), big)
    big = np.where(obst, 0.45 * big + 0.55 * np.array([255, 70, 60]), big)
    return Image.fromarray(np.clip(big, 0, 255).astype(np.uint8))


def export_case(case, data):
    t = ga.Terrain(case, data)
    ref = json.loads((ROOT / "results" / case / f"results_{case}.json")
                     .read_text())
    a_cells = ga.astar(t)
    seeds = ga.seed_individuals(t, a_cells)
    runs = {}
    for label, offset, init in (("seeded", 0, seeds), ("random", 100, ())):
        best = None
        for s in range(1, N_SEEDS + 1):
            frames = RecordingPlanner(t, offset + s).run(init)
            if best is None or frames[-1]["cost"] < best[1][-1]["cost"]:
                best = (offset + s, frames)
        runs[label] = {"seed": best[0], "frames": best[1]}
    # The replayed runs must be the ones in the results tables.
    for label, key in (("seeded", "ga_astar_seeded"),
                       ("random", "ga_random_init")):
        got, want = runs[label]["frames"][-1]["cost"], ref[key]["cost"]
        if abs(got - want) > 0.11:
            raise SystemExit(f"{case} {label}: {got} != {want}")

    scale = max(2, round(1600 / max(t.H, t.W)))
    (DOCS / "img").mkdir(parents=True, exist_ok=True)
    terrain_image(t, scale).save(DOCS / "img" / f"{case}.jpg", quality=86)
    out = {
        "case": case, "route": ref["route"].replace(" -> ", " → "),
        "start_site": ref["start"], "goal_site": ref["goal"],
        "grid": [t.H, t.W], "cell_m": ga.CELL,
        "window_km": ref["window_km"],
        "straight_km": ref["straight_distance_km"],
        "start": t.start.tolist(), "goal": t.goal.tolist(),
        "straight": ref["straight"], "astar": ref["astar"],
        "astar_path": a_cells.ravel().tolist(),
        "ga_seeded": ref["ga_astar_seeded"],
        "ga_random": ref["ga_random_init"],
        "runs": runs,
    }
    (DOCS / "data").mkdir(parents=True, exist_ok=True)
    path = DOCS / "data" / f"{case}.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{case}: replay seeds seeded={runs['seeded']['seed']} "
          f"random={runs['random']['seed']}, final costs match, "
          f"{path.stat().st_size / 1e3:.0f} kB json")


def main():
    data = np.load(ROOT / "terrain_data.npz")
    t0 = time.perf_counter()
    for case in ga.TEST_CASES:
        export_case(case, data)
    print(f"done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
