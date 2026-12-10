#!/usr/bin/env python3
"""Lunar rover path planning with a genetic algorithm on real LRO LOLA terrain.

CS3501 Introduction to Artificial Intelligence, Track A (Genetic Algorithms).

The program plans a rover path between two lunar south pole sites taken from
the Lunar Landing Site Navigator (NASA Space Apps 2026). It uses:

* LDEM_80S_80MPP_ADJ: LOLA south polar elevation model, 80 m per pixel.
* LPSR_80S_20MPP_ADJ: LOLA permanently shadowed region map, 20 m per pixel.

Both come from NASA PGDA product 90 (Barker et al. 2023, PSJ 4, 183).

Each candidate path (chromosome) is a variable-length list of integer
waypoints (row, col) between a fixed start and goal. The GA minimises a
weighted cost made of 3D length, driving energy, slope risk, distance driven
in permanent shadow and a large penalty for every cell steeper than 20 deg.
It is compared with the straight line and with A* on the same cost map.

Usage
-----
    python lunar_rover_ga.py                 # run the 3 test cases
    python lunar_rover_ga.py --case TC2      # run one test case
    python lunar_rover_ga.py --seeds 1       # one GA seed per case (faster)
    python lunar_rover_ga.py --rebuild-data --dem LDEM_80S_80MPP_ADJ.tif \\
        --psr LPSR_80S_20MPP_ADJ.tif         # re-cut terrain from the TIFFs

The terrain windows cut from the two GeoTIFFs are stored in
terrain_data.npz next to this file, so the large TIFFs (181 MB and 154 MB)
are only needed with --rebuild-data. Requires numpy and matplotlib.
"""

import argparse
import csv
import heapq
import json
import math
import struct
import time
import zlib
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")  # write PNG files without a display
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "terrain_data.npz"
RESULTS_DIR = HERE / "results"

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------

MOON_RADIUS = 1737400.0  # m, sphere used by the LOLA polar products
DEM_ORIGIN = -304000.0   # m, x of the left edge and -y of the top edge
DEM_PIXEL = 80.0         # m, LDEM_80S_80MPP_ADJ
PSR_PIXEL = 20.0         # m, LPSR_80S_20MPP_ADJ
CELL = 160.0             # m, GA grid cell (2 x 2 DEM pixels, 8 x 8 PSR pixels)

# Sites: final coordinates from the Navigator's docs/data/sites.json.
SITES = {
    "shackleton_rim": ("Shackleton rim", -89.77967, -156.35098),
    "de_gerlache_rim": ("de Gerlache rim", -88.66481, -68.37728),
    "malapert_massif": ("Malapert massif", -85.98451, 2.23948),
    "haworth_rim": ("Haworth rim", -86.54001, -1.37588),
}

# Three test cases = three different (start, goal) pairs.
TEST_CASES = {
    "TC1": ("de_gerlache_rim", "shackleton_rim"),
    "TC2": ("haworth_rim", "malapert_massif"),
    "TC3": ("shackleton_rim", "haworth_rim"),
}

# Rover and terrain model.
ROVER_MASS = 300.0   # kg
LUNAR_G = 1.62       # m/s^2
MU_ROLL = 0.15       # rolling-resistance coefficient on regolith
MAX_SLOPE = 20.0     # deg, steeper cells are obstacles

# Fitness weights: cost = wL*L + wE*E + wR*R + wS*S + wP*P
#   L  3D path length (m)
#   E  driving energy (kJ)
#   R  slope risk, sum of d_km * (slope / MAX_SLOPE)^2
#   S  distance driven inside permanently shadowed cells (m)
#   P  number of obstacle cells (slope > MAX_SLOPE) on the path
WEIGHTS = {"L": 1.0, "E": 1.0, "R": 500.0, "S": 0.5, "P": 5000.0}

# GA parameters.
POP_SIZE = 150
GENERATIONS = 150
ELITE = 5
TOURNAMENT_K = 4
P_CROSSOVER = 0.9
P_MUTATION = 0.9
MAX_WAYPOINTS = 40
INIT_WAYPOINTS = (2, 8)  # random individuals get 2..7 waypoints

# Eight neighbour moves on the grid (used by A* and the cost tables).
MOVES = [(-1, -1), (-1, 0), (-1, 1), (0, -1),
         (0, 1), (1, -1), (1, 0), (1, 1)]


# ---------------------------------------------------------------------------
# 2. Reading the LOLA GeoTIFFs (tiled, deflate, floating-point predictor)
# ---------------------------------------------------------------------------

_TIFF_TYPES = {1: ("B", 1), 2: ("B", 1), 3: ("H", 2), 4: ("I", 4),
               11: ("f", 4), 12: ("d", 8), 16: ("Q", 8)}


def _read_tiff_tags(f):
    """Return the tags of the first image of a (Big)TIFF file."""
    head = f.read(16)
    bo = "<" if head[:2] == b"II" else ">"
    big = struct.unpack(bo + "H", head[2:4])[0] == 43
    if big:
        f.seek(struct.unpack(bo + "Q", head[8:16])[0])
        count = struct.unpack(bo + "Q", f.read(8))[0]
        size = 20
    else:
        f.seek(struct.unpack(bo + "I", head[4:8])[0])
        count = struct.unpack(bo + "H", f.read(2))[0]
        size = 12
    raw = f.read(count * size)
    tags = {}
    for i in range(count):
        e = raw[i * size:(i + 1) * size]
        if big:
            tag, typ, n = struct.unpack(bo + "HHQ", e[:12])
            val = e[12:]
        else:
            tag, typ, n = struct.unpack(bo + "HHI", e[:8])
            val = e[8:]
        fmt, width = _TIFF_TYPES.get(typ, ("B", 1))
        if width * n > len(val):  # value stored elsewhere in the file
            pos = f.tell()
            f.seek(struct.unpack(bo + ("Q" if big else "I"), val)[0])
            data = f.read(width * n)
            f.seek(pos)
        else:
            data = val[:width * n]
        tags[tag] = struct.unpack(bo + fmt * n, data)
    return tags


def read_window(path, r0, r1, c0, c1):
    """Read rows r0:r1 and columns c0:c1 of a tiled float32 GeoTIFF.

    Only the tiles that overlap the window are decompressed, so a 56 km
    window is read from the 181 MB DEM in about a second without GIS tools.
    """
    with open(path, "rb") as f:
        t = _read_tiff_tags(f)
        if t[259][0] != 8 or t[258][0] != 32 or t[317][0] != 3:
            raise ValueError("expected deflate, float32, predictor 3")
        width = t[256][0]
        tw, th = t[322][0], t[323][0]
        offsets, counts = t[324], t[325]
        tiles_x = -(-width // tw)
        out = np.full((r1 - r0, c1 - c0), np.nan, np.float32)
        for ty in range(r0 // th, (r1 - 1) // th + 1):
            for tx in range(c0 // tw, (c1 - 1) // tw + 1):
                i = ty * tiles_x + tx
                f.seek(offsets[i])
                raw = zlib.decompress(f.read(counts[i]))
                a = np.frombuffer(raw, np.uint8).reshape(th, 4 * tw)
                a = np.cumsum(a, axis=1, dtype=np.uint8)  # undo differencing
                a = a.reshape(th, 4, tw).transpose(0, 2, 1)  # byte planes
                tile = np.ascontiguousarray(a).view(">f4").reshape(th, tw)
                R0, C0 = ty * th, tx * tw
                rr0, rr1 = max(r0, R0), min(r1, R0 + th)
                cc0, cc1 = max(c0, C0), min(c1, C0 + tw)
                out[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = \
                    tile[rr0 - R0:rr1 - R0, cc0 - C0:cc1 - C0]
    return out


def latlon_to_xy(lat, lon):
    """South polar stereographic x, y (m) on the Moon sphere, lon 0 = +y."""
    rho = 2 * MOON_RADIUS * math.tan(math.radians(90 + lat) / 2)
    return rho * math.sin(math.radians(lon)), rho * math.cos(math.radians(lon))


def block_mean(a, k):
    """Average k x k blocks (reduce resolution by a factor k)."""
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))


def case_window(case):
    """Map window (m) around the two sites of a test case, snapped to CELL."""
    (xa, ya), (xb, yb) = (latlon_to_xy(*SITES[s][1:])
                          for s in TEST_CASES[case])
    margin = max(8000.0, 0.25 * math.hypot(xb - xa, yb - ya))

    def snap(v, rounding):
        return rounding((v - DEM_ORIGIN) / CELL) * CELL + DEM_ORIGIN

    return (snap(min(xa, xb) - margin, math.floor),
            snap(max(xa, xb) + margin, math.ceil),
            snap(min(ya, yb) - margin, math.floor),
            snap(max(ya, yb) + margin, math.ceil))


def build_terrain_data(dem_path, psr_path):
    """Cut every test-case window from the TIFFs and save terrain_data.npz."""
    store = {}
    for case in TEST_CASES:
        xmin, xmax, ymin, ymax = case_window(case)
        c0 = round((xmin - DEM_ORIGIN) / DEM_PIXEL)
        c1 = round((xmax - DEM_ORIGIN) / DEM_PIXEL)
        r0 = round((-DEM_ORIGIN - ymax) / DEM_PIXEL)
        r1 = round((-DEM_ORIGIN - ymin) / DEM_PIXEL)
        dem = read_window(dem_path, r0, r1, c0, c1)
        k = round(DEM_PIXEL / PSR_PIXEL)
        psr = read_window(psr_path, r0 * k, r1 * k, c0 * k, c1 * k)
        z = block_mean(dem, round(CELL / DEM_PIXEL)).astype(np.float32)
        frac = block_mean(np.nan_to_num(psr), round(CELL / PSR_PIXEL))
        store[f"{case}_z"] = z
        store[f"{case}_psr"] = np.round(frac * 64).astype(np.uint8)
        store[f"{case}_window"] = np.array([xmin, xmax, ymin, ymax])
        print(f"{case}: window x {xmin / 1e3:.1f}..{xmax / 1e3:.1f} km, "
              f"y {ymin / 1e3:.1f}..{ymax / 1e3:.1f} km -> grid {z.shape}")
    np.savez_compressed(DATA_FILE, **store)
    print(f"saved {DATA_FILE.name} ({DATA_FILE.stat().st_size / 1e6:.1f} MB)")


# ---------------------------------------------------------------------------
# 3. Terrain features and the cost model
# ---------------------------------------------------------------------------

def slope_deg(z):
    """Slope angle (deg) of every cell from the elevation gradient."""
    gy, gx = np.gradient(z.astype(np.float64), CELL)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


class Terrain:
    """Elevation, slope, obstacle and shadow grids for one test case."""

    def __init__(self, case, data):
        self.case = case
        self.Z = data[f"{case}_z"].astype(np.float64)
        self.window = data[f"{case}_window"]
        self.SLOPE = slope_deg(self.Z)
        self.SHADOW = data[f"{case}_psr"] / 64.0 > 0.5  # >half of cell is PSR
        self.H, self.W = self.Z.shape
        s, g = TEST_CASES[case]
        self.start = self.to_cell(*latlon_to_xy(*SITES[s][1:]))
        self.goal = self.to_cell(*latlon_to_xy(*SITES[g][1:]))
        self.OBST = self.SLOPE > MAX_SLOPE
        # The landing site and the target are given: their own cell and its
        # 8 neighbours are treated as reachable even if steep at 160 m.
        for r, c in (self.start, self.goal):
            self.OBST[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2] = False
        self.name = f"{SITES[s][0]} -> {SITES[g][0]}"

    def to_cell(self, x, y):
        xmin, _, _, ymax = self.window
        return np.array([int((ymax - y) // CELL), int((x - xmin) // CELL)])

    def to_km(self, cells):
        xmin, _, _, ymax = self.window
        cells = np.asarray(cells, float)
        return ((xmin + (cells[:, 1] + 0.5) * CELL) / 1000,
                (ymax - (cells[:, 0] + 0.5) * CELL) / 1000)

    def step_terms(self, ra, ca, rb, cb, h=None):
        """Cost terms of moving between neighbouring cells a -> b (arrays).

        h is the horizontal length of each step (m). By default it is the
        grid step (160 m or 226 m); along a straight waypoint segment it is
        the segment length divided by its number of steps.
        """
        if h is None:
            h = CELL * np.hypot(rb - ra, cb - ca)
        dz = self.Z[rb, cb] - self.Z[ra, ca]
        d = np.hypot(h, dz)                            # 3D distance
        # rolling: mu*m*g*cos(theta)*d = mu*m*g*h ; climbing: m*g*max(dz, 0)
        energy = ROVER_MASS * LUNAR_G * (MU_ROLL * h + np.maximum(dz, 0)) / 1e3
        slope = 0.5 * (self.SLOPE[ra, ca] + self.SLOPE[rb, cb])
        risk = d / 1e3 * (slope / MAX_SLOPE) ** 2
        shadow = d * 0.5 * (self.SHADOW[ra, ca] + self.SHADOW[rb, cb])
        obst = self.OBST[rb, cb].astype(float)
        return {"L": d, "E": energy, "R": risk, "S": shadow, "P": obst}


def path_cells(points):
    """Expand waypoints into the chain of grid cells the rover drives over.

    Returns the cells and the horizontal length (m) of each step: a straight
    segment of length l crossed in n cell steps gives n steps of l / n.
    """
    points = np.asarray(points, int)
    keep = np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]
    points = points[keep]                       # drop repeated waypoints
    d = np.diff(points, axis=0)
    n = np.abs(d).max(axis=1)                   # cell steps per segment
    seg = np.repeat(np.arange(len(n)), n)
    t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + 1) / n[seg]
    cells = np.rint(points[seg] + d[seg] * t[:, None]).astype(int)
    step_h = (CELL * np.hypot(d[:, 0], d[:, 1]) / n)[seg]
    return np.vstack([points[:1], cells]), step_h


def evaluate(terrain, waypoints, weights=WEIGHTS):
    """Fitness (cost to minimise) and the metric totals of one path."""
    pts = np.vstack([terrain.start, np.reshape(waypoints, (-1, 2)),
                     terrain.goal])
    cells, step_h = path_cells(pts)
    a, b = cells[:-1], cells[1:]
    terms = terrain.step_terms(a[:, 0], a[:, 1], b[:, 0], b[:, 1], step_h)
    totals = {k: float(v.sum()) for k, v in terms.items()}
    cost = sum(weights[k] * totals[k] for k in weights)
    return cost, totals, cells


# ---------------------------------------------------------------------------
# 4. Baselines: straight line and A*
# ---------------------------------------------------------------------------

def astar(terrain, weights=WEIGHTS):
    """A* on the 8-connected grid with exactly the GA's step costs."""
    H, W = terrain.H, terrain.W
    rr, cc = np.mgrid[0:H, 0:W]
    step_cost = []
    for dr, dc in MOVES:
        rb, cb = np.clip(rr + dr, 0, H - 1), np.clip(cc + dc, 0, W - 1)
        terms = terrain.step_terms(rr, cc, rb, cb)
        step_cost.append(sum(weights[k] * terms[k] for k in weights)
                         .ravel().tolist())
    # Admissible heuristic: every metre of horizontal distance costs at least
    # wL (length) + wE * mu*m*g/1000 (rolling energy).
    h_per_m = (weights["L"]
               + weights["E"] * MU_ROLL * ROVER_MASS * LUNAR_G / 1e3)
    gr, gc = map(int, terrain.goal)
    s = int(terrain.start[0]) * W + int(terrain.start[1])
    t = gr * W + gc
    g = [math.inf] * (H * W)
    parent = [-1] * (H * W)
    closed = bytearray(H * W)
    g[s] = 0.0
    heap = [(0.0, s)]
    while heap:
        _, u = heapq.heappop(heap)
        if closed[u]:
            continue
        if u == t:
            break
        closed[u] = 1
        r, c = divmod(u, W)
        for k, (dr, dc) in enumerate(MOVES):
            r2, c2 = r + dr, c + dc
            if 0 <= r2 < H and 0 <= c2 < W:
                v = r2 * W + c2
                ng = g[u] + step_cost[k][u]
                if ng < g[v]:
                    g[v] = ng
                    parent[v] = u
                    f = ng + h_per_m * CELL * math.hypot(r2 - gr, c2 - gc)
                    heapq.heappush(heap, (f, v))
    path = [t]
    while path[-1] != s:
        path.append(parent[path[-1]])
    return np.array([divmod(u, W) for u in path[::-1]])


def route_cost(terrain, points, weights=WEIGHTS):
    """Weighted cost of driving straight segments through the given points."""
    cells, step_h = path_cells(points)
    a, b = cells[:-1], cells[1:]
    terms = terrain.step_terms(a[:, 0], a[:, 1], b[:, 0], b[:, 1], step_h)
    return sum(weights[k] * float(terms[k].sum()) for k in weights)


def simplify(terrain, cells, max_points=MAX_WAYPOINTS):
    """Cost-aware Ramer-Douglas-Peucker: turn an A* cell chain into a few
    waypoints. A shortcut replaces part of the chain only if it costs no
    more (times 1 + tol) than that part, so the seed is never worse."""
    def split(lo, hi, tol, keep):
        if hi - lo < 2:
            return
        if route_cost(terrain, cells[[lo, hi]]) <= \
                route_cost(terrain, cells[lo:hi + 1]) * (1 + tol):
            return
        a, ab = cells[lo].astype(float), (cells[hi] - cells[lo]).astype(float)
        seg = cells[lo + 1:hi] - a
        dist = np.abs(ab[0] * seg[:, 1] - ab[1] * seg[:, 0])
        i = lo + 1 + (int(np.argmax(dist)) if dist.max() > 0
                      else (hi - lo) // 2 - 1)
        keep.add(i)
        split(lo, i, tol, keep)
        split(i, hi, tol, keep)

    tol = 0.0
    while True:
        keep = set()
        split(0, len(cells) - 1, tol, keep)
        if len(keep) <= max_points:
            return cells[sorted(keep)]
        tol = 0.002 if tol == 0 else tol * 2


def seed_individuals(terrain, base_path):
    """A* paths under four weightings, simplified to waypoint lists."""
    variants = [{"E": 4.0}, {"S": 4.0}, {"R": 3.0, "L": 0.5}]
    seeds = [simplify(terrain, base_path)]
    for v in variants:
        w = {k: WEIGHTS[k] * v.get(k, 1.0) for k in WEIGHTS}
        seeds.append(simplify(terrain, astar(terrain, w)))
    return seeds


# ---------------------------------------------------------------------------
# 5. Genetic algorithm
# ---------------------------------------------------------------------------

class GeneticPlanner:
    """Variable-length waypoint GA with tournament selection and elitism."""

    def __init__(self, terrain, seed):
        self.t = terrain
        self.rng = np.random.default_rng(seed)
        self.line = (terrain.goal - terrain.start).astype(float)
        self.spread = 0.12 * np.hypot(*self.line)  # init scatter (cells)

    def clip(self, ind):
        ind[:, 0] = np.clip(ind[:, 0], 0, self.t.H - 1)
        ind[:, 1] = np.clip(ind[:, 1], 0, self.t.W - 1)
        return ind

    def progress(self, pts):
        """Position along the start->goal line (0 = start, 1 = goal)."""
        return (pts - self.t.start) @ self.line / (self.line @ self.line)

    def random_ind(self):
        k = self.rng.integers(*INIT_WAYPOINTS)
        base = np.linspace(self.t.start, self.t.goal, k + 2)[1:-1]
        noise = self.rng.normal(0, self.spread, base.shape)
        return self.clip(np.rint(base + noise).astype(int))

    def tournament(self, pop, fit):
        idx = self.rng.integers(0, len(pop), TOURNAMENT_K)
        return pop[idx[np.argmin(fit[idx])]]

    def crossover(self, a, b):
        """Head of parent a + tail of parent b, cut at the same progress."""
        if self.rng.random() > P_CROSSOVER or len(a) == 0 or len(b) == 0:
            return a.copy()
        i = self.rng.integers(0, len(a) + 1)
        cut = self.progress(a[i - 1]) if i > 0 else 0.0
        j = int(np.argmax(self.progress(b) > cut)) \
            if np.any(self.progress(b) > cut) else len(b)
        return np.vstack([a[:i], b[j:]]).reshape(-1, 2).astype(int)

    def mutate(self, ind):
        """Move, insert or delete one waypoint."""
        ind = ind.copy()
        if self.rng.random() > P_MUTATION:
            return ind
        op = self.rng.random()
        if (op < 0.6 or len(ind) >= MAX_WAYPOINTS) and len(ind) > 0:
            i = self.rng.integers(len(ind))
            sigma = self.rng.choice([1.5, 5.0, 15.0])
            ind[i] = np.rint(ind[i] + self.rng.normal(0, sigma, 2))
        elif op < 0.8 or len(ind) == 0:
            pts = np.vstack([self.t.start, ind, self.t.goal])
            i = self.rng.integers(len(pts) - 1)
            mid = (pts[i] + pts[i + 1]) / 2 + self.rng.normal(0, 5.0, 2)
            ind = np.insert(ind, i, np.rint(mid).astype(int), axis=0)
        else:
            ind = np.delete(ind, self.rng.integers(len(ind)), axis=0)
        return self.clip(ind)

    def run(self, seeds=(), generations=GENERATIONS, pop_size=POP_SIZE):
        pop = [np.array(s, int).reshape(-1, 2) for s in seeds]
        while len(pop) < pop_size:
            pop.append(self.random_ind())
        best_hist, median_hist = [], []
        t0 = time.perf_counter()
        for gen in range(generations + 1):
            fit = np.array([evaluate(self.t, p)[0] for p in pop])
            order = np.argsort(fit)
            best_hist.append(float(fit[order[0]]))
            median_hist.append(float(np.median(fit)))
            if gen == generations:            # termination guard
                break
            new = [pop[i] for i in order[:ELITE]]  # elitism
            while len(new) < pop_size:
                child = self.crossover(self.tournament(pop, fit),
                                       self.tournament(pop, fit))
                new.append(self.mutate(child))
            pop = new
        return {"best": pop[order[0]], "best_hist": best_hist,
                "median_hist": median_hist,
                "runtime_s": time.perf_counter() - t0}


# ---------------------------------------------------------------------------
# 6. Experiments, figures and tables
# ---------------------------------------------------------------------------

def metrics(terrain, waypoints):
    cost, tot, cells = evaluate(terrain, waypoints)
    return {"cost": round(cost, 1),
            "length_km": round(tot["L"] / 1e3, 2),
            "energy_kJ": round(tot["E"], 0),
            "risk": round(tot["R"], 2),
            "psr_km": round(tot["S"] / 1e3, 2),
            "obstacle_cells": int(tot["P"]),
            "max_slope_deg": round(float(terrain.SLOPE[cells[:, 0],
                                                       cells[:, 1]].max()), 1),
            "waypoints": int(np.reshape(waypoints, (-1, 2)).shape[0])}


def hillshade(z, az=315.0, alt=35.0):
    gy, gx = np.gradient(z, CELL)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    a, e = math.radians(az), math.radians(alt)
    return np.clip(np.sin(e) * np.cos(slope) + np.cos(e) * np.sin(slope)
                   * np.cos(a - aspect), 0, 1)


def plot_path_map(t, paths, out):
    xmin, xmax, ymin, ymax = t.window / 1000
    ext = [xmin, xmax, ymin, ymax]
    aspect = (ymax - ymin) / (xmax - xmin)
    fig, ax = plt.subplots(figsize=(8, min(max(7 * aspect, 5), 14)))
    ax.imshow(hillshade(t.Z), cmap="gray", extent=ext)
    blue = ListedColormap(["#1e78ff"])
    red = ListedColormap(["#e8261c"])
    ax.imshow(np.ma.masked_where(~t.SHADOW, t.SHADOW), cmap=blue,
              alpha=0.55, extent=ext)
    ax.imshow(np.ma.masked_where(~t.OBST, t.OBST), cmap=red,
              alpha=0.6, extent=ext)
    styles = {"Straight line": ("c", "--", 1.5),
              "A*": ("m", "-", 3.5),
              "GA (best)": ("yellow", "-", 1.8)}
    for label, cells in paths.items():
        col, ls, lw = styles[label]
        x, y = t.to_km(cells)
        ax.plot(x, y, color=col, ls=ls, lw=lw, label=label)
    sx, sy = t.to_km([t.start])
    gx, gy = t.to_km([t.goal])
    ax.plot(sx, sy, "^", color="lime", ms=12, mec="k", label="Start")
    ax.plot(gx, gy, "*", color="red", ms=16, mec="k", label="Goal")
    ax.plot([], [], "s", color="#e8261c", alpha=0.6, label="Slope > 20 deg")
    ax.plot([], [], "s", color="#1e78ff", alpha=0.6,
            label="Permanent shadow (PSR)")
    ax.set_xlabel("x (km, south polar stereographic)")
    ax.set_ylabel("y (km)")
    ax.set_title(f"{t.case}: {t.name}")
    ax.legend(loc="best", fontsize=8, framealpha=0.85)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_convergence(t, runs_seeded, runs_random, astar_cost, out):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = plt.cm.tab10.colors
    for i, (rs, rr) in enumerate(zip(runs_seeded, runs_random)):
        ax[0].plot(rs["best_hist"], color=colors[i], lw=2,
                   label=f"A*-seeded GA, seed {i + 1}")
        ax[0].plot(rr["best_hist"], color=colors[i], ls="--",
                   label=f"Random-init GA, seed {i + 1}")
    for a in ax:
        a.axhline(astar_cost, color="gray", ls=":", lw=1.5, label="A* alone")
        a.set_xlabel("Generation")
        a.grid(alpha=0.3)
    starts = [r["best_hist"][0] for r in runs_seeded + runs_random]
    top = min(max(starts), 1.5 * astar_cost)
    ax[0].set_ylim(None, top * 1.02)
    ax[0].set_ylabel("Best cost (lower is better)")
    ax[0].set_title("Best cost per generation"
                    + (" (early values clipped)" if max(starts) > top else ""))
    ax[0].legend(fontsize=7)
    for i, (rs, rr) in enumerate(zip(runs_seeded, runs_random)):
        ax[1].plot(rs["best_hist"], color=colors[i], lw=2)
        ax[1].plot(rr["best_hist"], color=colors[i], ls="--")
    finals = [r["best_hist"][-1] for r in runs_seeded + runs_random]
    lo = min(finals + [astar_cost])
    ax[1].set_ylim(lo * 0.995, max(finals + [astar_cost]) * 1.03)
    ax[1].set_ylabel("Best cost (zoom)")
    ax[1].set_title("Zoom near the final cost")
    fig.suptitle(f"{t.case}: {t.name}")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def run_case(case, data, n_seeds):
    t = Terrain(case, data)
    out = RESULTS_DIR / case
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {case}: {t.name} | grid {t.H} x {t.W} cells of "
          f"{CELL:.0f} m | start {t.start.tolist()} goal {t.goal.tolist()}")

    straight = metrics(t, [])
    t0 = time.perf_counter()
    a_cells = astar(t)
    a_time = time.perf_counter() - t0
    a_cost = evaluate(t, a_cells[1:-1])[0]
    a_res = metrics(t, a_cells[1:-1])
    a_res["waypoints"] = len(a_cells) - 2
    a_res["runtime_s"] = round(a_time, 1)
    print(f"straight: {straight}\nA*      : {a_res}")

    t0 = time.perf_counter()
    seeds = seed_individuals(t, a_cells)
    seed_time = time.perf_counter() - t0
    seeded, rand = [], []
    for s in range(1, n_seeds + 1):
        seeded.append(GeneticPlanner(t, s).run(seeds))
        rand.append(GeneticPlanner(t, 100 + s).run())
        print(f"seed {s}: GA(A*-seeded) {seeded[-1]['best_hist'][-1]:.0f} "
              f"[{seeded[-1]['runtime_s']:.1f} s], GA(random) "
              f"{rand[-1]['best_hist'][-1]:.0f} "
              f"[{rand[-1]['runtime_s']:.1f} s]")

    best = min(seeded, key=lambda r: r["best_hist"][-1])
    best_rand = min(rand, key=lambda r: r["best_hist"][-1])
    ga_res = metrics(t, best["best"])
    ga_rand = metrics(t, best_rand["best"])
    for res, runs in ((ga_res, seeded), (ga_rand, rand)):
        finals = np.array([r["best_hist"][-1] for r in runs])
        res["cost_mean"] = round(float(finals.mean()), 1)
        res["cost_std"] = round(float(finals.std()), 1)
        res["runtime_s"] = round(float(np.mean([r["runtime_s"]
                                                for r in runs])), 1)
    ga_res["seeding_time_s"] = round(seed_time, 1)
    print(f"GA best : {ga_res}\nGA rand : {ga_rand}")

    plot_convergence(t, seeded, rand, a_cost, out / f"convergence_{case}.png")
    plot_path_map(t, {"Straight line": path_cells([t.start, t.goal])[0],
                      "A*": a_cells,
                      "GA (best)": evaluate(t, best["best"])[2]},
                  out / f"path_map_{case}.png")

    n_cells = t.H * t.W
    result = {
        "case": case, "route": t.name,
        "start": {"site": TEST_CASES[case][0],
                  "lat": SITES[TEST_CASES[case][0]][1],
                  "lon": SITES[TEST_CASES[case][0]][2],
                  "cell": t.start.tolist()},
        "goal": {"site": TEST_CASES[case][1],
                 "lat": SITES[TEST_CASES[case][1]][1],
                 "lon": SITES[TEST_CASES[case][1]][2],
                 "cell": t.goal.tolist()},
        "window_km": [round(v / 1000, 2) for v in t.window],
        "grid": [t.H, t.W], "cell_m": CELL,
        "straight_distance_km": round(
            CELL * float(np.hypot(*(t.goal - t.start))) / 1e3, 2),
        "obstacle_share_pct": round(100 * float(t.OBST.mean()), 1),
        "psr_share_pct": round(100 * float(t.SHADOW.mean()), 1),
        "search_space_log10_7_waypoints": round(7 * math.log10(n_cells), 1),
        "ga_params": {"population": POP_SIZE, "generations": GENERATIONS,
                      "elite": ELITE, "tournament_k": TOURNAMENT_K,
                      "p_crossover": P_CROSSOVER, "p_mutation": P_MUTATION,
                      "max_waypoints": MAX_WAYPOINTS, "seeds": n_seeds},
        "weights": WEIGHTS,
        "straight": straight, "astar": a_res,
        "ga_astar_seeded": ga_res, "ga_random_init": ga_rand,
        "ga_best_waypoints_cells": best["best"].tolist(),
        "ga_best_waypoints_km": [[round(x, 3), round(y, 3)] for x, y
                                 in zip(*t.to_km(best["best"]))],
    }
    result["_histories"] = {"seeded": [r["best_hist"] for r in seeded],
                            "random": [r["best_hist"] for r in rand],
                            "astar_cost": a_cost}
    (out / f"results_{case}.json").write_text(json.dumps(
        {k: v for k, v in result.items() if k != "_histories"}, indent=1))
    with open(out / f"convergence_{case}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["generation"]
                   + [f"seeded_seed{i + 1}" for i in range(n_seeds)]
                   + [f"random_seed{i + 1}" for i in range(n_seeds)])
        for g in range(GENERATIONS + 1):
            w.writerow([g] + [round(r["best_hist"][g], 1)
                              for r in seeded + rand])
    return result


def write_summary(results):
    """Summary table (CSV + Markdown) and one figure with all test cases."""
    head = ["Case", "Route", "Method", "Best cost", "Mean cost +- std",
            "Length (km)", "Energy (kJ)", "PSR (km)", "Obstacle cells",
            "Max slope (deg)", "Runtime (s)"]
    rows = []
    for r in results:
        for label, key in (("Straight line", "straight"), ("A*", "astar"),
                           ("GA (A*-seeded)", "ga_astar_seeded"),
                           ("GA (random init)", "ga_random_init")):
            m = r[key]
            spread = (f"{m['cost_mean']:.0f} +- {m['cost_std']:.0f}"
                      if "cost_mean" in m else "")
            rows.append([r["case"], r["route"], label, f"{m['cost']:.0f}",
                         spread, m["length_km"], f"{m['energy_kJ']:.0f}",
                         m["psr_km"], m["obstacle_cells"],
                         m["max_slope_deg"], m.get("runtime_s", "")])
    with open(RESULTS_DIR / "summary_table.csv", "w", newline="") as f:
        csv.writer(f).writerows([head] + rows)
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    (RESULTS_DIR / "summary_table.md").write_text("\n".join(md) + "\n")
    print("\n" + "\n".join(md))

    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4))
    for ax, r in zip(np.atleast_1d(axes), results):
        h = r["_histories"]
        ref = h["astar_cost"]
        for i, hist in enumerate(h["seeded"]):
            ax.plot(np.array(hist) / ref, color="C0", lw=1.8,
                    label="A*-seeded GA" if i == 0 else None)
        for i, hist in enumerate(h["random"]):
            ax.plot(np.array(hist) / ref, color="C1", ls="--", lw=1.4,
                    label="Random-init GA" if i == 0 else None)
        ax.axhline(1.0, color="gray", ls=":", label="A* alone")
        ax.set_ylim(0.95, 1.15)
        ax.set_title(f"{r['case']}: {r['route']}", fontsize=10)
        ax.set_xlabel("Generation")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("Best cost / A* cost")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.suptitle("GA convergence on the three test cases "
                 f"({results[0]['ga_params']['seeds']} runs each)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "summary_convergence.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--case", choices=list(TEST_CASES), action="append",
                    help="test case to run (default: all)")
    ap.add_argument("--seeds", type=int, default=3,
                    help="GA runs per method and case (default 3)")
    ap.add_argument("--rebuild-data", action="store_true",
                    help="re-cut terrain_data.npz from the GeoTIFFs")
    ap.add_argument("--dem", default=str(HERE / "LDEM_80S_80MPP_ADJ.tif"))
    ap.add_argument("--psr", default=str(HERE / "LPSR_80S_20MPP_ADJ.tif"))
    args = ap.parse_args()

    if args.rebuild_data or not DATA_FILE.exists():
        build_terrain_data(args.dem, args.psr)
    data = np.load(DATA_FILE)
    RESULTS_DIR.mkdir(exist_ok=True)
    cases = args.case or list(TEST_CASES)
    results = [run_case(c, data, args.seeds) for c in cases]
    if len(results) == len(TEST_CASES):
        write_summary(results)


if __name__ == "__main__":
    main()
