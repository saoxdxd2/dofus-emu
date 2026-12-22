"""Real-map arenas for the encounter env's grid mode (wave 1).

Geometry is ported, not imported, from ``combat.battle_solver.CellMap`` /
``combat.map_field``: the env path must stay free of the solver's heavy
imports (numba kernel, scipy spectral stack), and the semantics are small
enough to carry exactly:

* walkable ``(flags & 5) == 1`` and sees-through ``(flags & 2) == 2``
  (``CellMap.walkable``/``sees``) -- combat semantics, NOT the ``& 1``
  walkable count the map graph uses (150735873: 132 combat vs 233 graph);
* cell -> point is the client's ``getMapPointFromCellId``:
  ``t = c % 14 - c // 28; (t + 19, t + c // 14)`` -- 560 cells on a
  staggered 40x14-style lattice, so neighbours are point-space cardinals,
  never ``cell +- 1`` arithmetic;
* BFS distance over cardinal walkable neighbours (``map_field`` precedent:
  int16 matrix, 999 unreachable);
* directed LoS: origin-exclusive, target-inclusive ``getLine`` points must
  all see through (``CellMap.has_los``). The precomputed matrix carries the
  static terrain half; ``line_cells`` below names the segment cells the
  env's dynamic actor check walks (every alive actor on a segment cell
  blocks, except the target itself).

Arena pool: 32 maps. The 4 capture maps named by the grid scout
(150341634 lives only in the asset cache in this checkout; the loader
searches it) plus a deterministic stratified stride over the sorted
qualifying ids (963 maps at selection time had combat-walkable in
[100, 450] and a main component >= 95% of walkable; stride ``len/28``).
32 because LoS is O(560^2) per arena even vectorized, tables are
loaded lazily per referenced arena and cached in-process; boss packs are
the grid-first consumers per the scout, trash stays pairwise.

Everything here is numpy-only and lazily loaded: importing this module
builds only the 560-entry point table.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

NB_CELLS = 560
UNREACHABLE = 999          # int16 sentinel, same value as map_field.UNREACHABLE
_WALKABLE_LO, _WALKABLE_HI = 100, 450
_MAIN_COMPONENT_MIN = 0.95

#: Capture maps first (scout-verified), then the stratified 28.
POOL_IDS: Tuple[int, ...] = (
    150341634, 150735873, 150736385, 150735361,
    100139008, 130025476, 130548225, 133133, 134409, 135441, 135969,
    136978, 137991, 139024, 140067, 141597, 142628, 144415, 145489923,
    146464, 147257, 148235, 148787, 149553665, 150471428, 150734082,
    150994944, 151388673, 68421637, 73402627, 75497731, 75499779,
)


def cell_point(cell: int) -> Tuple[int, int]:
    """Cell id -> map point, ported from battle_solver.cell_point."""
    t = cell % 14 - cell // 28
    return (t + 19, t + cell // 14)


POINTS: np.ndarray = np.asarray([cell_point(c) for c in range(NB_CELLS)],
                                dtype=np.int32)          # [560, 2] (x, y)
POINT_OF: Dict[Tuple[int, int], int] = {cell_point(c): c for c in range(NB_CELLS)}
_MIN_X = int(POINTS[:, 0].min())
_MIN_Y = int(POINTS[:, 1].min())
POINT_W = int(POINTS[:, 0].max()) - _MIN_X + 1
POINT_H = int(POINTS[:, 1].max()) - _MIN_Y + 1


def point_lookup() -> np.ndarray:
    """[POINT_W, POINT_H] int32: point -> cell, -1 off-lattice."""
    out = np.full((POINT_W, POINT_H), -1, dtype=np.int32)
    out[POINTS[:, 0] - _MIN_X, POINTS[:, 1] - _MIN_Y] = np.arange(NB_CELLS)
    return out


POINT_LOOKUP: np.ndarray = point_lookup()
POINT_MIN = (_MIN_X, _MIN_Y)
# Longest possible getLine walk (steps along the major point axis); the env's
# batched dynamic-LoS simulation unrolls exactly this many steps.
LINE_MAX_STEPS = int(max(POINT_W, POINT_H) - 1)

_CARDINAL = ((0, 1), (-1, 0), (0, -1), (1, 0))


def _geometry_neighbours() -> np.ndarray:
    """[560, 4] cardinal neighbours in point space, -1 padded (no flags)."""
    out = np.full((NB_CELLS, 4), -1, dtype=np.int32)
    for c in range(NB_CELLS):
        x, y = cell_point(c)
        for k, (dx, dy) in enumerate(_CARDINAL):
            nb = POINT_OF.get((x + dx, y + dy))
            if nb is not None:
                out[c, k] = nb
    return out


GEOMETRY_NEIGHBOURS: np.ndarray = _geometry_neighbours()


def is_walkable(flags: np.ndarray) -> np.ndarray:
    return (np.asarray(flags) & 5) == 1


def sees_through(flags: np.ndarray) -> np.ndarray:
    return (np.asarray(flags) & 2) == 2


# --------------------------------------------------------------------------
# Map loading. data/maps is gitignored, so a linked worktree has no copy:
# search $DOFUS_MAPS_DIR, the tracked vendored arena pool
# (data/arena_pool: exactly POOL_IDS, so a clean checkout can build every
# pool arena), the canonical dir, the main checkout (two parents above a
# .worktrees/<id> worktree root), and the asset-cache map dump. Vendored
# sits after the env override but before every fallback: pool maps resolve
# deterministically from the checkout, and non-pool ids still fall through
# to the legacy dirs when absent from the vendored dir.
# --------------------------------------------------------------------------

ARENA_POOL_DIR: Path = (Path(__file__).resolve().parents[2]
                        / "data" / "arena_pool")


def _maps_dirs() -> List[Path]:
    dirs: List[Path] = []
    env_dir = os.environ.get("DOFUS_MAPS_DIR")
    if env_dir:
        dirs.append(Path(env_dir))
    dirs.append(ARENA_POOL_DIR)
    here = Path(__file__).resolve()
    network_root = here.parents[2]                       # .../dofus-network
    dirs.append(network_root / "data" / "maps")
    repo_root = network_root.parent                      # worktree or main root
    candidates = [repo_root]
    if repo_root.name.startswith("w") or repo_root.parent.name == ".worktrees":
        candidates.append(repo_root.parent.parent)       # main checkout
    for root in candidates:
        dirs.append(root / "dofus-network" / "data" / "maps")
        cache = root / "asset_cache" / "files"
        if cache.is_dir():
            dirs.extend(sorted(cache.glob("*/assets/*/maps")))
    seen, out = set(), []
    for d in dirs:
        if str(d) not in seen:
            seen.add(str(d))
            out.append(d)
    return out


def load_flags(map_id: int) -> np.ndarray:
    """560 int cell flags (``cells[].l``) for one map file."""
    for d in _maps_dirs():
        path = d / ("%d.json" % int(map_id))
        if path.is_file():
            cells = json.loads(path.read_text(encoding="utf-8")).get("cells") or []
            flags = [int(c.get("l", 0)) if isinstance(c, dict) else 0 for c in cells]
            flags = (flags + [0] * NB_CELLS)[:NB_CELLS]
            return np.asarray(flags, dtype=np.int32)
    raise FileNotFoundError("no map data for %d (searched %s)"
                            % (int(map_id),
                               ", ".join(str(d) for d in _maps_dirs())))


def main_component_mask(walkable: np.ndarray) -> np.ndarray:
    """Cells of the largest cardinal walkable component (BFS flood)."""
    walkable = np.asarray(walkable, dtype=bool)
    seen = np.zeros(NB_CELLS, dtype=bool)
    best: List[int] = []
    for s in range(NB_CELLS):
        if not walkable[s] or seen[s]:
            continue
        comp: List[int] = []
        stack = [s]
        seen[s] = True
        while stack:
            x = stack.pop()
            comp.append(x)
            for nb in GEOMETRY_NEIGHBOURS[x]:
                if nb >= 0 and walkable[nb] and not seen[nb]:
                    seen[nb] = True
                    stack.append(int(nb))
        if len(comp) > len(best):
            best = comp
    mask = np.zeros(NB_CELLS, dtype=bool)
    mask[best] = True
    return mask


def arena_stats(flags: np.ndarray) -> Dict[str, float]:
    walk = is_walkable(flags)
    main = int(main_component_mask(walk).sum())
    count = int(walk.sum())
    return {"walkable": count, "main_component": main,
            "main_fraction": (main / count) if count else 0.0}


def pool_qualifies(flags: np.ndarray) -> bool:
    st = arena_stats(flags)
    return (_WALKABLE_LO <= st["walkable"] <= _WALKABLE_HI
            and st["main_fraction"] >= _MAIN_COMPONENT_MIN)


# --------------------------------------------------------------------------
# BFS distance (vectorized frontier expansion over the walkable adjacency)
# --------------------------------------------------------------------------

def _load_grid_kernel():
    import ctypes
    lib_path = Path(__file__).with_name("_grid_kernel.so")
    if not lib_path.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
        lib.distance_matrix.argtypes = [
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int16),
        ]
        lib.distance_matrix.restype = None
        lib.los_matrix.argtypes = [
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.los_matrix.restype = None
        return lib
    except OSError:
        return None


_GRID_KERNEL = _load_grid_kernel()
_CONTENT_CACHE: Dict[Tuple[bytes, bool], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]] = {}


def _distance_matrix(walkable: np.ndarray,
                     neigh: np.ndarray) -> np.ndarray:
    if _GRID_KERNEL is not None and NB_CELLS <= 1024:
        import ctypes
        walk_u8 = np.ascontiguousarray(walkable, dtype=np.uint8)
        neigh_i32 = np.ascontiguousarray(neigh, dtype=np.int32)
        out = np.empty((NB_CELLS, NB_CELLS), dtype=np.int16)
        _GRID_KERNEL.distance_matrix(
            int(NB_CELLS),
            walk_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            neigh_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        )
        return out
    adj = np.zeros((NB_CELLS, NB_CELLS), dtype=bool)
    src = np.repeat(np.arange(NB_CELLS), 4)
    dst = neigh.ravel()
    ok = (dst >= 0) & walkable[src] & walkable[np.clip(dst, 0, NB_CELLS - 1)]
    adj[src[ok], dst[ok]] = True
    out = np.full((NB_CELLS, NB_CELLS), UNREACHABLE, dtype=np.int16)
    np.fill_diagonal(out, 0)
    for s in range(NB_CELLS):
        if not walkable[s]:
            continue
        visited = np.zeros(NB_CELLS, dtype=bool)
        visited[s] = True
        frontier = np.zeros(NB_CELLS, dtype=bool)
        frontier[s] = True
        dist = 1
        while True:
            nxt = adj[frontier].any(axis=0) & ~visited
            if not nxt.any():
                break
            out[s, nxt] = dist
            visited |= nxt
            frontier = nxt
            dist += 1
    return out


# --------------------------------------------------------------------------
# LoS. Vectorized port of battle_solver's numba getLine + CellMap.has_los
# (origin-exclusive; every appended point, including a crossed second cell,
# must see through; a==b always True). Diagonal pairs (|dx|==|dy|) take the
# solver's dedicated branch and are looped; everything else is simulated
# for all pairs simultaneously, step by step along the major axis, in the
# same float64 operation order as the kernel.
# --------------------------------------------------------------------------

def _lookup_cells(px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Point arrays -> cell ids, -1 off-lattice. px/py are int arrays."""
    ix, iy = px - _MIN_X, py - _MIN_Y
    inside = (ix >= 0) & (ix < POINT_W) & (iy >= 0) & (iy < POINT_H)
    cells = POINT_LOOKUP[np.clip(ix, 0, POINT_W - 1), np.clip(iy, 0, POINT_H - 1)]
    return np.where(inside, cells, -1)


def _los_matrix(sees: np.ndarray) -> np.ndarray:
    if _GRID_KERNEL is not None:
        import ctypes
        pts_i32 = np.ascontiguousarray(POINTS, dtype=np.int32)
        lut_i32 = np.ascontiguousarray(POINT_LOOKUP, dtype=np.int32)
        sees_u8 = np.ascontiguousarray(sees, dtype=np.uint8)
        out_u8 = np.empty((NB_CELLS, NB_CELLS), dtype=np.uint8)
        _GRID_KERNEL.los_matrix(
            int(NB_CELLS),
            pts_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(_MIN_X), int(_MIN_Y),
            int(POINT_W), int(POINT_H),
            lut_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            sees_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        return out_u8.astype(bool, copy=False)
    pts = POINTS.astype(np.float64)
    px = np.repeat(pts[:, 0], NB_CELLS).reshape(NB_CELLS, NB_CELLS)
    py = np.repeat(pts[:, 1], NB_CELLS).reshape(NB_CELLS, NB_CELLS)
    tx = np.repeat(pts[None, :, 0], NB_CELLS, axis=0)
    ty = np.repeat(pts[None, :, 1], NB_CELLS, axis=0)
    sx, sy = px + 0.5, py + 0.5
    cx, cy = tx + 0.5, ty + 0.5
    dx_total, dy_total = cx - sx, cy - sy
    sees_f = np.asarray(sees, dtype=bool)

    def blocked(cell_arr: np.ndarray) -> np.ndarray:
        cell = np.clip(cell_arr, 0, NB_CELLS - 1)
        return (cell_arr < 0) | (cell_arr >= NB_CELLS) | ~sees_f[cell]

    out = np.ones((NB_CELLS, NB_CELLS), dtype=bool)

    # Diagonal branch: |dx| == |dy| (includes a == b, steps 0).
    diag = np.abs(dx_total) == np.abs(dy_total)
    idx = np.argwhere(diag)
    for a, b in idx:
        if a == b:
            continue
        stepx = 1.0 if cx[a, b] > sx[a, b] else -1.0
        stepy = 1.0 if cy[a, b] > sy[a, b] else -1.0
        steps = int(abs(dx_total[a, b]))
        ox, oy = sx[a, b], sy[a, b]
        vis = True
        for _ in range(steps):
            cell = POINT_OF.get((int(math.floor(ox + stepx)),
                                 int(math.floor(oy + stepy))))
            if cell is None or not sees_f[cell]:
                vis = False
                break
            ox += stepx
            oy += stepy
        out[a, b] = vis

    rest = ~diag
    if rest.any():
        a_idx, b_idx = np.nonzero(rest)
        along_x = np.abs(dx_total[rest]) > np.abs(dy_total[rest])
        pos_x = sx[rest].copy()
        pos_y = sy[rest].copy()
        end_x, end_y = cx[rest].copy(), cy[rest].copy()
        steps = np.where(along_x, np.abs(end_x - pos_x),
                         np.abs(end_y - pos_y)).astype(np.int64)
        step_x = np.zeros_like(pos_x)
        step_y = np.zeros_like(pos_y)
        mx = along_x
        step_x[mx] = np.where(end_x[mx] >= pos_x[mx], 1.0, -1.0)
        step_y[mx] = np.where(end_y[mx] > pos_y[mx],
                              np.abs(end_y[mx] - pos_y[mx]) / steps[mx],
                              -np.abs(end_y[mx] - pos_y[mx]) / steps[mx])
        my = ~along_x
        step_y[my] = np.where(end_y[my] >= pos_y[my], 1.0, -1.0)
        step_x[my] = np.where(end_x[my] > pos_x[my],
                              np.abs(end_x[my] - pos_x[my]) / steps[my],
                              -np.abs(end_x[my] - pos_x[my]) / steps[my])
        vis = np.ones(pos_x.shape, dtype=bool)
        for k in range(int(steps.max(initial=0))):
            active = k < steps
            if not active.any():
                break
            pos_across = np.where(along_x, pos_y, pos_x)
            step_across = np.where(along_x, step_y, step_x)
            low = np.floor(1e4 * pos_across + 5e3 * step_across + 0.5) / 1e4
            high = np.floor(1e4 * pos_across + 1.5e4 * step_across + 0.5) / 1e4
            crossed = np.floor(pos_across + step_across).astype(np.int64)
            crossed_up = np.ceil(pos_across + step_across).astype(np.int64)
            same_floor = np.floor(low) == np.floor(high)
            same_ceil = (~same_floor) & (np.ceil(low) == np.ceil(high))
            cell1 = crossed.copy()
            cell2 = np.zeros_like(crossed)
            count2 = ~(same_floor | same_ceil)
            # Single-cell branches mirror the kernel's crossed_up fixups.
            fix1 = same_floor & (low == cell1) & (high < cell1)
            fix2 = same_floor & (high == cell1) & (low < cell1)
            cell1 = np.where(fix1 | fix2, crossed_up, cell1)
            fix3 = same_ceil & (low == cell1) & (high < cell1)
            fix4 = same_ceil & (high == cell1) & (low < cell1)
            cell1 = np.where(fix3 | fix4, crossed_up, cell1)
            cell2 = np.where(count2, np.floor(high).astype(np.int64), cell2)
            cell1v = np.where(count2, np.floor(low).astype(np.int64), cell1)
            x_next = np.floor(pos_x + step_x).astype(np.int64)
            y_next = np.floor(pos_y + step_y).astype(np.int64)
            p1x = np.where(along_x, x_next, cell1v)
            p1y = np.where(along_x, cell1v, y_next)
            p2x = np.where(along_x, x_next, cell2)
            p2y = np.where(along_x, cell2, y_next)
            blk = blocked(_lookup_cells(p1x, p1y))
            blk |= count2 & blocked(_lookup_cells(p2x, p2y))
            vis &= ~(active & blk)
            pos_x = np.where(active, pos_x + step_x, pos_x)
            pos_y = np.where(active, pos_y + step_y, pos_y)
        out[rest] = vis
    np.fill_diagonal(out, True)
    return out


def line_cells(a: int, b: int) -> Tuple[int, ...]:
    """Segment cells of the client's ``getLine`` from ``a`` to ``b``:
    origin-exclusive, target-inclusive, one entry per appended point
    (a crossed second cell appends a second entry), -1 for an off-lattice
    point. Scalar port of the same walk ``_los_matrix`` vectorizes and of
    battle_solver's ``line_points``; the env's batched dynamic-LoS check
    mirrors it step for step. ``a == b`` has an empty segment."""
    if a == b:
        return ()
    ax, ay = cell_point(int(a))
    bx, by = cell_point(int(b))
    sx, sy = ax + 0.5, ay + 0.5
    cx, cy = bx + 0.5, by + 0.5
    dx_total, dy_total = cx - sx, cy - sy
    pts: List[Tuple[int, int]] = []
    if abs(dx_total) == abs(dy_total):
        steps = int(abs(dx_total))
        stepx = 1.0 if cx > sx else -1.0
        stepy = 1.0 if cy > sy else -1.0
        ox, oy = sx, sy
        for _ in range(steps):
            pts.append((int(math.floor(ox + stepx)), int(math.floor(oy + stepy))))
            ox += stepx
            oy += stepy
        return tuple(POINT_OF.get(p, -1) for p in pts)
    along_x = abs(dx_total) > abs(dy_total)
    pos_x, pos_y = sx, sy
    if along_x:
        steps = int(abs(cx - pos_x))
        step_x = 1.0 if cx >= pos_x else -1.0
        step_y = (abs(pos_y - cy) / steps if cy > pos_y
                  else -abs(pos_y - cy) / steps)
    else:
        steps = int(abs(cy - pos_y))
        step_y = 1.0 if cy >= pos_y else -1.0
        step_x = (abs(pos_x - cx) / steps if cx > pos_x
                  else -abs(pos_x - cx) / steps)
    for _ in range(steps):
        pos_across = pos_y if along_x else pos_x
        step_across = step_y if along_x else step_x
        low = math.floor(1e4 * pos_across + 5e3 * step_across + 0.5) / 1e4
        high = math.floor(1e4 * pos_across + 1.5e4 * step_across + 0.5) / 1e4
        crossed = int(math.floor(pos_across + step_across))
        crossed_up = int(math.ceil(pos_across + step_across))
        cell1 = 0
        cell2 = 0
        count = 1
        if math.floor(low) == math.floor(high):
            cell1 = crossed
            if low == cell1 and high < cell1:
                cell1 = crossed_up
            if high == cell1 and low < cell1:
                cell1 = crossed_up
        elif math.ceil(low) == math.ceil(high):
            cell1 = crossed_up
            if low == cell1 and high < cell1:
                cell1 = crossed
            if high == cell1 and low < cell1:
                cell1 = crossed
        else:
            cell1 = int(math.floor(low))
            cell2 = int(math.floor(high))
            count = 2
        x_next = int(math.floor(pos_x + step_x))
        y_next = int(math.floor(pos_y + step_y))
        if along_x:
            pts.append((x_next, cell1))
            if count == 2:
                pts.append((x_next, cell2))
        else:
            pts.append((cell1, y_next))
            if count == 2:
                pts.append((cell2, y_next))
        pos_x += step_x
        pos_y += step_y
    return tuple(POINT_OF.get(p, -1) for p in pts)


@dataclass(frozen=True)
class Arena:
    map_id: int
    flags: np.ndarray
    walkable: np.ndarray
    sees: np.ndarray
    dist: np.ndarray                    # [560, 560] int16, 999 unreachable
    los: Optional[np.ndarray]           # [560, 560] bool, static terrain
    neigh: np.ndarray                   # [560, 4] walkable neighbours, -1 pad


def build_arena(map_id: int, flags: Optional[np.ndarray] = None,
                with_los: bool = True) -> Arena:
    flags = np.asarray(load_flags(map_id) if flags is None else flags,
                       dtype=np.int32)
    key = (flags.tobytes(), bool(with_los))
    cached = _CONTENT_CACHE.get(key)
    if cached is not None:
        walk, sees, neigh, dist, los = cached
        return Arena(map_id=int(map_id), flags=flags, walkable=walk, sees=sees,
                     dist=dist, los=los, neigh=neigh)
    walk = is_walkable(flags)
    sees = sees_through(flags)
    neigh = GEOMETRY_NEIGHBOURS.copy()
    bad = (neigh < 0) | ~walk[np.clip(neigh, 0, NB_CELLS - 1)]
    neigh = np.where(bad | ~walk[:, None], -1, neigh).astype(np.int32)
    dist = _distance_matrix(walk, neigh)
    los = _los_matrix(sees) if with_los else None
    _CONTENT_CACHE[key] = (walk, sees, neigh, dist, los)
    return Arena(map_id=int(map_id), flags=flags, walkable=walk, sees=sees,
                 dist=dist, los=los, neigh=neigh)


_CACHE: Dict[Tuple[int, bool], Arena] = {}


def get_arena(map_id: int, with_los: bool = True) -> Arena:
    """Lazily built, process-cached arena. with_los=False reuses a cached
    LoS arena when present and never downgrades it."""
    mid = int(map_id)
    if with_los and (mid, True) in _CACHE:
        return _CACHE[(mid, True)]
    if (mid, False) in _CACHE and not with_los:
        return _CACHE[(mid, False)]
    if (mid, True) in _CACHE:
        return _CACHE[(mid, True)]
    arena = build_arena(mid, with_los=with_los)
    _CACHE[(mid, with_los)] = arena
    return arena


def arena_pool() -> List[int]:
    return list(POOL_IDS)


def sample_spawn_cells(arena: Arena, count: int,
                       rng: np.random.Generator) -> np.ndarray:
    """`count` distinct walkable main-component cells, deterministic in rng."""
    main = main_component_mask(arena.walkable)
    cells = np.flatnonzero(main).astype(np.int32)
    if count > cells.size:
        raise ValueError("arena %d has %d main-component cells, need %d"
                         % (arena.map_id, cells.size, count))
    return rng.choice(cells, size=int(count), replace=False).astype(np.int32)
