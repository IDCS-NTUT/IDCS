"""Seed-only geometry from native Harris evidence; no image/truth heuristics."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SeedRefinement:
    operator_box: tuple
    refined_box: tuple | None
    reason: str
    corners: list
    scores: list
    refine_ms: float | None = None  # wall time of refine_seed (diagnostics: 0.16 ms/corner before 2026-12-02)


def refine_seed(box, corners, scores, *, min_points=8):
    """Optionally pad one clearly dominant support; ambiguity keeps the seed.

    Only isolated outliers may be trimmed; a second cluster skips refinement.
    Only insufficient operator-box texture refuses a seed.
    No centre preference: a target may touch any box edge.
    Only clearly loose axes (support <=65%) tighten, preserving tight seeds.
    """
    box = tuple(float(v) for v in box)
    p, s = np.asarray(corners, dtype=float), np.asarray(scores, dtype=float)
    if (len(box) != 4 or not np.isfinite(box).all() or min(box[2:]) < 12
            or min(box[:2]) < 0):
        raise ValueError("invalid operator box")
    if p.size == 0: p = p.reshape(0, 2)
    if p.ndim != 2 or p.shape[1] != 2 or s.shape != (len(p),) or len(p) > 20000:
        raise ValueError("invalid seed evidence")
    valid = (np.isfinite(p).all(axis=1) & np.isfinite(s) & (s > 0)
             & (p[:, 0] >= box[0]+3) & (p[:, 0] < box[0]+box[2]-3)
             & (p[:, 1] >= box[1]+3) & (p[:, 1] < box[1]+box[3]-3))
    p, s = p[valid], s[valid]
    order = np.lexsort((p[:, 0], p[:, 1], -s))
    p, s = p[order], s[order]
    def result(refined, reason):
        return SeedRefinement(box, refined, reason, p.tolist(), s.tolist())
    if len(p) < min_points:
        return result(None, "seed lacks texture")
    def skip(reason):
        return result(box, "refinement skipped: "+reason)
    radius = max(12., min(box[2:])*.18)
    groups = radius_groups(p, radius)
    groups.sort(key=lambda g: (-len(g), min(g)))
    main = groups[0]
    if len(main) < min_points or len(main) < .75*len(p):
        return skip("weak or divided support")
    if len(groups) > 1 and len(groups[1]) >= 2:
        return skip("competing textured regions")
    support = p[main]
    extent = np.ptp(support, axis=0)
    if np.any(extent < 6):
        return skip("support is too compact")
    refined = list(box)
    for axis in (0, 1):
        if extent[axis] > .65*box[axis+2]: continue
        margin = min(12., max(4., .15*extent[axis]))
        low = max(box[axis], float(support[:, axis].min())-margin)
        high = min(box[axis]+box[axis+2], float(support[:, axis].max())+margin)
        size = max(12., high-low)
        low = max(box[axis], min(low, box[axis]+box[axis+2]-size))
        refined[axis], refined[axis+2] = low, size
    refined = tuple(refined)
    interior = inside_seed(refined, p)
    if not interior[main].all():
        return skip("shrinking would clip dominant support")
    if seed_feature_count(p[interior]) < min_points:
        return skip("too few points after shrinking")
    return result(refined, "refined" if refined != box else "already tight")


def radius_groups(p, radius):
    """Connected groups (lists of indices) of the graph joining points no further apart than `radius`.

    scipy KD-tree + connected_components: ~5 ms for the ~1700 corners of a textured seed box. The pure-Python
    spatial-hash traversal (radius_groups_loop) cost 0.16 ms per corner: 300-400 ms seeds on textured scenes,
    which overran max_gap_ns (150 ms) and ended 8 of 19 starts with 'source frame gap' (bench 2026-12-01).
    Falls back to the loop when scipy is unavailable."""
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import cKDTree
    except ImportError:
        return radius_groups_loop(p, radius)
    n = len(p)
    pairs = cKDTree(p).query_pairs(radius, output_type='ndarray')
    graph = coo_matrix((np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    count, labels = connected_components(graph, directed=False)
    order = np.argsort(labels, kind='stable')
    cuts = np.flatnonzero(np.diff(labels[order])) + 1
    return [part.tolist() for part in np.split(order, cuts)]


def radius_groups_loop(p, radius):
    """Reference implementation (spatial hash + traversal); deterministic. Same groups as radius_groups."""
    cells = {}
    for i, point in enumerate(p):
        cell = tuple(np.floor(point/radius).astype(int))
        cells.setdefault(cell, []).append(i)
    unseen = set(range(len(p)))
    groups = []
    while unseen:
        first = min(unseen)
        unseen.remove(first)
        group, queue = [], [first]
        while queue:
            i = queue.pop()
            group.append(i)
            cx, cy = np.floor(p[i]/radius).astype(int)
            for x in range(cx-1, cx+2):
                for y in range(cy-1, cy+2):
                    for j in cells.get((x, y), ()):
                        if j in unseen and np.linalg.norm(p[i]-p[j]) <= radius:
                            unseen.remove(j)
                            queue.append(j)
        groups.append(group)
    return groups


def inside_seed(box, corners):
    """The native feature filter, including its strict upper 3px boundary."""
    x, y, w, h = box
    return ((corners[:, 0] >= x+3) & (corners[:, 0] < x+w-3)
            & (corners[:, 1] >= y+3) & (corners[:, 1] < y+h-3))


def seed_feature_count(corners):
    """Native score-ordered 4px suppression and 64-point cap (already sorted)."""
    selected = []
    for point in corners:
        if all(np.linalg.norm(point-other) >= 4 for other in selected):
            selected.append(point)
            if len(selected) == 64: break
    return len(selected)


class SeedDiagnostics:
    """Fixed 64-slot seed-only ring; never prunes unrelated artifacts."""
    def __init__(self, output):
        self.output = Path(output)/"seeds"
        self.sequence = 0
        self.max_writes = None

    def write(self, report, gray, frame, decision):
        if self.max_writes is not None and self.sequence >= self.max_writes:
            return
        self.output.mkdir(parents=True, exist_ok=True)
        slot = self.output/f"seed-{self.sequence % 64:02d}"
        self.sequence += 1
        h, w = gray.shape
        slot.with_suffix(".pgm").write_bytes(f"P5\n{w} {h}\n255\n".encode()+gray.tobytes())
        data = dict(sequence=self.sequence, **asdict(report), frame=frame.model_dump(mode="json"),
                    decision=asdict(decision),
                    crop_origin=[int(np.float32(v)) for v in report.operator_box[:2]])
        slot.with_suffix(".json").write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
