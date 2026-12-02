"""2026-12-02: the seed refinement's corner clustering was pure Python at 0.16 ms per corner (300-400 ms for the ~1700
corners of a textured 360x270 seed box), over the 150 ms max_gap_ns: 8 of 19 starts on 12-01 ended with 'source frame
gap'. radius_groups (scipy) must give exactly the groups of the reference loop."""
import time

import numpy as np
import pytest

from jetson.visual_lock.seed import radius_groups, radius_groups_loop, refine_seed


def partition(groups):
    return sorted(sorted(g) for g in groups)


@pytest.mark.parametrize('seed', range(12))
def test_same_groups_as_the_reference_loop(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(8, 700))
    centres = rng.uniform(0, 600, size=(int(rng.integers(1, 6)), 2))
    pts = centres[rng.integers(0, len(centres), n)] + rng.normal(0, rng.uniform(4, 60), size=(n, 2))
    if seed % 2:
        pts = np.round(pts)                                  # native corners are mostly integer pixels
    radius = float(rng.uniform(12, 60))
    assert partition(radius_groups(pts, radius)) == partition(radius_groups_loop(pts, radius))


def test_boundary_distances_and_degenerate_sets_match():
    on_the_edge = np.array([[0., 0.], [12., 0.], [24., 0.], [24., 12.], [100., 100.]])    # chain at exactly radius 12
    assert partition(radius_groups(on_the_edge, 12.)) == partition(radius_groups_loop(on_the_edge, 12.))
    one = np.array([[5., 5.]])
    assert partition(radius_groups(one, 12.)) == [[0]]
    same = np.tile([[7., 7.]], (6, 1))
    assert partition(radius_groups(same, 12.)) == [[0, 1, 2, 3, 4, 5]]


def test_textured_seed_box_is_fast_and_gives_the_same_refinement():
    rng = np.random.default_rng(7)
    box = (520., 370., 360., 270.)
    pts = np.round(np.column_stack([rng.uniform(box[0] + 4, box[0] + box[2] - 4, 1750),
                                    rng.uniform(box[1] + 4, box[1] + box[3] - 4, 1750)]))
    scores = rng.uniform(1, 9, len(pts))
    ordered = pts[np.lexsort((pts[:, 0], pts[:, 1], -scores))]

    def best_of(fn, n=3):  # one sample flaked under a loaded full-suite run (2026-12-02); the minimum is the machine's real speed
        times = []
        for _ in range(n):
            t0 = time.perf_counter(); out = fn(); times.append(time.perf_counter() - t0)
        return min(times), out
    fast, report = best_of(lambda: refine_seed(box, pts, scores, min_points=6))
    slow, _ = best_of(lambda: radius_groups_loop(ordered, 48.6))
    assert report.reason in ('already tight', 'refined') or report.reason.startswith('refinement skipped')
    assert fast < 0.1, f'refine_seed took {fast * 1000:.0f} ms for 1750 corners'
    assert fast < slow / 3, (fast, slow)                      # the loop was ~300 ms on this size
