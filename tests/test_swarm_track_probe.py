import json

from tools.swarm_track_probe import analyze, match


def test_match_pairs_nearest_within_box_scale():
    truth = [[0.5, 0.5, 0.02, 0.03], [0.1, 0.1, 0.02, 0.03]]
    tracks = [dict(box=[0.101, 0.1, 0.02, 0.03]), dict(box=[0.505, 0.5, 0.02, 0.03]), dict(box=[0.9, 0.9, 0.02, 0.03])]
    assert match(truth, tracks) == {0: 1, 1: 0}


def test_gate_sweep_counts_bridged_misses_and_ghosts(tmp_path):
    drone = [0.5, 0.5, 0.02, 0.03]
    rows = [
        dict(selected=1, truth_boxes=[drone], tracks=[dict(id=1, box=drone, missed=0, conf=0.9)]),
        dict(selected=1, truth_boxes=[drone], tracks=[dict(id=1, box=drone, missed=3, conf=0.25),
                                                      dict(id=9, box=[0.1, 0.1, 0.02, 0.03], missed=5, conf=0.35)]),
        dict(selected=None, truth_boxes=[drone], tracks=[]),
    ]
    path = tmp_path / "rec.json"
    path.write_text(json.dumps(dict(rows=rows, activity=[(0.0, "tracking"), (0.1, "coasting")])))
    out = analyze(path, gates=((0.2, 51), (0.3, 51)))
    assert (out["drone_frames"], out["detected"], out["yolo_missed"]) == (3, 1, 2)
    low, high = out["gates"]
    assert (low["bridged"], low["coasting_published"], low["ghosts"]) == (1, 2, 1)
    assert (high["bridged"], high["coasting_published"], high["ghosts"]) == (0, 1, 1)
    assert out["selection"]["selected_coasting"] == 1
    assert out["selection"]["mount_activity"] == {"tracking": 1, "coasting": 1}
