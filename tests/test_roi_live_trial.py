import random

from tools.roi_live_trial import OPERATOR_BOX, inside, operator_box


def test_operator_box_is_jittered_around_the_target_and_kept_in_frame():
    rng = random.Random(1)
    truth = [.5, .5, 20 / 1280, 10 / 720]
    for _ in range(50):
        x, y, w, h = operator_box(truth, 1280, 720, rng, 8)
        assert (w, h) == OPERATOR_BOX
        assert abs(x + w / 2 - 650) <= 8.5 and abs(y + h / 2 - 365) <= 8.5
    x, y, w, h = operator_box([0., 0., .01, .01], 1280, 720, rng, 8)
    assert (x, y) == (0, 0)
    x, y, w, h = operator_box([.99, .99, .01, .01], 1280, 720, rng, 8)
    assert (x + w, y + h) == (1280, 720)


def test_targets_at_the_frame_edge_are_not_seeded():
    assert inside([.5, .5, .02, .02], 1280, 720)
    assert not inside([.0, .5, .02, .02], 1280, 720)
    assert not inside([.5, .99, .005, .01], 1280, 720)
