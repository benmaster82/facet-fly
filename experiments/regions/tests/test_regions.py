"""Tests for the region selectors. The made-up network of test_fly is enough, except for the mapping on the real one."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[3] / "tests")]
import regions  # noqa: E402  (first: it adds the root to the path)
import fly  # noqa: E402
import regions_benchmark as bench  # noqa: E402
from test_fly import network  # noqa: E402,F401

CONFIG = regions.Config()


def test_the_grid_is_in_the_original_frame():
    r = regions.grid(CONFIG, 720, 1280)
    assert len(r) == 48 and r[0].tolist() == [280, 0, 370, 120] and r[-1].tolist() == [910, 600, 1000, 720]
    r = regions.grid(regions.Config(7, 5), 480, 640)                   # 480 / 7 is not whole: no gap, no overlap
    assert ((r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])).sum() == 480 * 480


def test_ties_go_to_the_first_cells_and_blind_cells_are_never_chosen():
    assert np.flatnonzero(regions.top_cells(np.zeros(48), 6)).tolist() == [0, 1, 2, 3, 4, 5]
    scores = np.array([np.nan, 0.0, 2.0, 2.0, 1.0])
    assert np.flatnonzero(regions.top_cells(scores, 2)).tolist() == [2, 3]
    assert np.flatnonzero(regions.top_cells(scores, 5)).tolist() == [1, 2, 3, 4]


def test_columns_fall_in_the_cell_they_see():
    """Light one cell of the picture: the ommatidia that see it are the ones mapped to it."""
    cells = regions.column_cells(CONFIG)
    assert np.flatnonzero(np.bincount(cells, minlength=48) == 0).tolist() == [0, 7, 40, 47]
    x, y = regions.edges(fly.SIZE, 8), regions.edges(fly.SIZE, 6)
    for k in set(cells):
        canvas = np.zeros((1, fly.SIZE, fly.SIZE), np.float32)
        canvas[0, y[k // 8]:y[k // 8 + 1], x[k % 8]:x[k % 8 + 1]] = 1
        light = fly.receptor_inputs(canvas)[0]
        assert light[cells == k].min() > 0.2 and light[cells != k].max() < 0.55


@pytest.mark.parametrize("shift", [-7.4, 0.0, 2.5, 20.0])
def test_the_camera_shift_is_found_and_undone(shift):
    wide = 120 + 30 * bench.texture(np.random.default_rng(1), 480, 600)
    x = np.arange(480) + 60.0
    before, now = (np.stack([np.interp(p, np.arange(600), line) for line in wide]) for p in (x, x - shift))
    assert regions.horizontal_shift(before, now) == pytest.approx(shift, abs=0.15)
    classic = regions.Classic(CONFIG)
    classic.update(before.astype(np.uint8))
    assert classic.update(now.astype(np.uint8)).scores.max() < 1.5


@pytest.mark.parametrize("motion", [(0, 0, 0), (6.3, -4.2, 0.012), (-20.0, 3.0, -0.02)])
def test_shift_and_roll_are_found_and_undone(motion):
    big = 120 + 30 * bench.texture(np.random.default_rng(1), 600, 600)
    middle = slice(60, 540)
    x = np.arange(480) - 239.5
    y = x[:, None]
    c, s = np.cos(motion[2]), np.sin(motion[2])
    now = bench.map_coordinates(big, [s * x + c * y + motion[1] + 299.5, c * x - s * y + motion[0] + 299.5], order=1)
    before = big[middle, middle].copy()
    now[200:264, 200:264] = 20                                      # an object that does not follow the camera
    found = regions.rigid_motion(before, now)
    assert found[:2] == pytest.approx(motion[:2], abs=0.1) and found[2] == pytest.approx(motion[2], abs=0.0004)
    moved, valid = regions.carry(before.astype(np.float32), found)
    valid = valid.copy()
    valid[200:264, 200:264] = False
    assert np.abs(moved - now)[valid].mean() < 1


def test_a_flat_picture_has_no_motion():
    assert regions.rigid_motion(np.full((480, 480), 128.0), np.full((480, 480), 128.0)) == (0, 0, 0)


@pytest.mark.parametrize("scene", ["shake_camera", "rotation_camera"])
def test_every_selector_gets_the_same_estimate_and_it_is_right(scene):
    frames, truth = bench.make_clip(scene, 1003)
    config = regions.Config(camera="rigid")
    classic, control = regions.Classic(config), regions.PairEye(config)
    for i, frame in enumerate(frames[:20]):
        classic.update(frame)
        control.update(frame)
        if i:
            for motion in (classic.motion, control.predicted.motion):
                assert bench.motion_error(motion, truth, i) < 0.4


@pytest.mark.parametrize("camera", ["shift", "rigid", "auto"])
@pytest.mark.parametrize("mode", [m for m in regions.SELECTORS if m != "pair_d1"])        # it needs d1: test_regions_track
def test_only_the_past_counts(mode, camera, network, monkeypatch):          # noqa: F811
    monkeypatch.setattr(fly.Network.__init__, "__defaults__", (network,))
    frames = np.random.default_rng(0).integers(0, 255, (8, 480, 480), np.uint8)
    other = frames.copy()
    other[5:] = 0
    runs = []
    for clip in (frames, other):
        selector = regions.SELECTORS[mode](regions.Config(camera=camera))
        runs.append([selector.update(f) for f in clip])
    for a, b in list(zip(*runs))[:5]:
        assert np.array_equal(a.scores, b.scores, equal_nan=True) and a.selected.sum() == 6
    assert not np.array_equal(runs[0][5].scores, runs[1][5].scores, equal_nan=True)


def test_the_camera_only_view_follows_the_camera_and_forgets_the_object(monkeypatch):
    monkeypatch.setitem(bench.CLIP, "noise", 0)
    with_object, truth = bench.make_clip("both", 3)
    empty, _ = bench.make_clip("camera", 3)
    predicted = regions.CameraOnly()
    views = [predicted.update(f) for f in with_object]
    left, top, right, bottom = truth["boxes"][60]
    error = lambda a: np.abs(a[top:bottom, left:right].astype(int) - empty[60][top:bottom, left:right]).mean()  # noqa: E731
    assert error(views[60]) < 0.4 * error(with_object[60])            # where the object is now: background again
    far = np.ones((480, 480), bool)
    far[max(top - 150, 0):bottom + 150, max(left - 150, 0):right + 150] = False
    assert np.abs(views[60].astype(int) - empty[60])[far].mean() < 5


def test_two_flies_agree_when_nothing_moves(network, monkeypatch):   # noqa: F811
    monkeypatch.setattr(fly.Network.__init__, "__defaults__", (network,))
    frame = np.random.default_rng(0).integers(0, 255, (480, 480), np.uint8)
    pair = regions.Pair(CONFIG)
    assert np.nanmax(np.abs([pair.update(frame).scores for _ in range(5)])) < 1e-4


def test_clips_are_reproducible_and_boxes_hold_the_object():
    a, truth = bench.make_clip("both", 3)
    b, _ = bench.make_clip("both", 3)
    still, same = bench.make_clip("object", 3)
    assert np.array_equal(a, b) and truth["boxes"] == same["boxes"] and not any(same["camera_x"])
    left, top, right, bottom = truth["boxes"][40]
    inside = np.abs(a[40].astype(int) - still[40])[top:bottom, left:right]
    assert inside.max() < 15 and np.abs(a[40].astype(int) - still[40]).max() > 50     # only the background differs
    assert bench.make_clip("camera", 3)[1]["boxes"] is None


@pytest.mark.parametrize("scene", ["shake", "rotation", "parallax"])
def test_the_harder_cameras_only_change_the_background(scene, monkeypatch):
    monkeypatch.setitem(bench.CLIP, "noise", 0)
    plain, before = bench.make_clip("both", 3)
    clip, truth = bench.make_clip(scene, 3)
    alone, empty = bench.make_clip(scene + "_camera", 3)
    assert truth["boxes"] == before["boxes"] and truth["camera_x"] == before["camera_x"] and empty["boxes"] is None
    left, top, right, bottom = truth["boxes"][40]
    assert np.array_equal(clip[40, top:bottom, left:right], plain[40, top:bottom, left:right])
    outside = np.ones((480, 480), bool)
    outside[top:bottom, left:right] = False
    assert np.array_equal(clip[40][outside], alone[40][outside])
    assert np.abs(clip[40].astype(int) - plain[40])[outside].mean() > 2


def test_without_the_extra_motion_the_harder_camera_is_the_pan(monkeypatch):
    monkeypatch.setitem(bench.CLIP, "noise", 0)
    monkeypatch.setattr(bench, "SHAKE_PX", 0.0)
    a, b = bench.make_clip("shake", 3)[0], bench.make_clip("both", 3)[0]
    assert np.abs(a.astype(int) - b).max() <= 1


def test_the_contrast_reaches_the_processes(monkeypatch):
    monkeypatch.setitem(bench.CLIP, "contrast", 0)
    with bench.Pool(1, bench.set_clip, (bench.CLIP,)) as pool:
        frames, truth = pool.apply(bench.make_clip, ("object", 3))
    left, top, right, bottom = truth["boxes"][0]
    assert truth["clip"]["contrast"] == 0 and frames[0][top:bottom, left:right].mean() == pytest.approx(120, abs=1)


def test_coverage():
    r = regions.grid(CONFIG, 480, 480)
    assert bench.covered(r, [30, 0, 90, 80]).tolist()[:3] == [0.5, 0.5, 0.0]


@pytest.mark.skipif(not fly.NETWORK.exists(), reason="needs models/flyvis.npz")
def test_the_real_network_answers_where_something_moves():
    config = regions.Config(4, 3, 2)
    probed = [bench.probe_cell((config, k)) for k in range(12)]
    assert all(a == b for a, b in probed)


def test_a_large_object_does_not_pass_for_the_camera():
    """Two fifths of a still picture are covered by something that moves 12 pixels. Over half, nobody could tell."""
    rng = np.random.default_rng(0)
    wall, thing = (120 + 30 * bench.texture(rng, 480, 520) for _ in range(2))
    before, now = wall[:, :480].copy(), wall[:, :480].copy()
    before[90:390, 90:390], now[90:390, 102:402] = thing[90:390, 90:390], thing[90:390, 90:390]
    assert regions.camera_motion(before, now, "auto") == (0, 0, 0)
    pan = regions.camera_motion(wall[:, 20:500], wall[:, 10:490], "auto")
    assert pan[0] == pytest.approx(-10, abs=0.1)
