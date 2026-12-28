"""Tests for the made-up webcam scenes."""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import regions_scenes as scenes  # noqa: E402
import regions_train as training  # noqa: E402


def test_scenes_are_reproducible_and_masks_match_the_frames(monkeypatch):
    monkeypatch.setattr(scenes, "FRAMES", 40)
    a, masks, camera = scenes.make_scene(3)
    b, _, _ = scenes.make_scene(3)
    assert np.array_equal(a, b) and a.shape == masks.shape == (40, 480, 480) and len(camera) == 40
    assert masks.any()
    out = training.shares(masks)
    assert out["on"].shape == (40, 721) and out["cells"].shape == (40, 48)
    assert np.allclose(out["cells"].mean(1), masks.mean((1, 2)), atol=1e-3)


def test_davis_clips_keep_the_objects_and_their_masks(tmp_path, monkeypatch):
    """A made-up folder laid out like DAVIS: a bright square moving right on a dark ground."""
    monkeypatch.setattr(scenes, "FRAMES", 12)
    for kind, name in (("JPEGImages", "a"), ("Annotations", "a")):
        (tmp_path / kind / "480p" / name).mkdir(parents=True)
    for i in range(6):
        picture = np.full((480, 854), 40, np.uint8)
        picture[150:300, 300 + 5 * i:450 + 5 * i] = 220
        Image.fromarray(picture).save(tmp_path / "JPEGImages" / "480p" / "a" / f"{i:05d}.jpg")
        Image.fromarray(np.uint8(picture > 100)).save(tmp_path / "Annotations" / "480p" / "a" / f"{i:05d}.png")
    frames, masks = scenes.davis_clip(tmp_path, "a", 0)
    assert frames.shape == masks.shape == (6, 480, 480)
    assert masks.sum((1, 2)).tolist() == [150 * 150] * 6
    assert frames[masks].min() > 150 > frames[~masks].max()
    assert scenes.davis_frame(tmp_path, "a", 9)[1].getbbox() == scenes.davis_frame(tmp_path, "a", 1)[1].getbbox()
    frames, masks, _ = scenes.make_scene(0, tmp_path, ["a"])
    assert frames.shape == (12, 480, 480) and masks.any()
