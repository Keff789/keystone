import numpy as np

from keystone_perception.clip_crops import (
    MOTION_MAX_FRAMES,
    find_motion_candidates,
    match_detector_box,
    sample_fps,
    split_jpegs,
    thin_indices,
)


def _blank_frames(count=8, width=320, height=180, value=40.0):
    return np.full((count, height, width), value, dtype=np.float32)


def _times(count, step=0.5):
    return [round(i * step, 2) for i in range(count)]


def test_sample_fps_covers_the_whole_clip():
    assert sample_fps(None) == 2.0
    assert sample_fps(5.0) == 2.0
    assert sample_fps(24.0) == 2.0
    for duration in (40.0, 60.0, 600.0):
        # The last sample lands at the end of the clip, however long it is.
        assert MOTION_MAX_FRAMES / sample_fps(duration) >= duration


def test_thin_indices_spreads_samples_over_long_unknown_clips():
    assert thin_indices(10) == list(range(10))
    thinned = thin_indices(1200)
    assert len(thinned) == MOTION_MAX_FRAMES
    assert thinned[0] == 0 and thinned[-1] == 1199


def test_split_jpegs_separates_concatenated_images():
    a = b"\xff\xd8aaa\xff\xd9"
    b = b"\xff\xd8bbb\xff\xd9"
    assert split_jpegs(a + b + a) == [a, b, a]
    assert split_jpegs(a) == [a]
    assert split_jpegs(b"") == []


def test_moving_blob_gets_views_spread_in_time():
    frames = _blank_frames(12)
    for i in range(12):
        x = 20 + i * 22
        frames[i, 90:115, x : x + 22] = 190.0

    cands = find_motion_candidates(frames, _times(12), max_crops=3)
    assert len(cands) == 3
    times = [c.timestamp_sec for c in cands]
    assert times == sorted(times) and times[-1] - times[0] >= 2.0
    assert [c.frame_index for c in cands] == [int(t / 0.5) for t in times]
    for cand in cands:
        assert 0.45 <= cand.box["y"] <= 0.65
        assert cand.box["w"] < 0.35 and cand.box["h"] < 0.35


def test_subject_only_in_second_sample_is_picked_from_that_sample():
    frames = _blank_frames(8)
    frames[1, 100:130, 150:180] = 200.0
    cands = find_motion_candidates(frames, _times(8), max_crops=1)
    assert len(cands) == 1
    assert cands[0].frame_index == 1


def test_concurrent_movers_each_get_a_crop():
    frames = _blank_frames(10)
    for i in range(10):
        frames[i, 30:60, 20 + i * 10 : 50 + i * 10] = 220.0  # strong mover
        frames[i, 130:146, 300 - i * 8 : 316 - i * 8] = 90.0  # weak small mover
    cands = find_motion_candidates(frames, _times(10), max_crops=2)
    assert len(cands) == 2
    assert len({c.track_id for c in cands}) == 2
    assert sorted(c.box["y"] > 0.5 for c in cands) == [False, True]


def test_corner_motion_is_kept_unless_excluded():
    frames = _blank_frames(8)
    for i in range(8):
        frames[i, 4:24, 10 + i * 8 : 30 + i * 8] = 200.0
    assert find_motion_candidates(frames, _times(8), max_crops=1)
    overlay = {"x": 0.0, "y": 0.0, "w": 0.4, "h": 0.2}
    assert find_motion_candidates(frames, _times(8), max_crops=1, exclude=[overlay]) == []


def test_lamp_flicker_ranks_below_a_moving_animal():
    frames = _blank_frames(8, value=30.0)
    for i in range(8):
        if i % 2 == 0:
            frames[i, 60:100, 10:50] = 254.0
        x = 180 + i * 12
        frames[i, 100:120, x : x + 20] = 170.0
    cands = find_motion_candidates(frames, _times(8), max_crops=1)
    assert len(cands) == 1
    assert cands[0].box["x"] > 0.45


def test_persistent_background_oscillation_ranks_below_transient_subject():
    frames = np.full((16, 180, 320), 60.0, dtype=np.float32)
    # Large wind-swaying patch oscillating throughout the whole clip.
    for i in range(16):
        frames[i, 30:70, 90:130] = 140.0 if (i % 3 == 0) else 60.0
    # Smaller transient subject crossing briefly at frame 8.
    frames[8, 120:136, 220:240] = 210.0

    candidates = find_motion_candidates(frames, _times(16), max_crops=1)
    assert len(candidates) == 1
    assert candidates[0].frame_index == 8
    assert candidates[0].box["x"] > 0.6
    assert candidates[0].box["y"] > 0.6


def test_too_few_samples_yield_no_candidates():
    frames = _blank_frames(2)
    frames[1, 100:130, 150:180] = 200.0
    assert find_motion_candidates(frames, _times(2), max_crops=2) == []


def test_match_detector_box_refines_subject_without_hijacking_huge_background_car():
    motion_box = {"x": 0.42, "y": 0.55, "w": 0.06, "h": 0.08}
    parked_car = {
        "kind": "vehicle",
        "label": "car",
        "confidence": 0.95,
        "x1": 0.20,
        "y1": 0.30,
        "x2": 0.85,
        "y2": 0.90,
    }
    # Tiny squirrel in front of a giant parked car must NOT get hijacked.
    assert match_detector_box([parked_car], motion_box, kind=None) is None

    # Properly sized overlapping animal detection refines the motion box.
    fox = {
        "kind": "animal",
        "label": "cat",
        "confidence": 0.72,
        "x1": 0.40,
        "y1": 0.52,
        "x2": 0.52,
        "y2": 0.66,
    }
    matched = match_detector_box([parked_car, fox], motion_box, kind=None)
    assert matched == {"x": 0.4, "y": 0.52, "w": 0.12, "h": 0.14}
