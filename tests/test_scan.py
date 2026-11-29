import json
from types import SimpleNamespace

import cv2
import numpy as np

from roomfit import store
from roomfit.scan import reconstruct
from roomfit.scan.frames import extract_keyframes
from roomfit.scan.pipeline import run_scan

SCAN_JSON = {
    "room_name": "Bedroom", "width_cm": 340, "depth_cm": 410, "height_cm": 255,
    "scale_reasoning": "Door 82 cm wide; queen bed 152 x 203.", "uncertainty_cm": 12,
    "openings": [
        {"kind": "door", "wall": "south", "offset_cm": 15, "width_cm": 82, "height_cm": 205, "sill_cm": 0, "label": ""},
        {"kind": "window", "wall": "north", "offset_cm": 110, "width_cm": 120, "height_cm": 130, "sill_cm": 85,
         "label": ""},
    ],
    "objects": [
        {"name": "Bed", "category": "bed", "x_cm": 94, "y_cm": 207, "size_x_cm": 152, "size_y_cm": 203,
         "height_cm": 60, "facing": "south", "movable": True, "confidence": 0.8},
        {"name": "Desk", "category": "desk", "x_cm": 330, "y_cm": 100, "size_x_cm": 60, "size_y_cm": 120,
         "height_cm": 75, "facing": "west", "movable": True, "confidence": 0.7},
        {"name": "Rug", "category": "rug", "x_cm": 50, "y_cm": 50, "size_x_cm": 200, "size_y_cm": 150,
         "height_cm": 1, "facing": "none", "movable": True, "confidence": 0.9},
        {"name": "Radiator", "category": "radiator", "x_cm": 0, "y_cm": 150, "size_x_cm": 12, "size_y_cm": 90,
         "height_cm": 60, "facing": "east", "movable": True, "confidence": 0.9},
    ],
    "coverage_gaps": "North-east corner only seen briefly.", "notes": "",
}


def _video(path, frames=60):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    rng = np.random.default_rng(0)
    for i in range(frames):
        img = np.full((240, 320, 3), 200, np.uint8)
        cv2.rectangle(img, (10 + i * 3, 50), (110 + i * 3, 190), (40, 80, 160), -1)
        if i % 7 == 0:
            img = cv2.GaussianBlur(img, (21, 21), 0)  # some blurry frames to skip
        img = cv2.add(img, rng.integers(0, 10, img.shape, dtype=np.uint8))
        w.write(img)
    w.release()


def test_extract_keyframes(tmp_path):
    p = tmp_path / "room.mp4"
    _video(p)
    frames = extract_keyframes(p, count=8)
    assert len(frames) == 8
    assert all(f.jpeg[:2] == b"\xff\xd8" for f in frames)
    assert [f.index for f in frames] == sorted(f.index for f in frames)


def test_room_from_scan_sanitizes():
    room = reconstruct.room_from_scan(SCAN_JSON)
    names = [o.name for o in room.objects]
    assert "Rug" not in names  # rugs don't block placement
    desk = room.find("desk")
    assert desk.rect.inside(room.bounds)  # it hung through the east wall, so it's clamped
    assert room.find("radiator").movable is False  # radiators never move
    assert room.uncertainty_cm == 12


def test_run_scan_end_to_end_with_stubbed_model(tmp_path, monkeypatch):
    p = tmp_path / "room.mp4"
    _video(p)
    captured = {}

    def fake_create(*a, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(stop_reason="end_turn",
                               content=[SimpleNamespace(type="text", text=json.dumps(SCAN_JSON))])

    monkeypatch.setattr(reconstruct, "create_message", fake_create)
    room_id = run_scan("job_test", [p], hint="the room is 340 cm wide", chat_key="web-abc")
    assert room_id is not None
    assert store.load_job("job_test")["state"] == "done"
    assert store.load_chat("web-abc")["room_id"] == room_id
    content = captured["messages"][0]["content"]
    assert sum(1 for c in content if c["type"] == "image") >= 8
    assert "340 cm wide" in content[-1]["text"]
    assert captured["output_config"]["format"]["type"] == "json_schema"


def test_multi_room_video_is_flagged_not_merged(tmp_path, monkeypatch):
    p = tmp_path / "flat.mp4"
    _video(p)
    data = dict(SCAN_JSON, single_room=False, other_spaces="a hallway and a kitchen")
    monkeypatch.setattr(reconstruct, "create_message", lambda *a, **kw: SimpleNamespace(
        stop_reason="end_turn", content=[SimpleNamespace(type="text", text=json.dumps(data))]))
    room_id = run_scan("job_flat", [p])
    job = store.load_job("job_flat")
    assert room_id and job["state"] == "done"
    assert "more than one space" in job["warning"] and "kitchen" in job["warning"]
    assert "scan each room separately" in store.load_room(room_id).notes
