"""Pick sharp, well-spread keyframes from a phone video of a room."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".bmp"}


@dataclass
class Frame:
    index: int
    t_sec: float
    sharpness: float
    jpeg: bytes


def _sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _encode(img: np.ndarray, max_side: int, quality: int) -> bytes:
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("could not encode frame")
    return buf.tobytes()


def extract_keyframes(video_path: Path, count: int = 16, max_side: int = 1280, quality: int = 82) -> list[Frame]:
    """Split the video into ``count`` equal segments and take the sharpest frame in each.

    Equal segments keep coverage of the whole walk-around, and choosing the
    sharpest frame avoids motion blur from panning.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open the video. Try MP4 or MOV.")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    if total <= 0:
        # Some containers don't report a frame count, so read everything once.
        frames = []
        while True:
            ok, img = cap.read()
            if not ok:
                break
            frames.append(img)
        cap.release()
        total = len(frames)
        if total == 0:
            raise ValueError("The video has no readable frames.")
        get = lambda i: frames[i]  # noqa: E731
    else:
        def get(i: int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, img = cap.read()
            return img if ok else None

    count = max(1, min(count, total))
    per_segment = 4  # candidates examined per segment
    out: list[Frame] = []
    for seg in range(count):
        start = int(seg * total / count)
        end = max(int((seg + 1) * total / count), start + 1)
        best: tuple[float, int, np.ndarray] | None = None
        for k in range(per_segment):
            idx = min(start + int(k * (end - start) / per_segment), total - 1)
            img = get(idx)
            if img is None:
                continue
            small = cv2.resize(img, (320, int(320 * img.shape[0] / img.shape[1])))
            s = _sharpness(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
            if best is None or s > best[0]:
                best = (s, idx, img)
        if best is not None:
            s, idx, img = best
            out.append(Frame(idx, idx / fps, s, _encode(img, max_side, quality)))
    if isinstance(cap, cv2.VideoCapture):
        cap.release()
    if not out:
        raise ValueError("Could not read any frames from the video.")
    return out


def load_images(paths: list[Path], max_side: int = 1280, quality: int = 82) -> list[Frame]:
    """Use photos instead of a video, for people who would rather take pictures."""
    out = []
    for i, p in enumerate(paths):
        img = cv2.imread(str(p))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        out.append(Frame(i, 0.0, _sharpness(gray), _encode(img, max_side, quality)))
    if not out:
        raise ValueError("None of the images could be read.")
    return out
