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


# How many frames to send: about one per this many seconds of video, within limits.
SECONDS_PER_FRAME = 2.8
MIN_FRAMES, MAX_FRAMES = 12, 36
CANDIDATES_PER_SECOND = 4
MAX_CANDIDATES = 900


@dataclass
class _Candidate:
    index: int
    sharpness: float
    structure: float
    desc: np.ndarray
    quality: float = 0.0


def _describe(img: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Sharpness, how much room structure is in view, and a small fingerprint for similarity."""
    h, w = img.shape[:2]
    scale = 320 / max(h, w)
    small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sharp = _sharpness(gray)
    # Edges spread over the frame mean walls, corners and furniture; a close-up of one
    # surface (a tabletop, a cushion) has few edges, or all of them in one patch.
    edges = cv2.Canny(gray, 60, 160) > 0
    cells = [c.mean() for row in np.array_split(edges, 4, axis=0) for c in np.array_split(row, 4, axis=1)]
    structure = float(np.mean(cells)) * (sum(c > 0.02 for c in cells) / 16)
    thumb = cv2.resize(gray, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    thumb -= thumb.mean()
    thumb /= np.linalg.norm(thumb) + 1e-6
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 6], [0, 180, 0, 256]).ravel()
    hist /= hist.sum() + 1e-6
    return sharp, structure, np.concatenate([thumb, np.sqrt(hist)])


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    """0 for the same view, about 1 for unrelated views."""
    n = 24 * 24
    shape = (1 - float(a[:n] @ b[:n])) / 2
    colour = 1 - float(np.clip(a[n:] @ b[n:], 0, 1))  # Hellinger affinity of the colour histograms
    return 0.5 * shape + 0.5 * min(colour * 2, 1.0)


def _ranks(values: list[float]) -> np.ndarray:
    order = np.argsort(np.argsort(values))
    return order / max(len(values) - 1, 1)


def target_frame_count(duration_s: float) -> int:
    return int(min(MAX_FRAMES, max(MIN_FRAMES, np.ceil(duration_s / SECONDS_PER_FRAME))))


def extract_keyframes(video_path: Path, count: int | None = None, max_side: int = 1280,
                      quality: int = 85) -> list[Frame]:
    """Pick frames that together show as much of the room as possible.

    Candidates are sampled a few times a second and scored on sharpness and on how
    much room structure they show. The video is split into equal stretches so the
    whole walk-through is covered; in each stretch the pick favours a good frame
    that shows something the earlier picks didn't. Near-duplicates (standing still)
    are then swapped for the most different frames left over.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open the video. Try MP4 or MOV.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, round(fps / CANDIDATES_PER_SECOND))
    if total > 0:
        step = max(step, int(np.ceil(total / MAX_CANDIDATES)))

    cands: list[_Candidate] = []
    i = 0
    while True:
        if not cap.grab():
            break
        if i % step == 0:
            ok, img = cap.retrieve()
            if ok and img is not None:
                sharp, structure, desc = _describe(img)
                cands.append(_Candidate(i, sharp, structure, desc))
        i += 1
    total = i
    if not cands:
        cap.release()
        raise ValueError("The video has no readable frames.")

    n = min(count or target_frame_count(total / fps), len(cands))
    sharp_r, struct_r = _ranks([c.sharpness for c in cands]), _ranks([c.structure for c in cands])
    for c, sr, tr in zip(cands, sharp_r, struct_r):
        c.quality = 0.55 * sr + 0.45 * tr
        if sr < 0.15:  # the blurriest frames lose to anything else in their stretch
            c.quality -= 1.0

    picked: list[_Candidate] = []
    for seg in range(n):
        lo, hi = seg * len(cands) // n, max((seg + 1) * len(cands) // n, seg * len(cands) // n + 1)
        best, best_score = None, -9.0
        for c in cands[lo:hi]:
            novelty = min((_distance(c.desc, p.desc) for p in picked), default=1.0)
            score = c.quality + 0.8 * min(novelty / 0.35, 1.0)
            if score > best_score:
                best, best_score = c, score
        picked.append(best)

    # Standing still gives near-identical picks: swap those for the most different leftovers.
    min_gap = max(1, len(cands) // (n * 3))
    for k in range(1, len(picked)):
        if _distance(picked[k].desc, picked[k - 1].desc) >= 0.10:
            continue
        others = [p for j, p in enumerate(picked) if j != k]
        taken = {p.index for p in picked}
        pool = [c for c in cands if c.index not in taken and c.quality > 0
                and all(abs(cands.index(c) - cands.index(p)) >= min_gap for p in others)]
        if not pool:
            continue
        repl = max(pool, key=lambda c: min(_distance(c.desc, p.desc) for p in others) + 0.3 * c.quality)
        if min(_distance(repl.desc, p.desc) for p in others) > 0.18:
            picked[k] = repl
    picked.sort(key=lambda c: c.index)

    out: list[Frame] = []
    for c in picked:
        cap.set(cv2.CAP_PROP_POS_FRAMES, c.index)
        ok, img = cap.read()
        if ok and img is not None:
            out.append(Frame(c.index, c.index / fps, c.sharpness, _encode(img, max_side, quality)))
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
