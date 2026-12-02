"""
Grid reader: the aimed line is read although the page has handwriting, punched holes,
specks, dim light, or is coloured (embossed dots in the paper's own colour).
Data: a real photo of a hand-embossed sheet with a scribbled-over word.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from brailce.vision.obr_engine import OBREngine  # noqa: E402

PHOTO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "real_embossed_scribbles.jpg")
# word: centre of its line in the photo
LINES = {
    "ANAK": (571, 144), "APOY": (573, 339), "AKLOY": (591, 523),  # BAHAY (573, 879) is crossed out by pen
    "BATA": (539, 1054), "BABAE": (563, 1218), "BASO": (531, 1394), "BUKID": (551, 1553),
}


@pytest.fixture()
def engine(monkeypatch) -> OBREngine:
    monkeypatch.setattr(OBREngine, "_save_scan_history", staticmethod(lambda *a, **k: None))
    monkeypatch.delenv("BRAILCE_SCAN_ALL_LINES", raising=False)
    return OBREngine()


def _aim(word: str) -> np.ndarray:
    photo = cv2.imread(PHOTO)
    cx, cy = LINES[word]
    m = np.float32([[1, 0, 320 - cx], [0, 1, 240 - cy]])
    return cv2.warpAffine(photo, m, (640, 480), borderMode=cv2.BORDER_REPLICATE)


@pytest.mark.parametrize("word", list(LINES))
def test_reads_each_line_of_the_messy_page(engine, word):
    res = engine.scan_frame(_aim(word))
    assert res["text"] == word
    assert all(c["kind"] == "char" for c in res["cells"])


@pytest.mark.parametrize("word", ["ANAK", "BATA", "BASO"])
def test_added_specks_and_pen_lines_are_ignored(engine, word):
    frame = _aim(word)
    rng = np.random.RandomState(7)
    for _ in range(30):
        cv2.circle(frame, (int(rng.randint(640)), int(rng.randint(480))), int(rng.randint(1, 4)), (60, 60, 65), -1, cv2.LINE_AA)
    for y in (160, 320):
        pts = np.array([[x, y + rng.randint(-25, 25)] for x in range(80, 580, 25)], np.int32)
        cv2.polylines(frame, [pts], False, (70, 70, 75), 2, cv2.LINE_AA)
    assert engine.scan_frame(frame)["text"] == word


@pytest.mark.parametrize("tint", [(0.16, 0.16, 0.85), (0.2, 0.7, 0.25), (0.75, 0.4, 0.15)], ids=["red", "green", "blue"])
@pytest.mark.parametrize("word", ["ANAK", "BABAE"])
def test_embossed_dots_in_the_papers_own_colour(engine, tint, word):
    frame = np.clip(_aim(word).astype(np.float32) * np.array(tint), 0, 255)
    frame = np.clip(frame + np.random.RandomState(1).normal(0, 2, frame.shape), 0, 255).astype(np.uint8)
    assert engine.scan_frame(frame)["text"] == word


def test_number_sign_and_capital(engine):
    fit = {"params": (0.0, 0.0, 10.0, 100.0, 50.0, 25.0, 10.0), "scale": 1.0, "cx": 320.0, "kind": "embossed",
           "dots": np.array([[50.0, 100.0]]),
           "cells": {0: [0, 0, 1, 1, 1, 1], 1: [1, 0, 0, 0, 0, 0], 2: [1, 1, 0, 0, 0, 0],
                     4: [0, 0, 0, 0, 0, 1], 5: [1, 0, 0, 0, 0, 0]}}
    res = engine._grid_result(np.full((480, 640, 3), 200, np.uint8), fit)
    assert res["text"] == "12 A"
    assert [c["kind"] for c in res["cells"]] == ["indicator", "digit", "digit", "indicator", "char"]
    assert res["cells"][-1]["capitalized"] and res["cells"][-1]["word_index"] == 1


INV = {v: k for k, v in OBREngine.BINARY_DICT.items() if len(v) == 1 and v.isalpha()}


def _page(word: str, curve: float = 0.0, contrast: float = 1.0, seed: int = 0) -> np.ndarray:
    """The word built from one real dot of the photo, on a line that bends `curve` pitches."""
    photo = cv2.imread(PHOTO, 0).astype(np.float32)
    x0, y0 = int(660 * 1.024 * 0.78), int(625 * 1.024 * 0.78)
    dot = photo[y0 - 10:y0 + 13, x0 - 11:x0 + 12]
    dot = dot - np.median(np.concatenate([dot[0], dot[-1], dot[:, 0], dot[:, -1]]))
    yy, xx = np.mgrid[:23, :23]
    dot = dot * np.clip(1.5 - np.hypot((yy - 11) / 10.0, (xx - 11) / 10.0), 0, 1) * contrast
    rng = np.random.RandomState(seed)
    page = 150 + cv2.GaussianBlur(rng.normal(0, 7, (720, 1280)).astype(np.float32), (0, 0), 1.4)
    pitch, cell = 21.0, 53.0
    left = 640 - cell * len(word) / 2
    for i, ch in enumerate(word):
        u = (i - len(word) / 2) / (len(word) / 2)
        for d, bit in enumerate(INV[ch]):
            if bit == "1":
                x = int(left + i * cell + (d // 3) * pitch) - 11
                y = int(340 + (d % 3) * pitch + curve * pitch * u * u) - 11
                page[y:y + 23, x:x + 23] += dot
    return cv2.cvtColor(np.clip(page, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


@pytest.mark.parametrize("word", ["DAHON", "EKSAMEN", "ENERHIYA", "EPEKTO", "EKONOMIYA"])
@pytest.mark.parametrize("kw", [{}, {"curve": 0.5}, {"contrast": 0.35}], ids=["flat", "curved", "dim"])
def test_long_words_are_read_whole(engine, word, kw):
    assert engine.scan_frame(_page(word, **kw))["text"] == word


def test_plain_paper_gives_no_fit(engine):
    rng = np.random.RandomState(3)
    noise = cv2.GaussianBlur(rng.normal(0, 30, (480, 640)).astype(np.float32), (0, 0), 1.5)
    page = np.clip(170 + noise, 0, 255).astype(np.uint8)
    assert engine._scan_grid(cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)) is None


# ---------------------------------------------------------------------------
# Printed / swell-paper Braille: large solid black dots that touch each other
# ---------------------------------------------------------------------------

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def test_swell_paper_black_dots_are_read(engine) -> None:
    """Real Pi camera frame of swell paper: the older detectors read "CAA"."""
    frame = cv2.imread(os.path.join(DATA, "real_swell_paper_first_event.jpg"))
    result = engine.scan_frame(frame)
    assert result["readable"] and result["text"] == "FIRST EVENT"
    assert result["strategy"]["detector"] == "grid"


def test_red_board_top_row(engine) -> None:
    """Real frame of the red/green 3D-printed board aimed at the a-f row."""
    frame = cv2.imread(os.path.join(DATA, "real_red_board_a_to_f.jpg"))
    assert engine.scan_frame(frame)["text"] == "A B C D E F"


def test_touching_ink_dots_are_separate_dots() -> None:
    """Four touching dots of "r" (1-2-3-5) must give four dot centres, not one blob."""
    from brailce.vision.grid_reader import _background_diff, ink_blob_candidates

    page = np.full((240, 320), 220, np.uint8)
    r = 6
    for x, y in [(100, 100), (100, 113), (100, 126), (113, 113)]:  # r: touching dots
        cv2.circle(page, (x, y), r, 40, -1)
    for x in (160, 200, 240, 280):  # separate dots set the common size
        cv2.circle(page, (x, 100), r, 40, -1)
    cv2.circle(page, (60, 200), 6, 40, -1)
    (pts, s, _), _ = ink_blob_candidates(_background_diff(page), 240)
    near_r = [(x, y) for x, y in pts if 90 <= x <= 120 and 90 <= y <= 135]
    assert len(near_r) == 4


# Labels in separate boxes (number line): each box has its own cell phase
BOXES = os.path.join(DATA, "real_number_line_boxes.jpg")


@pytest.mark.parametrize("cx,cy,text", [
    (410, 460, "1 2 3"), (950, 420, "1 2 3 4 5"), (1200, 410, "2 3 4"), (1450, 400, "4 5 6"), (1700, 400, "4 5 6"),
])
def test_number_line_boxes_are_read(engine, cx, cy, text) -> None:
    """Swell-paper number line: "#a".."#f", each in its own box, not a whole number of
    cells apart. One lattice for the whole line read "PA" / "la" or nothing."""
    page = cv2.imread(BOXES)
    frame = cv2.warpAffine(page, np.float32([[1, 0, 640 - cx], [0, 1, 360 - cy]]), (1280, 720),
                           borderMode=cv2.BORDER_REPLICATE)
    result = engine.scan_frame(frame)
    assert result["text"] == text
    assert result["strategy"]["detector"] == "grid"


def test_black_dot_page_is_recognised_and_read_first(engine, monkeypatch) -> None:
    """On the Pi the embossed reader used the whole time limit on swell paper, so the ink
    reader never ran ("No braille detected"). Black-dot pages go to the ink reader first."""
    from brailce.vision.grid_reader import is_ink_page

    swell = cv2.imread(os.path.join(DATA, "real_swell_paper_first_event.jpg"))
    assert is_ink_page(cv2.cvtColor(swell, cv2.COLOR_BGR2GRAY))
    for name in ("real_embossed_sidelit_1.jpg", "real_embossed_sidelit_3.jpg", "real_embossed_scribbles.jpg"):
        assert not is_ink_page(cv2.imread(os.path.join(DATA, name), 0)), name

    calls = []
    real = OBREngine._scan_grid

    def spy(self, image, ink=False):
        calls.append(ink)
        return real(self, image, ink)

    monkeypatch.setattr(OBREngine, "_scan_grid", spy)
    assert engine.scan_frame(swell)["text"] == "FIRST EVENT"
    assert calls == [True]  # the embossed reader was not needed at all


def test_swell_paper_is_read_within_a_short_time_limit(engine) -> None:
    """A tight deadline (as on the slower Pi) must still leave the ink reader its turn."""
    import time
    swell = cv2.imread(os.path.join(DATA, "real_swell_paper_first_event.jpg"))
    engine.scan_frame(swell)  # warm up
    engine.deadline = time.monotonic() + 1.5
    try:
        assert engine.scan_frame(swell)["text"] == "FIRST EVENT"
    finally:
        engine.deadline = None
