"""
Scanner Mode: a scan that takes longer than vision.scan_timeout_seconds is reported as
"No braille detected", and its late result is never announced or read out.
Also: print letters / borders in a coloured chart are erased from the colour-contrast image.
"""

from __future__ import annotations

import threading
import time
from unittest.mock import MagicMock

import numpy as np

from brailce.core.state import ApplicationState
from brailce.i18n.strings import get_string
from brailce.modes.scanner_mode import ScannerMode
from brailce.vision.obr_engine import OBREngine


def _app(timeout_s: float, scan_seconds: float, text: str = "HELLO") -> MagicMock:
    app = MagicMock()
    app.state = ApplicationState()
    app.display = MagicMock()
    app.speech = MagicMock()
    app.camera = MagicMock()
    app.camera.is_available.return_value = True
    app.camera.flush_and_capture.return_value = np.full((240, 320, 3), 200, dtype=np.uint8)

    def cfg_get(section, key, default=None):
        if (section, key) == ("vision", "scan_timeout_seconds"):
            return timeout_s
        return default

    app.config = MagicMock()
    app.config.get.side_effect = cfg_get

    obr = MagicMock(spec=["scan_frame", "deadline", "_save_raw_frame"])
    obr.deadline = None

    def slow_scan(frame):
        time.sleep(scan_seconds)
        return {"readable": True, "reason": "ok", "text": text, "cells": [{"char": "H"}]}

    obr.scan_frame.side_effect = slow_scan
    app.obr = obr
    return app


def _no_braille_msg() -> str:
    return get_string("SCANNER_NO_BRAILLE", "en")


def _wait(pred, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.02)
    return pred()


class TestScanTimeout:
    def test_slow_scan_reports_no_braille_and_drops_late_result(self) -> None:
        app = _app(timeout_s=1.0, scan_seconds=1.8)
        mode = ScannerMode(app)
        mode._preview_running = True
        started = []
        mode._start_readout_thread = lambda res: started.append(res)  # type: ignore[assignment]

        mode._start_scan()

        # Watchdog fires at ~1 s: scanner released and "No braille detected" spoken
        assert _wait(lambda: not mode._is_scanning, timeout=1.6)
        spoken = [c.args[0] for c in app.speech.speak_text.call_args_list]
        assert _no_braille_msg() in spoken

        # The worker finishes at ~1.8 s; its readable result must be ignored
        time.sleep(1.2)
        assert started == []
        assert mode.scanned_text is None
        app.display.show_text_buffer.assert_not_called()
        assert spoken.count(_no_braille_msg()) == 1
        assert [c.args[0] for c in app.speech.speak_text.call_args_list].count(_no_braille_msg()) == 1

    def test_fast_scan_is_read_and_watchdog_stays_silent(self) -> None:
        app = _app(timeout_s=1.0, scan_seconds=0.05)
        mode = ScannerMode(app)
        mode._preview_running = True
        started = []
        mode._start_readout_thread = lambda res: started.append(res)  # type: ignore[assignment]

        mode._start_scan()

        assert _wait(lambda: bool(started), timeout=1.0)
        time.sleep(1.3)  # past the watchdog
        spoken = [c.args[0] for c in app.speech.speak_text.call_args_list]
        assert _no_braille_msg() not in spoken
        assert mode.scanned_text == "HELLO"

    def test_start_scan_sets_engine_deadline(self) -> None:
        app = _app(timeout_s=7.0, scan_seconds=0.0)
        mode = ScannerMode(app)
        before = time.monotonic()
        threads = []
        orig_start = threading.Thread.start

        def no_start(self):  # keep worker and watchdog from running
            threads.append(self)

        threading.Thread.start = no_start  # type: ignore[assignment]
        try:
            mode._start_scan()
        finally:
            threading.Thread.start = orig_start  # type: ignore[assignment]
        # before the watchdog (80% of the limit), so a line already read is spoken, not discarded
        assert 5.3 <= app.obr.deadline - before <= 5.9
        assert len(threads) == 2  # worker + watchdog

    def test_engine_stops_trying_strategies_after_deadline(self) -> None:
        eng = OBREngine()
        calls = []

        def fake_process_image(image, full_frame=None, embossed_only=False):
            calls.append((full_frame, embossed_only))
            return {"readable": False, "reason": "no_braille", "text": "", "cells": []}

        eng.process_image = fake_process_image  # type: ignore[assignment]
        eng.process_shadow = lambda image, full_frame=False: {  # type: ignore[assignment]
            "readable": False, "reason": "no_braille", "text": "", "cells": []}
        eng.deadline = time.monotonic() - 1.0
        eng._scan_variant(np.full((120, 160, 3), 200, dtype=np.uint8))
        assert len(calls) == 0  # only the first (shadow) strategy ran


class TestColorChartLetterErase:
    def test_letters_and_border_removed_dots_kept(self) -> None:
        gray = np.full((300, 600), 230, dtype=np.uint8)
        gray[:12, :] = 30  # frame border along the top edge
        dots = [(100 + 40 * i, 150 + (i % 2) * 20) for i in range(10)]
        for x, y in dots:
            gray[y - 4:y + 5, x - 4:x + 5] = 30
        gray[200:270, 300:350] = 30  # a print letter (much bigger than a dot)

        out, n = OBREngine._erase_non_dot_blobs(gray)

        assert n == 2
        assert out[5, 300] == 230 and out[235, 325] == 230
        for x, y in dots:
            assert out[y, x] == 30

    def test_dot_only_image_unchanged(self) -> None:
        gray = np.full((200, 400), 230, dtype=np.uint8)
        for i in range(12):
            x, y = 40 + 28 * i, 80 + (i % 3) * 20
            gray[y - 4:y + 5, x - 4:x + 5] = 30
        out, n = OBREngine._erase_non_dot_blobs(gray)
        assert n == 0
        assert np.array_equal(out, gray)
