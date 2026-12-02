"""Hang watchdog: a stuck key press restarts Brailce; healthy or shutting down does not."""

from __future__ import annotations

import threading
import time
import types

from brailce.core.watchdog import HangWatchdog


def _app(**kw):
    app = types.SimpleNamespace(state=types.SimpleNamespace(is_running=True), busy_since=None,
                                busy_event="ENTER", watchdog_paused=False, input_device=None)
    app.__dict__.update(kw)
    return app


def test_idle_app_is_healthy() -> None:
    assert HangWatchdog(_app()).check() is None


def test_quick_key_press_is_healthy() -> None:
    assert HangWatchdog(_app(busy_since=time.monotonic() - 2.0)).check() is None


def test_key_press_stuck_for_10_s_is_a_hang() -> None:
    assert "not finished" in HangWatchdog(_app(busy_since=time.monotonic() - 11.0)).check()


def test_shutdown_and_pause_are_not_hangs() -> None:
    old = time.monotonic() - 60.0
    assert HangWatchdog(_app(busy_since=old, watchdog_paused=True)).check() is None
    assert HangWatchdog(_app(busy_since=old, state=types.SimpleNamespace(is_running=False))).check() is None


def test_dead_keypad_reader_is_a_hang() -> None:
    t = threading.Thread(target=lambda: None)
    t.start()
    t.join()
    dev = types.SimpleNamespace(_thread=t)
    assert "keypad" in HangWatchdog(_app(input_device=dev)).check()
    assert HangWatchdog(_app(input_device=types.SimpleNamespace(_thread=threading.Thread(target=lambda: None)))).check() is None


def test_restart_exits_with_report(tmp_path, monkeypatch) -> None:
    import brailce.core.watchdog as wd
    monkeypatch.setattr(wd, "HANG_FILE", str(tmp_path / "hang.txt"))
    monkeypatch.setattr(wd, "CHECK_SECONDS", 0.05)
    codes = []
    dog = HangWatchdog(_app(busy_since=time.monotonic() - 30.0), exit_fn=codes.append)
    dog.start()
    deadline = time.time() + 3
    while not codes and time.time() < deadline:
        time.sleep(0.05)
    assert codes == [wd.EXIT_CODE]
    assert "Brailce hang" in (tmp_path / "hang.txt").read_text(encoding="utf-8")
