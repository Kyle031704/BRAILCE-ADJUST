"""
Hang watchdog: restarts Brailce when it stops responding.

- A key press whose handling has not finished after HANG_SECONDS (10 s) means the app is
  stuck (keys no longer do anything). Long work (scanning, AI answers, readouts) runs in
  its own threads, so a normal key press finishes in well under a second.
- The keypad reader thread must stay alive.
- On a hang: every thread's stack and the CPU temperature are written to the log and to
  ~/.brailce_last_hang, then the process exits; brailce.service (Restart=always) starts it
  again within a few seconds.
- While healthy it also tells systemd "WATCHDOG=1" (when the service has WatchdogSec set,
  see tools/setup_watchdog.sh), so even a fully frozen process is restarted by systemd.
- The CPU temperature is logged every minute when it is high, to see if overheating
  comes before a hang.
"""

from __future__ import annotations

import faulthandler
import io
import logging
import os
import socket
import sys
import threading
import time
import traceback
from typing import Any, Optional

logger = logging.getLogger(__name__)

HANG_SECONDS = 10.0
CHECK_SECONDS = 1.0
HOT_CELSIUS = 80.0
EXIT_CODE = 75
HANG_FILE = os.path.expanduser("~/.brailce_last_hang")
# Written every minute, so after a whole-Pi freeze + reboot the last temperature and
# power state before the freeze can still be read.
HEALTH_FILE = os.path.expanduser("~/.brailce_health.log")
HEALTH_MAX_LINES = 1500  # about a day


def throttled() -> Optional[int]:
    """Raspberry Pi throttle flags (bit 0 under-voltage now, 2 throttled now, 3 soft
    temperature limit now; bits 16-19 the same 'has happened since boot'), or None."""
    try:
        import subprocess
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2).stdout
        return int(out.strip().split("=")[1], 16)
    except Exception:
        return None


def describe_throttled(flags: Optional[int]) -> str:
    if flags is None:
        return "?"
    names = []
    if flags & 0x1:
        names.append("UNDER-VOLTAGE now")
    if flags & 0x4:
        names.append("throttled now")
    if flags & 0x8:
        names.append("temperature limit now")
    if flags & 0x10000:
        names.append("under-voltage since boot")
    if flags & 0x80000:
        names.append("temperature limit since boot")
    return f"0x{flags:x}" + (f" ({', '.join(names)})" if names else " (ok)")


def cpu_temperature() -> Optional[float]:
    try:
        with open("/sys/class/thermal/thermal_zone0/temp", encoding="ascii") as f:
            return int(f.read().strip()) / 1000.0
    except (OSError, ValueError):
        return None


def sd_notify(message: str) -> bool:
    """Send a message to systemd (no-op when not started by systemd with a notify socket)."""
    addr = os.environ.get("NOTIFY_SOCKET")
    if not addr:
        return False
    if addr.startswith("@"):
        addr = "\0" + addr[1:]
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            s.connect(addr)
            s.sendall(message.encode("ascii"))
        return True
    except OSError:
        return False


def startup_grace(seconds: float = 180.0) -> None:
    """Called first thing in main.py: loading Brailce can take a while, so the systemd
    watchdog (only when the service sets WatchdogSec) waits longer until the app is up."""
    if os.environ.get("WATCHDOG_USEC"):
        sd_notify(f"WATCHDOG_USEC={int(seconds * 1e6)}")


def _thread_dump() -> str:
    out = io.StringIO()
    names = {t.ident: t.name for t in threading.enumerate()}
    for ident, frame in sys._current_frames().items():
        out.write(f"\n--- thread {names.get(ident, ident)} ---\n")
        out.write("".join(traceback.format_stack(frame)))
    return out.getvalue()


def log_threads(*_args: Any) -> None:
    """Write what every thread is doing to the log, with the thread numbers that
    ``top -H`` shows (to find a thread that keeps the processor busy):
        sudo kill -USR1 $(systemctl show -p MainPID --value brailce.service)"""
    try:
        ids = {t.ident: (t.name, getattr(t, "native_id", "?")) for t in threading.enumerate()}
        out = io.StringIO()
        for ident, frame in sys._current_frames().items():
            name, tid = ids.get(ident, (str(ident), "?"))
            out.write(f"\n--- thread {name} (TID {tid}) ---\n")
            out.write("".join(traceback.format_stack(frame)[-6:]))
        logger.warning("THREADS:%s", out.getvalue())
    except Exception:
        logger.debug("Thread list failed.", exc_info=True)


def install_thread_dump_signal() -> None:
    """SIGUSR1 = log_threads() (main thread only; not on Windows)."""
    try:
        import signal
        signal.signal(signal.SIGUSR1, log_threads)
    except Exception:
        pass


class HangWatchdog:
    """Watches the app's key handling; see the module docstring."""

    def __init__(self, app: Any, hang_seconds: float = HANG_SECONDS, exit_fn=None) -> None:
        self.app = app
        self.hang_seconds = hang_seconds
        self._exit = exit_fn or (lambda code: os._exit(code))
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_temp_log = 0.0

    def start(self) -> None:
        if self._thread is not None:
            return
        sd_notify("READY=1")
        if os.environ.get("WATCHDOG_USEC"):  # back to the service's own WatchdogSec
            sd_notify(f"WATCHDOG_USEC={os.environ['WATCHDOG_USEC']}")
        self._thread = threading.Thread(target=self._loop, name="hang-watchdog", daemon=True)
        self._thread.start()
        logger.info("Hang watchdog on: restart after %.0f s without response.", self.hang_seconds)

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.wait(CHECK_SECONDS):
            try:
                problem = self.check()
            except Exception:
                logger.debug("watchdog check failed", exc_info=True)
                continue
            if problem:
                self._restart(problem)
                return
            sd_notify("WATCHDOG=1")
            self._log_temperature()

    def check(self) -> Optional[str]:
        """Return why the app is stuck, or None when it is healthy."""
        app = self.app
        if getattr(app, "watchdog_paused", False) or not getattr(app.state, "is_running", True):
            return None  # shutting down / powering off
        since = getattr(app, "busy_since", None)
        if since is not None:
            stuck = time.monotonic() - since
            if stuck > self.hang_seconds:
                return f"key press {getattr(app, 'busy_event', '?')} not finished after {stuck:.0f} s"
        reader = getattr(getattr(app, "input_device", None), "_thread", None)
        if reader is not None and getattr(reader, "ident", None) is not None and not reader.is_alive():
            return "keypad reader thread stopped"
        return None

    def _restart(self, problem: str) -> None:
        temp = cpu_temperature()
        report = (f"{time.strftime('%Y-%m-%d %H:%M:%S')} Brailce hang: {problem}; "
                  f"CPU {temp if temp is not None else '?'} C; power {describe_throttled(throttled())}\n"
                  f"{_thread_dump()}")
        logger.error("WATCHDOG: %s (CPU %s C) - restarting Brailce.", problem, temp)
        logger.error("WATCHDOG thread dump:%s", report.split("\n", 1)[1] if "\n" in report else "")
        try:
            with open(HANG_FILE, "w", encoding="utf-8") as f:
                f.write(report)
        except OSError:
            pass
        try:
            faulthandler.dump_traceback(all_threads=True)
        except Exception:
            pass
        for h in logging.getLogger().handlers:
            try:
                h.flush()
            except Exception:
                pass
        self._exit(EXIT_CODE)

    def _log_temperature(self) -> None:
        now = time.monotonic()
        if now - self._last_temp_log < 60.0:
            return
        self._last_temp_log = now
        temp = cpu_temperature()
        flags = throttled()
        if temp is not None and temp >= HOT_CELSIUS:
            logger.warning("CPU temperature high: %.1f C (throttling starts at 80-85 C).", temp)
        if flags and flags & 0xF:
            logger.warning("Raspberry Pi power/temperature problem: %s", describe_throttled(flags))
        try:
            lines = []
            if os.path.isfile(HEALTH_FILE):
                with open(HEALTH_FILE, encoding="utf-8") as f:
                    lines = f.readlines()[-(HEALTH_MAX_LINES - 1):]
            lines.append(f"{time.strftime('%Y-%m-%d %H:%M:%S')} CPU {temp if temp is not None else '?'} C; "
                         f"power {describe_throttled(flags)}\n")
            with open(HEALTH_FILE, "w", encoding="utf-8") as f:
                f.writelines(lines)
                f.flush()
                os.fsync(f.fileno())
        except OSError:
            pass
