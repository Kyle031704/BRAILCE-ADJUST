#!/usr/bin/env python3
"""
Scanner check, run on the Pi (PuTTY):

    cd ~/BRAILCE-ADJUST && ~/venv/bin/python3 tools/scan_check.py

Prints, in a few lines that fit one screenshot:
  - code version, CPU temperature, power/throttle state, load
  - how long this Pi needs to read a known-good test picture (the scanner's time
    budget per scan is shown next to it)
  - for the newest camera frames of real scans (debug_scan/raw_*.jpg): brightness,
    sharpness, what the reader gets without a time limit and with the real one
"""

from __future__ import annotations

import glob
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import logging  # noqa: E402

logging.disable(logging.CRITICAL)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from brailce.vision.obr_engine import OBREngine  # noqa: E402

OBREngine._save_scan_history = staticmethod(lambda *a, **k: None)
BUDGET = 0.8 * 12.0  # scanner_mode: obr.deadline = 0.8 * scan_timeout_seconds


def sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return "?"


def scan(engine: OBREngine, img, budget=None):
    engine.deadline = None if budget is None else time.monotonic() + budget
    t = time.perf_counter()
    try:
        r = engine.scan_frame(img)
    finally:
        engine.deadline = None
    det = (r.get("strategy") or {}).get("detector", "-")
    text = r.get("text") if r.get("readable") else f"<{r.get('reason')}>"
    return time.perf_counter() - t, f"{text!r} [{det}]"


def main() -> int:
    print("code:", sh("git log --oneline -1"))
    temp = sh("cat /sys/class/thermal/thermal_zone0/temp")
    print("CPU temp:", f"{int(temp) / 1000:.1f} C" if temp.isdigit() else temp,
          "| throttled:", sh("vcgencmd get_throttled"), "| load:", sh("cut -d' ' -f1-3 /proc/loadavg"),
          "| cores:", os.cpu_count())
    busy = sh("ps -eo pcpu,comm --sort=-pcpu | head -4 | tail -3 | tr '\\n' ';'")
    print("busiest:", busy)

    engine = OBREngine()
    known = os.path.join(ROOT, "brailce", "tests", "data", "real_swell_paper_first_event.jpg")
    if os.path.isfile(known):
        img = cv2.imread(known)
        scan(engine, img)  # warm up
        t, res = scan(engine, img)
        tb, resb = scan(engine, img, BUDGET)
        print(f"TEST PICTURE: no limit {t:.1f}s {res} | with {BUDGET:.1f}s budget {tb:.1f}s {resb}")

    frames = sorted(glob.glob(os.path.join(ROOT, "debug_scan", "raw_*.jpg")))[-4:]
    if not frames:
        print("No debug_scan/raw_*.jpg frames found (scan once in Scanner Mode first).")
    for f in frames:
        img = cv2.imread(f)
        if img is None:
            print(os.path.basename(f), "unreadable file")
            continue
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
        t, res = scan(engine, img)
        tb, resb = scan(engine, img, BUDGET)
        print(f"{os.path.basename(f)[4:19]} {img.shape[1]}x{img.shape[0]} bright {g.mean():.0f} "
              f"(dark5% {np.percentile(g, 5):.0f}) sharp {sharp:.0f}")
        print(f"   no limit {t:.1f}s {res} | budget {tb:.1f}s {resb}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
