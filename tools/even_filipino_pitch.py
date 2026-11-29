#!/usr/bin/env python3
"""
Put every in-sentence Filipino word recording on one speaking pitch, so stitched
offline sentences keep one tone ("iisang tono").

brailce/audio/filipino/mid/*.wav and end/*.wav are cut from separate carrier
sentences, so their median pitch varies (mid: median ~186 Hz, about 30 % of the
words more than 1 semitone away; "sabihin" was +6). This measures each clip's
median F0 and, when it is more than TOLERANCE semitones from its form's median,
resamples it so it lands TOLERANCE semitones from the median. Resampling changes
pitch and length together; the shifts are small (most 1-2 semitones, = 6-12 %
length), which keeps the voice natural. Clips whose estimate is more than
MAX_SHIFT semitones away are left alone (likely a pitch-tracking error) and listed.
Only clips more than TRIGGER semitones away are moved, so a second run changes nothing.

Idempotent: a second run finds nothing to move. Run after build_filipino_mid_words.py.

    python tools/even_filipino_pitch.py            # both forms
    python tools/even_filipino_pitch.py --dry-run  # only report
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import wave
from typing import List, Optional, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIL_DIR = os.path.join(ROOT, "brailce", "audio", "filipino")
TOLERANCE = 0.5     # semitones from the form median a moved clip is brought to
TRIGGER = 0.8       # only clips further away than this are moved (no repeated tiny shifts)
MAX_SHIFT = 4.0     # larger distances are treated as tracking errors and skipped


def load(path: str) -> Tuple[np.ndarray, int]:
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64)
    return x, sr


def save(path: str, x: np.ndarray, sr: int) -> None:
    tmp = path + ".part"
    with wave.open(tmp, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.clip(np.round(x), -32767, 32767).astype(np.int16).tobytes())
    os.replace(tmp, path)


def median_f0(x: np.ndarray, sr: int, fmin: float = 120.0, fmax: float = 400.0) -> Optional[float]:
    """Median F0 of the voiced 40 ms frames (normalised autocorrelation > 0.5)."""
    win, hop = int(0.04 * sr), int(0.01 * sr)
    peak = float(np.abs(x).max()) if x.size else 0.0
    lo, hi = int(sr / fmax), int(sr / fmin)
    f0s: List[float] = []
    for i in range(0, len(x) - win, hop):
        fr = x[i:i + win]
        if np.sqrt(np.mean(fr ** 2)) < 0.08 * peak:
            continue
        fr = fr - fr.mean()
        ac = np.correlate(fr, fr, "full")[win - 1:]
        if hi >= len(ac) or ac[0] <= 0:
            continue
        k = lo + int(np.argmax(ac[lo:hi]))
        if ac[k] / ac[0] > 0.5:
            f0s.append(sr / k)
    return float(np.median(f0s)) if f0s else None


def shift_semitones(x: np.ndarray, semitones: float) -> np.ndarray:
    """Raise (or lower) pitch by resampling: fewer samples played at the same rate."""
    from scipy.signal import resample

    ratio = 2.0 ** (semitones / 12.0)
    n = max(1, int(round(len(x) / ratio)))
    y = resample(x, n)
    # keep loudness and the click-free edges
    if np.any(x) and np.any(y):
        y *= np.sqrt(np.mean(x ** 2)) / max(1e-9, np.sqrt(np.mean(y ** 2)))
    f = min(int(0.004 * 22050), len(y) // 6)
    if f > 1:
        y[:f] *= np.linspace(0, 1, f)
        y[-f:] *= np.linspace(1, 0, f)
    return y


def even_form(form: str, dry_run: bool) -> None:
    files = sorted(glob.glob(os.path.join(FIL_DIR, form, "*.wav")))
    measured = []
    for f in files:
        x, sr = load(f)
        measured.append((f, x, sr, median_f0(x, sr)))
    vals = np.array([m[3] for m in measured if m[3]])
    if not vals.size:
        print(f"{form}: no files")
        return
    target = float(np.median(vals))
    moved, skipped = 0, []
    for f, x, sr, f0 in measured:
        if not f0:
            continue
        dist = 12.0 * np.log2(f0 / target)
        if abs(dist) <= TRIGGER:
            continue
        if abs(dist) > MAX_SHIFT:
            skipped.append(f"{os.path.basename(f)[:-4]} ({dist:+.1f})")
            continue
        shift = -(dist - np.sign(dist) * TOLERANCE)
        moved += 1
        if not dry_run:
            save(f, shift_semitones(x, shift), sr)
    print(f"{form}: target {target:.0f} Hz, {len(files)} files, moved {moved}"
          f"{' (dry run)' if dry_run else ''}; skipped {len(skipped)}: {', '.join(skipped)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    for form in ("mid", "end"):
        even_form(form, args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
