#!/usr/bin/env python3
"""
Make every in-sentence Filipino word recording neutral and on one speaking pitch,
so stitched offline sentences have one even intonation; the sentence's own tone
(statement / question) is added at runtime by FilipinoEngine (brailce/speech/prosody.py).

brailce/audio/filipino/mid/*.wav and end/*.wav are cut from separate carrier
sentences, so each word carries its own rise or fall (e.g. "kumain" 223 -> 158 Hz)
and its own height. For each clip this measures the pitch track and, with TD-PSOLA
(no change in length or in the sounds), keeps only KEEP of the word's own movement
around a single centre: mid 186 Hz, end 167 Hz (the end form sits a little lower,
as the last word of a statement does).

Clips that are already neutral (median within 0.8 semitone of the centre and
pitch spread under 0.6 semitone, 1.0 for end forms) are skipped. After one run about
3 % still report as movable (pitch-tracking noise on short or breathy words); running
again is not needed.

    python tools/even_filipino_pitch.py            # both forms
    python tools/even_filipino_pitch.py --dry-run  # only report
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import wave
from typing import Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from brailce.speech.prosody import flatten, track_f0  # noqa: E402

FIL_DIR = os.path.join(ROOT, "brailce", "audio", "filipino")
CENTRE_HZ = {"mid": 186.0, "end": 167.0}
KEEP = {"mid": 0.25, "end": 0.35}   # share of each word's own pitch movement kept
NEUTRAL_DIST_ST = 0.8
NEUTRAL_SPREAD_ST = {"mid": 0.6, "end": 1.0}   # end forms keep a gentle final fall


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


def pitch_shape(x: np.ndarray, sr: int) -> Tuple[float, float]:
    """(median Hz, spread in semitones) of the voiced frames; (0, 0) if unvoiced."""
    _, f0 = track_f0(x, sr)
    v = f0[f0 > 0]
    if v.size < 3:
        return 0.0, 0.0
    med = float(np.median(v))
    return med, float(np.std(12.0 * np.log2(v / med)))


def even_form(form: str, dry_run: bool) -> None:
    files = sorted(glob.glob(os.path.join(FIL_DIR, form, "*.wav")))
    centre, keep = CENTRE_HZ[form], KEEP[form]
    moved = skipped_neutral = unvoiced = 0
    for f in files:
        x, sr = load(f)
        med, spread = pitch_shape(x, sr)
        if med <= 0:
            unvoiced += 1
            continue
        dist = 12.0 * np.log2(med / centre)
        if abs(dist) <= NEUTRAL_DIST_ST and spread <= NEUTRAL_SPREAD_ST[form]:
            skipped_neutral += 1
            continue
        moved += 1
        if not dry_run:
            y = flatten(x, sr, keep=keep, target_hz=centre)
            # same loudness as before
            if np.any(y):
                y *= np.sqrt(np.mean(x ** 2)) / max(1e-9, np.sqrt(np.mean(y ** 2)))
            save(f, y, sr)
    print(f"{form}: centre {centre:.0f} Hz, {len(files)} files, made neutral {moved}"
          f"{' (dry run)' if dry_run else ''}, already neutral {skipped_neutral}, no pitch {unvoiced}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    for form in ("mid", "end"):
        even_form(form, args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
