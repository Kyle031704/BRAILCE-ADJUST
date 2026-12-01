"""
Join short recorded clips into one quick WAV
============================================
Backspace feedback ("binura" + the letter) used to be two separate aplay runs, each
with its own start-up delay and the recordings' own leading/trailing silence, so it
sounded slow. Here the clips are trimmed of silence, joined with a short gap, and
cached, so the feedback is one file played once.

The letter part is the SAME recording that is played when that letter is typed,
so a letter always sounds the same when typed and when deleted.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import wave
from typing import List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

SILENCE_LEVEL = 500        # int16 amplitude treated as silence when trimming
EDGE_PAD_MS = 25           # keep a little room so word starts/ends are not clipped
DEFAULT_GAP_MS = 70        # pause between the joined clips


def _cache_dir() -> str:
    path = os.path.join(tempfile.gettempdir(), "brailce_joined")
    os.makedirs(path, exist_ok=True)
    return path


def _trim(samples: np.ndarray, rate: int) -> np.ndarray:
    loud = np.nonzero(np.abs(samples.astype(np.int32)) > SILENCE_LEVEL)[0]
    if loud.size == 0:
        return samples
    pad = int(rate * EDGE_PAD_MS / 1000)
    return samples[max(0, loud[0] - pad): min(samples.size, loud[-1] + pad + 1)]


def join_clips(paths: Sequence[Optional[str]], gap_ms: int = DEFAULT_GAP_MS) -> Optional[str]:
    """One cached WAV of the clips, trimmed and joined; None if any clip is missing
    or the clips do not share one format (16-bit mono, same sample rate)."""
    if not paths or any(not p or not os.path.isfile(p) for p in paths):
        return None
    try:
        key = "|".join(f"{os.path.abspath(p)}:{os.path.getmtime(p)}" for p in paths) + f"|{gap_ms}"
        out = os.path.join(_cache_dir(), hashlib.sha1(key.encode()).hexdigest()[:20] + ".wav")
        if os.path.isfile(out):
            return out
        rate = None
        parts: List[np.ndarray] = []
        for p in paths:
            with wave.open(p, "rb") as w:
                if w.getsampwidth() != 2 or w.getnchannels() != 1:
                    return None
                if rate is None:
                    rate = w.getframerate()
                elif w.getframerate() != rate:
                    return None
                parts.append(_trim(np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16), rate))
        gap = np.zeros(int(rate * gap_ms / 1000), dtype=np.int16)
        joined: List[np.ndarray] = []
        for i, part in enumerate(parts):
            if i:
                joined.append(gap)
            joined.append(part)
        tmp = out + f".{os.getpid()}.tmp"
        with wave.open(tmp, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(np.concatenate(joined).tobytes())
        os.replace(tmp, out)
        return out
    except Exception as exc:
        logger.debug("join_clips failed for %s: %s", paths, exc)
        return None
