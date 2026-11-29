"""
Brailce - pitch (intonation) control for stitched Filipino speech
==================================================================

TD-PSOLA in plain numpy: change the pitch contour of a recorded word without
changing its length or its vowels/consonants. Used to

- make every word of the offline word bank neutral (tools/even_filipino_pitch.py
  flattens each word's own rise/fall), and
- give a whole stitched sentence one intonation at runtime
  (FilipinoEngine): a statement falls gently, a question with a question word
  (ano, sino, bakit, ...) stresses that word, a yes/no question (?, "ba") rises
  at the end. A single word stays neutral.

How: voiced parts are cut into pitch periods at the glottal pulses (epochs); each
period (a 2-period Hann window around its epoch) is re-placed at the target
period spacing and overlap-added; unvoiced parts keep their original spacing.
The overlap-add is normalised by the summed windows, so loudness stays the same.
"""

from __future__ import annotations

import re
from typing import Callable, List, Sequence, Tuple

import numpy as np

F0_MIN = 110.0
F0_MAX = 420.0
HOP_S = 0.005
WIN_S = 0.030


def track_f0(x: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray]:
    """F0 per 5 ms frame (0 = unvoiced): normalised autocorrelation > 0.45, median-smoothed."""
    win, hop = int(WIN_S * sr), int(HOP_S * sr)
    lo, hi = int(sr / F0_MAX), int(sr / F0_MIN)
    n = max(0, (len(x) - win) // hop + 1)
    times = (np.arange(n) * hop + win // 2).astype(np.int64)
    f0 = np.zeros(n)
    if n == 0:
        return times, f0
    if hi >= win:
        return times, f0
    peak = float(np.max(np.abs(x))) or 1.0
    # All frames at once: autocorrelation through the FFT (fast enough for the Pi).
    idx = np.arange(win)[None, :] + (np.arange(n) * hop)[:, None]
    frames = x[idx]
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    frames = frames - frames.mean(axis=1, keepdims=True)
    spec = np.fft.rfft(frames, 2 * win, axis=1)
    ac = np.fft.irfft(spec * np.conj(spec), axis=1)[:, :win]
    k = lo + np.argmax(ac[:, lo:hi], axis=1)
    rows = np.arange(n)
    ac0 = ac[:, 0]
    strength = np.where(ac0 > 0, ac[rows, k] / np.where(ac0 > 0, ac0, 1.0), 0.0)
    voiced = (rms >= 0.06 * peak) & (strength > 0.45)
    # parabolic interpolation for a sub-sample lag
    a = ac[rows, np.maximum(k - 1, 0)]
    b = ac[rows, k]
    c = ac[rows, np.minimum(k + 1, win - 1)]
    d = a - 2 * b + c
    frac = np.where(d != 0, 0.5 * (a - c) / np.where(d != 0, d, 1.0), 0.0)
    f0 = np.where(voiced, sr / (k + np.clip(frac, -0.5, 0.5)), 0.0)
    # 5-frame median smoothing over voiced frames; drop 1-frame voiced blips
    sm = f0.copy()
    for i in range(n):
        seg = f0[max(0, i - 2): i + 3]
        v = seg[seg > 0]
        sm[i] = float(np.median(v)) if f0[i] > 0 and v.size >= 2 else 0.0
    return times, sm


def _epochs(x: np.ndarray, sr: int, times: np.ndarray, f0: np.ndarray) -> List[Tuple[int, int, bool]]:
    """Analysis marks: (sample, period, voiced). Voiced marks sit on waveform peaks one
    period apart; unvoiced stretches get marks every 5 ms."""
    marks: List[Tuple[int, int, bool]] = []
    if len(x) == 0:
        return marks

    def f0_at(s: int) -> float:
        if times.size == 0:
            return 0.0
        i = int(np.clip(np.searchsorted(times, s), 0, len(times) - 1))
        return float(f0[i])

    unv = int(HOP_S * sr)
    pos = 0
    while pos < len(x):
        f = f0_at(pos)
        if f <= 0:
            marks.append((pos, unv, False))
            pos += unv
            continue
        period = int(round(sr / f))
        lo, hi = max(0, pos - period // 2), min(len(x), pos + period // 2 + 1)
        if not marks or not marks[-1][2]:
            # entering a voiced stretch: lock onto the biggest peak of the first period
            lo, hi = pos, min(len(x), pos + period)
        else:
            lo = max(lo, marks[-1][0] + int(0.6 * period))
        if hi <= lo:
            pos += period
            continue
        p = lo + int(np.argmax(x[lo:hi]))
        marks.append((p, period, True))
        pos = p + period
    return marks


def psola(x: np.ndarray, sr: int, ratio: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """
    Return x with its pitch multiplied by ratio(t) (t = position 0..1 in the clip),
    same length. ratio(t) == 1 everywhere returns (almost) the input.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.size < int(0.04 * sr):
        return x.copy()
    times, f0 = track_f0(x, sr)
    if not np.any(f0 > 0):
        return x.copy()
    marks = _epochs(x, sr, times, f0)
    if len(marks) < 2:
        return x.copy()
    a_pos = np.array([m[0] for m in marks])
    y = np.zeros(len(x) + 2 * sr // 50)
    wsum = np.zeros_like(y)
    n = len(x)

    t_s = float(a_pos[0])
    while t_s < n:
        j = int(np.argmin(np.abs(a_pos - t_s)))
        pa, per, voiced = marks[j]
        half = max(2, per)
        lo, hi = max(0, pa - half), min(n, pa + half)
        seg = x[lo:hi]
        win = np.hanning(len(seg) + 2)[1:-1] if len(seg) > 2 else np.ones(len(seg))
        start = int(round(t_s)) - (pa - lo)
        if start >= 0 and start + len(seg) <= len(y):
            y[start:start + len(seg)] += seg * win
            wsum[start:start + len(seg)] += win
        if voiced:
            r = float(ratio(np.array([t_s / n]))[0])
            t_s += max(2.0, per / max(0.25, r))
        else:
            t_s += per
    y = y[:n]
    wsum = wsum[:n]
    ok = wsum > 1e-3
    out = x.copy()
    out[ok] = y[ok] / wsum[ok]
    return out


def flatten(x: np.ndarray, sr: int, keep: float = 0.3, target_hz: float = 0.0) -> np.ndarray:
    """Neutral word: keep only `keep` of the word's own pitch movement around its
    median (0 = monotone, 1 = unchanged), optionally centred on target_hz."""
    times, f0 = track_f0(np.asarray(x, dtype=np.float64), sr)
    v = f0[f0 > 0]
    if v.size < 3:
        return np.asarray(x, dtype=np.float64).copy()
    med = float(np.median(v))
    centre = target_hz or med
    tt = times / max(1, len(x))
    ff = np.where(f0 > 0, f0, med)

    def ratio(t: np.ndarray) -> np.ndarray:
        cur = np.interp(t, tt, ff)
        want = centre * (cur / med) ** keep
        return want / cur

    return psola(x, sr, ratio)


# ---- Sentence intonation ----

QUESTION_WORDS = frozenset({
    "ano", "anong", "sino", "sinong", "sinu-sino", "bakit", "saan", "saang", "kailan",
    "paano", "papaano", "ilan", "ilang", "alin", "aling", "kanino", "kaninong",
    "nasaan", "magkano", "gaano", "kumusta", "kamusta", "nino",
})


def sentence_kind(sentence: str, words: Sequence[str]) -> str:
    """'statement', 'wh' (question word first) or 'yesno' (ends with ? / has 'ba').
    One word alone is always neutral ('statement') unless it ends with '?'."""
    s = sentence.strip()
    asked = s.endswith("?")
    if len(words) <= 1:
        return "yesno" if asked else "statement"
    if words[0] in QUESTION_WORDS:
        return "wh"
    if asked or "ba" in words:
        return "yesno"
    return "statement"


def word_contours(kind: str, n_words: int) -> List[Callable[[np.ndarray], np.ndarray]]:
    """
    Pitch ratio per word (function of position 0..1 inside the word):
    - statement: gentle declination over the sentence (+3 % -> -3 %);
    - wh: the question word is raised (+14 %), then declination, the last word
      lifts slightly (+8 %) so it still sounds asked;
    - yesno: declination, then the last word rises to +24 %.
    """
    out: List[Callable[[np.ndarray], np.ndarray]] = []
    for i in range(n_words):
        pos = i / max(1, n_words - 1)
        base = 1.03 - 0.06 * pos
        last = i == n_words - 1
        if kind == "wh" and i == 0:
            out.append(lambda t, b=base: np.full_like(t, b * 1.14))
        elif kind == "wh" and last:
            out.append(lambda t, b=base: b * (1.0 + 0.08 * t))
        elif kind == "yesno" and last:
            out.append(lambda t, b=base: b * (1.0 + 0.24 * t ** 1.5))
        else:
            out.append(lambda t, b=base: np.full_like(t, b))
    return out


def split_sentences(text: str) -> List[Tuple[str, str]]:
    """[(sentence text, end punctuation)] keeping '?' so questions can be detected."""
    parts = re.split(r"([.!?\n]+)", text)
    out = []
    for i in range(0, len(parts), 2):
        s = parts[i]
        end = parts[i + 1] if i + 1 < len(parts) else ""
        if s.strip():
            out.append((s, end))
    return out
