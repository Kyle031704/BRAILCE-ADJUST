#!/usr/bin/env python3
"""
Build the in-sentence Filipino word banks used for offline sentences:
brailce/audio/filipino/mid/<slug>.wav (--form mid) and end/<slug>.wav (--form end).

Why: the word bank (word_<slug>.wav) records every word as its own sentence ("aso."),
so each clip ends with a falling, sentence-final tone. Stitching those together for an
offline sentence sounds like a list of separate words. Here every word is recorded
INSIDE a sentence, with the same Blessica voice:

    "Sabihin mo ito, <word>, para sa iyo."

and cut out using Edge-TTS word-boundary timing (cut at the quietest point just
outside the word). The comma gives clean silence on both sides and a continuing
(non-final) intonation, which is how a word sounds in the middle of a sentence.
The end form is the word at the end of a sentence, "Ito ay para sa iyo, <word>.":
same speaking register as the mid form (~180 Hz falling to ~140 Hz), while the
isolated word_<slug>.wav recordings sit ~6 semitones higher (~240 Hz) and made the
last word of every offline sentence jump up ("Kaya ang sagot ay PITO").
FilipinoEngine stitches mid forms and the end form for the last word of a sentence.

Loudness: active RMS matched to the word bank median, peak <= 30000, no padding
(the engine adds the gaps). Words that already have a mid form are skipped.
Needs internet (run on the PC), then commit the files and pull on the Pi.

    python tools/build_filipino_mid_words.py                # all bank words missing a mid form
    python tools/build_filipino_mid_words.py --form end     # all bank words missing an end form
    python tools/build_filipino_mid_words.py aso bahay      # only these words
    python tools/build_filipino_mid_words.py --force        # rebuild all
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import os
import sys
import wave
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
FIL_DIR = os.path.join(ROOT, "brailce", "audio", "filipino")
MID_DIR = os.path.join(FIL_DIR, "mid")
FORM_DIRS = {"mid": MID_DIR, "end": os.path.join(FIL_DIR, "end")}
VOICE = "fil-PH-BlessicaNeural"
SR = 22050
CARRIER = "Sabihin mo ito, {word}, para sa iyo."
CARRIERS = {"mid": CARRIER, "end": "Ito ay para sa iyo, {word}."}


def spoken_forms() -> Dict[str, str]:
    """slug -> text to speak. Slugs drop apostrophes ('dalawamput'), so restore the
    written number forms ("dalawampu't") from the Tagalog number speller."""
    from brailce.speech.filipino_engine import _with_linker, tagalog_number

    out: Dict[str, str] = {}
    for n in range(0, 1000):
        for phrase in (tagalog_number(n), _with_linker(tagalog_number(n))):
            for tok in phrase.split():
                if "'" in tok:
                    out[tok.replace("'", "")] = tok
    return out


def bank_slugs() -> List[str]:
    return sorted(os.path.basename(f)[5:-4] for f in glob.glob(os.path.join(FIL_DIR, "word_*.wav")))


def bank_target_rms() -> float:
    vals = []
    for f in glob.glob(os.path.join(FIL_DIR, "word_*.wav")):
        with wave.open(f, "rb") as w:
            x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(float)
        a = x[np.abs(x) > 500]
        if a.size:
            vals.append(float(np.sqrt((a ** 2).mean())))
    return float(np.median(vals)) if vals else 3950.0


def _quietest(x: np.ndarray, lo: int, hi: int, win: int) -> int:
    """Centre of the lowest-energy window in x[lo:hi]."""
    lo, hi = max(0, lo), min(len(x) - win, hi)
    if hi <= lo:
        return max(0, min(len(x), lo))
    best, best_e = lo, None
    for i in range(lo, hi, max(1, win // 4)):
        e = float(np.mean(x[i:i + win] ** 2))
        if best_e is None or e < best_e:
            best, best_e = i + win // 2, e
    return best


def cut_word(x: np.ndarray, start_s: float, dur_s: float) -> np.ndarray:
    """Cut the word between word-boundary times, moving each edge to the quietest
    10 ms just outside the word (never inside it, so short words like 'ay' survive)."""
    win = int(0.01 * SR)
    s, e = int(start_s * SR), int((start_s + dur_s) * SR)
    s = _quietest(x, s - int(0.08 * SR), s, win)
    e = _quietest(x, e, e + int(0.12 * SR), win)
    seg = x[s:e].copy()
    if seg.size == 0:
        return seg
    nz = np.where(np.abs(seg) > max(120.0, float(np.abs(seg).max()) * 0.02))[0]
    if nz.size:
        trimmed = seg[max(0, nz[0] - int(0.01 * SR)): nz[-1] + int(0.01 * SR)]
        if len(trimmed) >= 0.6 * dur_s * SR:
            seg = trimmed
    return seg


def finish(seg: np.ndarray, target_rms: float) -> np.ndarray:
    a = seg[np.abs(seg) > 500]
    if a.size:
        seg = seg * (target_rms / float(np.sqrt((a ** 2).mean())))
    peak = float(np.abs(seg).max()) if seg.size else 0.0
    if peak > 30000:
        seg = seg * (30000.0 / peak)
    fade = min(int(SR * 0.006), len(seg) // 6)
    if fade > 1:
        seg[:fade] *= 0.5 * (1 - np.cos(np.linspace(0, np.pi, fade)))
        seg[-fade:] *= 0.5 * (1 + np.cos(np.linspace(0, np.pi, fade)))
    return np.clip(np.round(seg), -32767, 32767).astype(np.int16)


async def synth_word(word: str, form: str = "mid") -> Optional[np.ndarray]:
    import edge_tts
    import miniaudio

    text = CARRIERS[form].format(word=word)
    for attempt in range(3):
        try:
            audio, bounds = bytearray(), []
            async for ch in edge_tts.Communicate(text, VOICE, boundary="WordBoundary").stream():
                if ch["type"] == "audio":
                    audio.extend(ch["data"])
                elif ch["type"] == "WordBoundary":
                    bounds.append((ch["text"], ch["offset"] / 1e7, ch["duration"] / 1e7))
            if not audio:
                raise RuntimeError("empty audio")
            dec = miniaudio.decode(bytes(audio), nchannels=1, sample_rate=SR)
            x = np.array(dec.samples, dtype=np.float64)
            # The target is the word after "ito" (the 4th boundary); match by text when possible.
            want = word.lower().strip(".,")
            hits = [i for i, b in enumerate(bounds) if b[0].lower().strip(".,") == want]
            # mid: the match right after "Sabihin mo ito," (position 3), not a carrier word
            # ("sabihin", "mo", "ito" are in the carrier too); end: the last match.
            if form == "end":
                idx = hits[-1] if hits else None
            else:
                idx = min(hits, key=lambda i: abs(i - 3)) if hits else None
            if idx is None and form == "end" and bounds:
                idx = len(bounds) - 1
            if idx is None:
                after = [i for i, b in enumerate(bounds) if b[0].lower().strip(".,") == "ito"]
                idx = after[0] + 1 if after and after[0] + 1 < len(bounds) else None
            if idx is None:
                raise RuntimeError(f"word not found in boundaries: {bounds}")
            seg = cut_word(x, bounds[idx][1], bounds[idx][2])
            if seg.size < int(0.04 * SR):
                raise RuntimeError("cut too short")
            return seg
        except Exception as exc:  # network hiccup / odd boundary: retry
            last = exc
            await asyncio.sleep(0.7 * (attempt + 1))
    print(f"  failed {word!r}: {last}")
    return None


async def run(slugs: List[str], target_rms: float, form: str = "mid") -> Tuple[List[str], List[str]]:
    sem = asyncio.Semaphore(4)
    forms = spoken_forms()
    done, failed = [], []

    async def one(slug: str) -> None:
        async with sem:
            seg = await synth_word(forms.get(slug, slug), form)
        if seg is None:
            failed.append(slug)
            return
        path = os.path.join(FORM_DIRS[form], f"{slug}.wav")
        tmp = path + ".part"
        with wave.open(tmp, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(finish(seg, target_rms).tobytes())
        os.replace(tmp, path)
        done.append(slug)

    await asyncio.gather(*(one(s) for s in slugs))
    return sorted(done), sorted(failed)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("words", nargs="*", help="only these words (default: the whole word bank)")
    ap.add_argument("--force", action="store_true", help="rebuild existing forms")
    ap.add_argument("--form", choices=sorted(FORM_DIRS), default="mid", help="mid (default) or end")
    args = ap.parse_args()

    out_dir = FORM_DIRS[args.form]
    os.makedirs(out_dir, exist_ok=True)
    slugs = [w.lower().replace("'", "") for w in args.words] or bank_slugs()
    if not args.force:
        slugs = [s for s in slugs if not os.path.isfile(os.path.join(out_dir, f"{s}.wav"))]
    print(f"{len(slugs)} {args.form} word forms to build.")
    if not slugs:
        return 0
    done, failed = asyncio.run(run(slugs, bank_target_rms(), args.form))
    print(f"Built {len(done)}; failed {len(failed)}{': ' + ', '.join(failed) if failed else ''}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
