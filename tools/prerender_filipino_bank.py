#!/usr/bin/env python3
"""
Pre-render the offline Filipino SENTENCE bank: whole sentences in the Blessica voice
(natural intonation, like option "C" of the listening test), so the device speaks
them offline instead of stitching word recordings.

Files: brailce/audio/filipino/sentences/<sentence_bank_key(sentence)>.mp3, the voice's
own MP3 (24 kHz mono, ~6 kB/s). FilipinoEngine looks a text up whole, then sentence
by sentence (split_filipino_sentences), so long Math explanations reuse sentences
such as "Kaya ang sagot ay 8.".

What is rendered (Filipino only):
- every spoken Filipino UI string without placeholders (brailce/i18n/strings.py);
- everyday Grade 1 sentences for Free Input / AI (tools/filipino_common_sentences.txt);
- Backspace feedback ("Binura ang letrang ey."), one per character;
- battery level and charging 0-100 %, volume 0-100 %;
- Math: every addition with a sum up to 100, every subtraction of numbers
  0-100 (every explanation sentence), multiplication 0-10 x 0-10,
  division of every 10x10 table product,
  and "Kaya ang sagot ay N." for N = 0..1000.

Needs internet + edge-tts + miniaudio (run on the PC). Existing files are skipped.

    python tools/prerender_filipino_bank.py --list      # count only
    python tools/prerender_filipino_bank.py             # render missing
    python tools/prerender_filipino_bank.py --workers 6
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Iterable, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from brailce.braille.arithmetic import SafeArithmetic  # noqa: E402
from brailce.i18n.fil_keys import DELETED_NAMES, get_filipino_deleted_sentence  # noqa: E402
from brailce.i18n.strings import STRINGS, get_string  # noqa: E402
from brailce.speech.filipino_engine import (  # noqa: E402
    SENTENCE_BANK_SUBDIR,
    decode_blessica_mp3,
    edge_blessica_mp3,
    sentence_bank_key,
    split_filipino_sentences,
)

BANK_DIR = os.path.join(ROOT, "brailce", "audio", "filipino", SENTENCE_BANK_SUBDIR)
ADD_SUB_MAX = 20
ANSWER_UP_TO_100 = 100
TABLE_MAX = 10
ANSWER_MAX = 1000


def ui_texts() -> List[str]:
    out = []
    for entry in STRINGS.values():
        t = (entry.get("fil") or "").strip()
        # Placeholders are rendered per value below; LCD-only labels are skipped
        if not t or "{" in t or "|" in t or "->" in t or t.startswith("["):
            continue
        out.append(t)
    return out


COMMON_SENTENCES = os.path.join(ROOT, "tools", "filipino_common_sentences.txt")


def common_texts() -> List[str]:
    """Everyday Grade 1 sentences typed in Free Input / AI (one per line)."""
    out = []
    with open(COMMON_SENTENCES, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                out.append(line)
    return out


def battery_texts() -> List[str]:
    out = []
    for n in range(0, 101):
        out.append(get_string("BATTERY_AT", "fil", bilang=n))
        out.append(get_string("BATTERY_CHARGING", "fil", bilang=n))
        out.append(get_string("VOLUME_ANNOUNCE", "fil", vol=n))
    return out


def math_texts() -> List[str]:
    exprs = []
    r = range(0, ADD_SUB_MAX + 1)
    exprs += [f"{a}+{b}" for a in r for b in r]
    exprs += [f"{a}-{b}" for a in r for b in r]
    # Answers up to 100 (owner: the highest Math answer is 100, like 10 x 10):
    # every sum <= 100 and every subtraction of numbers 0-100 (also "5 - 8",
    # which explains why it cannot be done in Grade 1).
    h = range(0, ANSWER_UP_TO_100 + 1)
    exprs += [f"{a}+{b}" for a in h for b in h if a + b <= ANSWER_UP_TO_100]
    exprs += [f"{a}-{b}" for a in h for b in h]
    t = range(0, TABLE_MAX + 1)
    exprs += [f"{a}*{b}" for a in t for b in t]
    exprs += [f"{b * q}/{b}" for b in range(1, TABLE_MAX + 1) for q in t]
    exprs += [f"{a}/0" for a in t]
    out = [SafeArithmetic.solve(e, "fil").explanation for e in exprs]
    out += [f"Kaya ang sagot ay {n}." for n in range(0, ANSWER_MAX + 1)]
    return out


def bank_sentences(texts: Iterable[str]) -> Dict[str, str]:
    """key -> sentence, one entry per distinct sentence."""
    out: Dict[str, str] = {}
    for text in texts:
        for s in split_filipino_sentences(text):
            out.setdefault(sentence_bank_key(s), s)
    return out


def render_one(key: str, sentence: str) -> str:
    path = os.path.join(BANK_DIR, key + ".mp3")
    tmp_wav = os.path.join(BANK_DIR, key + ".check.wav")
    last = None
    for attempt in range(4):
        try:
            data = edge_blessica_mp3(sentence, timeout=20.0)
            # Must decode cleanly on the device: check before keeping it
            if data and decode_blessica_mp3(data, tmp_wav):
                with open(path + ".part", "wb") as f:
                    f.write(data)
                os.replace(path + ".part", path)
                return ""
        except Exception as exc:  # network hiccup / throttling
            last = exc
        finally:
            if os.path.exists(tmp_wav):
                os.remove(tmp_wav)
        time.sleep(1.5 * (attempt + 1))
    return f"{sentence}  ({last})"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="only count")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    logging.disable(logging.CRITICAL)

    groups = {"UI": ui_texts(), "deleted": [get_filipino_deleted_sentence(c) for c in DELETED_NAMES], "common sentences": common_texts(),
              "battery/volume": battery_texts(), "math": math_texts()}
    all_sent: Dict[str, str] = {}
    for name, texts in groups.items():
        s = bank_sentences(texts)
        print(f"{name}: {len(texts)} texts, {len(s)} sentences")
        for k, v in s.items():
            all_sent.setdefault(k, v)
    os.makedirs(BANK_DIR, exist_ok=True)
    todo = {k: v for k, v in all_sent.items() if not os.path.isfile(os.path.join(BANK_DIR, k + ".mp3"))}
    print(f"total {len(all_sent)} sentences, {len(todo)} to render")
    if args.list or not todo:
        return 0

    failed, done = [], 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(render_one, k, v): k for k, v in todo.items()}
        for fut in as_completed(futs):
            err = fut.result()
            done += 1
            if err:
                failed.append(err)
            if done % 100 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)} (failed {len(failed)})", flush=True)
    for f in failed:
        print("  FAILED:", f)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
