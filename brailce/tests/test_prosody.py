"""Sentence intonation and TD-PSOLA pitch control for stitched Filipino speech."""

import numpy as np

from brailce.speech import prosody

SR = 22050


def _voice(f0, secs=0.4):
    """Glottal-pulse-like voiced signal at f0 Hz (pulse train through a resonance)."""
    n = int(SR * secs)
    x = np.zeros(n)
    x[:: int(round(SR / f0))] = 1.0
    t = np.arange(int(0.008 * SR)) / SR
    ring = np.exp(-t * 400) * np.sin(2 * np.pi * 700 * t)
    return 8000 * np.convolve(x, ring)[:n]


def _median_f0(x):
    _, f0 = prosody.track_f0(x, SR)
    return float(np.median(f0[f0 > 0]))


def test_track_f0_finds_the_pitch():
    assert abs(_median_f0(_voice(180)) - 180) < 4


def test_psola_raises_pitch_and_keeps_length():
    x = _voice(180)
    y = prosody.psola(x, SR, lambda t: np.full_like(t, 1.2))
    assert len(y) == len(x)
    assert abs(_median_f0(y) - 216) < 8


def test_psola_rising_contour_rises():
    x = _voice(180, secs=0.6)
    y = prosody.psola(x, SR, lambda t: 1.0 + 0.3 * t)
    _, f0 = prosody.track_f0(y, SR)
    v = f0[f0 > 0]
    assert v[-5:].mean() > v[:5].mean() * 1.15


def test_flatten_centres_on_target():
    x = _voice(200)
    assert abs(_median_f0(prosody.flatten(x, SR, keep=0.3, target_hz=180)) - 180) < 6


def test_sentence_kinds():
    k = prosody.sentence_kind
    assert k("ano", ["ano"]) == "statement"                 # one word: neutral
    assert k("ano?", ["ano"]) == "yesno"
    assert k("ano ang braille", ["ano", "ang", "braille"]) == "wh"
    assert k("bakit nga ba mahal kita", ["bakit", "nga", "ba", "mahal", "kita"]) == "wh"
    assert k("kumain ka na ba", ["kumain", "ka", "na", "ba"]) == "yesno"
    assert k("kumain ka na?", ["kumain", "ka", "na"]) == "yesno"
    assert k("ang aso ay tumakbo", ["ang", "aso", "ay", "tumakbo"]) == "statement"


def test_contours():
    t = np.linspace(0, 1, 5)
    wh = prosody.word_contours("wh", 3)
    assert np.all(wh[0](t) > 1.1)                           # question word stressed
    yn = prosody.word_contours("yesno", 3)
    assert yn[-1](t)[-1] > 1.15 and yn[-1](t)[0] < 1.05     # last word rises


def test_split_sentences_keeps_question_mark():
    assert prosody.split_sentences("Ano ito? Aso ito.") == [("Ano ito", "?"), (" Aso ito", ".")]
