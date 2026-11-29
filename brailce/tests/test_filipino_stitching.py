"""Offline Filipino sentence stitching: mid-sentence word forms, final-tone last word,
natural gaps, no silently dropped words, nothing written to the sentence cache."""

import os
import wave
from unittest.mock import patch

import numpy as np

from brailce.speech import filipino_engine as fe
from brailce.speech.filipino_engine import FilipinoEngine, get_filipino_mid_word_path

SR = fe.TARGET_SAMPLE_RATE


def _tone(path, freq, secs=0.25):
    t = np.arange(int(SR * secs)) / SR
    x = (8000 * np.sin(2 * np.pi * freq * t)).astype(np.int16)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(x.tobytes())


def _bank(tmp_path, words_final, words_mid):
    for i, w in enumerate(words_final):
        _tone(os.path.join(tmp_path, f"word_{w}.wav"), 300 + 40 * i)
    for i, w in enumerate(words_mid):
        _tone(os.path.join(tmp_path, "mid", f"{w}.wav"), 1500 + 40 * i)


def _dominant_freqs(path):
    """Frequency of each non-silent run in the stitched WAV (one per word)."""
    with wave.open(path) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(float)
    k = int(SR * 0.005)
    env = np.convolve(np.abs(x), np.ones(k) / k, mode="same")
    loud = env > 300
    runs, start = [], None
    for i, v in enumerate(loud):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start > SR * 0.05:
                runs.append(x[start:i])
            start = None
    if start is not None:
        runs.append(x[start:])
    out = []
    for r in runs:
        spec = np.abs(np.fft.rfft(r))
        out.append(np.fft.rfftfreq(len(r), 1 / SR)[np.argmax(spec)])
    return out


def test_mid_forms_inside_sentence_and_final_form_at_end(tmp_path):
    _bank(str(tmp_path), ["ang", "aso", "tumakbo"], ["ang", "aso", "tumakbo"])
    eng = FilipinoEngine()
    out = os.path.join(str(tmp_path), "s.wav")
    with patch("brailce.speech.filipino_engine._find_filipino_audio_dir", return_value=str(tmp_path)):
        assert get_filipino_mid_word_path("aso").endswith(os.path.join("mid", "aso.wav"))
        assert eng._play_offline_concatenated_sentence("Ang aso tumakbo.", out)
    freqs = _dominant_freqs(out)
    assert len(freqs) == 3
    assert freqs[0] > 1000 and freqs[1] > 1000      # mid forms for "ang", "aso"
    assert freqs[2] < 1000                          # final-tone recording for "tumakbo"


def test_words_have_short_gap_and_comma_gets_longer_pause(tmp_path):
    _bank(str(tmp_path), ["isa", "dalawa", "tatlo"], ["isa", "dalawa", "tatlo"])
    eng = FilipinoEngine()
    eng.comma_pause_ms = 200
    out = os.path.join(str(tmp_path), "s.wav")
    with patch("brailce.speech.filipino_engine._find_filipino_audio_dir", return_value=str(tmp_path)):
        assert eng._play_offline_concatenated_sentence("isa dalawa, tatlo", out)
    with wave.open(out) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    k = int(SR * 0.003)
    quiet = np.convolve(np.abs(x.astype(float)), np.ones(k) / k, mode="same") < 50
    gaps, run = [], 0
    started = False
    for q in quiet:
        if not q:
            if started and run:
                gaps.append(run / SR)
            started, run = True, 0
        elif started:
            run += 1
    gaps = [g for g in gaps if g > 0.01]
    assert len(gaps) == 2
    assert 0.02 <= gaps[0] <= 0.06                 # between words: short natural gap
    assert gaps[1] >= 0.18                          # at the comma: a real pause


def test_missing_word_uses_offline_voice_instead_of_being_dropped(tmp_path):
    _bank(str(tmp_path), ["ang", "lola"], ["ang"])
    eng = FilipinoEngine()
    filler = np.full(int(SR * 0.2), 5000.0)
    out = os.path.join(str(tmp_path), "s.wav")
    with patch("brailce.speech.filipino_engine._find_filipino_audio_dir", return_value=str(tmp_path)), \
         patch.object(eng, "_sherpa_word_clip", return_value=filler) as sherpa:
        assert eng._play_offline_concatenated_sentence("Ang aking lola.", out)
    sherpa.assert_called_once_with("aking")
    assert len(_dominant_freqs(out)) == 3


def test_offline_sentence_is_not_cached(tmp_path):
    _bank(str(tmp_path), ["ang", "aso"], ["ang"])
    eng = FilipinoEngine()
    with patch("brailce.speech.filipino_engine._find_filipino_audio_dir", return_value=str(tmp_path)), \
         patch("brailce.speech.filipino_engine.is_internet_available", return_value=False), \
         patch.object(eng, "_synthesize_sherpa_filipino", return_value=False) as mms, \
         patch("brailce.speech.filipino_engine.AudioDeviceCoordinator.play_wav_file", return_value=True) as play:
        assert eng.speak_filipino("Ang aso.") is True
    play.assert_called_once()
    mms.assert_not_called()                         # stitched Blessica came first
    assert not [f for f in os.listdir(str(tmp_path)) if f.startswith("sentence_")]


def test_last_word_uses_sentence_final_form_when_present(tmp_path):
    d = str(tmp_path)
    _bank(d, ["ang", "sagot", "pito"], ["ang", "sagot", "pito"])
    _tone(os.path.join(d, "end", "pito.wav"), 3000)
    eng = FilipinoEngine()
    out = os.path.join(d, "s.wav")
    with patch("brailce.speech.filipino_engine._find_filipino_audio_dir", return_value=d):
        assert eng._play_offline_concatenated_sentence("ang sagot pito.", out)
    freqs = _dominant_freqs(out)
    assert len(freqs) == 3
    assert abs(freqs[2] - 3000) < 50                 # end/pito.wav, not word_pito.wav


def test_pauses_are_even_although_clips_have_different_edge_silence(tmp_path):
    eng = FilipinoEngine()
    sr = SR
    t = np.arange(int(sr * 0.2)) / sr
    tone = 8000 * np.sin(2 * np.pi * 500 * t)
    pad = lambda ms: np.zeros(int(sr * ms / 1000))
    clips = {
        "isa": np.concatenate([pad(2), tone, pad(25)]),
        "dalawa": np.concatenate([pad(20), tone, pad(3)]),
        "tatlo": np.concatenate([pad(5), tone, pad(5)]),
    }
    out = os.path.join(str(tmp_path), "s.wav")
    with patch.object(eng, "_word_clip", side_effect=lambda w, sentence_final: eng._level_clip(clips[w].copy())):
        assert eng._play_offline_concatenated_sentence("isa dalawa tatlo", out)
    with wave.open(out) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(float)
    k = int(sr * 0.005)
    loud = np.convolve(np.abs(x), np.ones(k) / k, mode="same") > 8000 * 0.06 * 0.5
    edges = np.flatnonzero(np.diff(loud.astype(int)))
    gaps = [(edges[i + 1] - edges[i]) / sr for i in range(1, len(edges) - 1, 2)]
    assert len(gaps) == 2
    assert abs(gaps[0] - gaps[1]) < 0.006            # same pause between every two words


def test_offline_only_never_synthesizes_online(tmp_path):
    _bank(str(tmp_path), ["bakit", "nga", "ba"], ["bakit", "nga"])
    eng = FilipinoEngine()
    FilipinoEngine.offline_only = True
    try:
        with patch("brailce.speech.filipino_engine._find_filipino_audio_dir", return_value=str(tmp_path)), \
             patch("brailce.speech.filipino_engine.is_internet_available", return_value=True), \
             patch.object(eng, "synthesize_to_wav", return_value=True) as online, \
             patch("brailce.speech.filipino_engine.AudioDeviceCoordinator.play_wav_file", return_value=True):
            assert eng.speak_filipino("bakit nga ba") is True
        online.assert_not_called()
    finally:
        FilipinoEngine.offline_only = False
