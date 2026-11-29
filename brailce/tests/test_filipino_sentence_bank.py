"""
Offline Filipino sentence bank (audio/filipino/sentences/<key>.mp3): whole
sentences in the natural Blessica voice, found whole or sentence by sentence.
"""

from __future__ import annotations

import os
import wave

import numpy as np
import pytest

import brailce.speech.filipino_engine as fe
from brailce.speech.filipino_engine import (
    FilipinoEngine,
    sentence_bank_key,
    split_filipino_sentences,
)


def _write_tone(path: str, seconds: float = 0.4, freq: float = 220.0) -> None:
    sr = fe.TARGET_SAMPLE_RATE
    t = np.arange(int(sr * seconds)) / sr
    x = (np.sin(2 * np.pi * freq * t) * 6000).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(x.tobytes())


@pytest.fixture
def fake_bank(tmp_path, monkeypatch):
    """A bank holding the given sentences; 'decoding' writes a tone WAV."""
    bank = {}

    def _get(text):
        return bank.get(sentence_bank_key(text))

    def _decode(data, out_wav_path):
        _write_tone(out_wav_path)
        return True

    monkeypatch.setattr(fe, "get_sentence_bank_mp3", _get)
    monkeypatch.setattr(fe, "decode_blessica_mp3", _decode)
    monkeypatch.setattr(fe, "_RUNTIME_SENTENCE_DIR", str(tmp_path / "runtime"))
    monkeypatch.setattr(FilipinoEngine, "offline_only", True)

    def add(sentence):
        p = tmp_path / (sentence_bank_key(sentence) + ".mp3")
        p.write_bytes(b"mp3")
        bank[sentence_bank_key(sentence)] = str(p)

    return add


def test_split_keeps_punctuation():
    assert split_filipino_sentences("Ang 5 dagdagan ng 3 ay 8. Kaya ang sagot ay 8.") == [
        "Ang 5 dagdagan ng 3 ay 8.",
        "Kaya ang sagot ay 8.",
    ]
    assert split_filipino_sentences("Ano ito? Aso!\nSalamat") == ["Ano ito?", "Aso!", "Salamat"]


def test_key_ignores_case_spacing_and_punctuation():
    assert sentence_bank_key("Kaya ang sagot ay 8.") == sentence_bank_key("kaya  ang sagot ay 8")


def test_numbers_are_part_of_the_key():
    assert sentence_bank_key("Kaya ang sagot ay 8.") != sentence_bank_key("Kaya ang sagot ay 9.")


def test_whole_text_from_bank(fake_bank):
    fake_bank("80 na porsyento na ang natitira.")
    path = FilipinoEngine()._resolve_audio("80 na porsyento na ang natitira.")
    assert path and os.path.isfile(path)
    assert os.path.basename(path) == sentence_bank_key("80 na porsyento na ang natitira.") + ".wav"


def test_every_sentence_from_bank_is_joined(fake_bank):
    fake_bank("Ang 5 dagdagan ng 3 ay 8.")
    fake_bank("Kaya ang sagot ay 8.")
    path = FilipinoEngine()._resolve_audio("Ang 5 dagdagan ng 3 ay 8. Kaya ang sagot ay 8.")
    assert path and os.path.basename(path).startswith("join_")
    with wave.open(path) as wf:
        seconds = wf.getnframes() / wf.getframerate()
    assert seconds > 0.8  # two clips + a sentence pause


def test_partly_banked_text_stitches_the_rest(fake_bank, monkeypatch):
    fake_bank("Kaya ang sagot ay 68.")
    stitched = []

    def _stitch(self, sentence, out):
        stitched.append(sentence)
        _write_tone(out, freq=330.0)
        return True

    monkeypatch.setattr(FilipinoEngine, "_play_offline_concatenated_sentence", _stitch)
    path = FilipinoEngine()._resolve_audio("Ang 23 dagdagan ng 45 ay 68. Kaya ang sagot ay 68.")
    assert path and os.path.basename(path).startswith("join_")
    assert stitched == ["Ang 23 dagdagan ng 45 ay 68."]


def test_nothing_banked_returns_none(fake_bank):
    assert FilipinoEngine()._resolve_audio("Hindi ito nasa bank. Ito rin.") is None


def test_offline_device_never_tries_the_online_voice(monkeypatch):
    from brailce.speech.service import SpeechService
    from brailce.tests.test_speech_service import MockEngine

    monkeypatch.setattr(FilipinoEngine, "offline_only", True)

    def _boom(*a, **k):
        raise AssertionError("online voice used while offline-only")

    import edge_tts
    monkeypatch.setattr(edge_tts, "Communicate", _boom)
    service = SpeechService(character_engine=MockEngine(), text_engine=MockEngine())
    assert service._speak_neural_female("Isang bagong pangungusap na wala sa cache 12345.") is False


def test_bank_files_decode_if_present():
    """Real bank (rendered on the PC): a few files decode to normal-length WAVs."""
    bank_dir = os.path.join(fe._find_filipino_audio_dir(), fe.SENTENCE_BANK_SUBDIR)
    files = sorted(f for f in os.listdir(bank_dir) if f.endswith(".mp3"))[:3] if os.path.isdir(bank_dir) else []
    if not files:
        pytest.skip("sentence bank not rendered")
    for f in files:
        with open(os.path.join(bank_dir, f), "rb") as fh:
            data = fh.read()
        out = os.path.join(fe._RUNTIME_SENTENCE_DIR, "test_" + f[:-4] + ".wav")
        os.makedirs(fe._RUNTIME_SENTENCE_DIR, exist_ok=True)
        assert fe.decode_blessica_mp3(data, out)
        with wave.open(out) as wf:
            assert wf.getframerate() == fe.TARGET_SAMPLE_RATE and wf.getnchannels() == 1
            assert 0.5 < wf.getnframes() / wf.getframerate() < 30
        os.remove(out)
