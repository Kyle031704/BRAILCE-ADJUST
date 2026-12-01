"""
Backspace says which character it removed: "binura, h" (Filipino) / "deleted, h"
(English), as ONE short joined clip whose letter part is the same recording that
plays when that letter is typed.
"""

from __future__ import annotations

import wave
from unittest.mock import MagicMock

from brailce.speech.clip_join import join_clips
from brailce.speech.filipino_engine import get_filipino_character_path, get_filipino_word_path
from brailce.speech.service import SpeechService
from brailce.tests.test_speech_service import MockEngine


def _english_service() -> tuple[SpeechService, MockEngine]:
    engine = MockEngine("Piper (Mock)")
    return SpeechService(character_engine=engine, text_engine=engine), engine


def _filipino_service() -> tuple[SpeechService, MagicMock]:
    service = SpeechService(character_engine=MockEngine(), text_engine=MockEngine())
    service.language = "fil"
    fil = MagicMock()
    service._filipino_engine = fil
    return service, fil


def _seconds(path: str) -> float:
    with wave.open(path, "rb") as w:
        return w.getnframes() / w.getframerate()


def test_english_without_recordings_says_deleted_then_letter():
    service, engine = _english_service()
    for ch in ("A", "1", " "):
        service.speak_deleted(ch)
    assert engine.spoken_items == ["deleted.", "a.", "deleted.", "one.", "deleted.", "space."]


def test_filipino_plays_one_joined_clip():
    service, fil = _filipino_service()
    service.speak_deleted("h")
    wavs = [c.args[0] for c in fil.mock_calls if c[0] == "enqueue_wav"]
    assert len(wavs) == 1
    assert not [c for c in fil.mock_calls if c[0] in ("enqueue_text", "enqueue_character")]
    # Same letter recording as typing, joined after "binura", quicker than both played whole
    word, char = get_filipino_word_path("binura"), get_filipino_character_path("H")
    assert wavs[0] == join_clips([word, char])
    assert _seconds(wavs[0]) < _seconds(word) + _seconds(char)


def test_filipino_letters_sound_like_typing():
    # V and E use the typing recordings (no separate "vye" / "ey" sentence)
    service, fil = _filipino_service()
    for ch in ("V", "E", "5", "+", " "):
        service.speak_deleted(ch)
    wavs = [c.args[0] for c in fil.mock_calls if c[0] == "enqueue_wav"]
    assert len(wavs) == 5 and len(set(wavs)) == 5


def test_filipino_falls_back_when_a_recording_is_missing(monkeypatch):
    service, fil = _filipino_service()
    monkeypatch.setattr("brailce.speech.clip_join.join_clips", lambda paths, **k: None)
    service.speak_deleted("A")
    names = [c[0] for c in fil.mock_calls if c[0] in ("enqueue_text", "enqueue_character", "enqueue_wav")]
    assert "enqueue_character" in names


def test_replay_repeats_the_whole_feedback():
    service, fil = _filipino_service()
    service.speak_deleted("B")
    first = [c.args[0] for c in fil.mock_calls if c[0] == "enqueue_wav"]
    fil.reset_mock()
    service.replay_last_utterance()
    assert [c.args[0] for c in fil.mock_calls if c[0] == "enqueue_wav"] == first


def test_completed_text_only_stays_silent():
    engine = MockEngine()
    service = SpeechService(character_engine=engine, text_engine=engine, behavior="completed_text_only")
    service.speak_deleted("A")
    assert engine.spoken_items == []
