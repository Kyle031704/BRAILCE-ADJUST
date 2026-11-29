"""
Backspace says which character it removed: "deleted, a" (English) and
"binura, ey" (Filipino), in that order, on one queue per language.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from brailce.speech.filipino_engine import get_filipino_word_path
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


def test_english_says_deleted_then_letter():
    service, engine = _english_service()
    service.speak_deleted("A")
    assert engine.spoken_items == ["deleted.", "a."]


def test_english_digit_operator_and_space():
    service, engine = _english_service()
    for ch in ("1", "+", " "):
        service.speak_deleted(ch)
    assert engine.spoken_items == ["deleted.", "one.", "deleted.", "plus.", "deleted.", "space."]


def test_filipino_says_binura_then_letter_on_the_filipino_queue():
    service, fil = _filipino_service()
    service.speak_deleted("A")
    calls = [(c[0], c.args[0]) for c in fil.mock_calls if c[0] in ("enqueue_text", "enqueue_character")]
    assert calls == [("enqueue_text", "binura."), ("enqueue_character", "A")]


def test_filipino_space_is_ispeys():
    service, fil = _filipino_service()
    service.speak_deleted(" ")
    texts = [c.args[0] for c in fil.mock_calls if c[0] == "enqueue_text"]
    assert texts == ["binura.", "ispeys."]
    assert not [c for c in fil.mock_calls if c[0] == "enqueue_character"]


def test_filipino_words_have_recordings():
    # Spoken from the offline word bank, not the deeper MMS fallback voice
    assert get_filipino_word_path("binura.")
    assert get_filipino_word_path("ispeys.")


def test_replay_repeats_the_whole_feedback():
    service, fil = _filipino_service()
    service.speak_deleted("B")
    fil.reset_mock()
    service.replay_last_utterance()
    calls = [(c[0], c.args[0]) for c in fil.mock_calls if c[0] in ("enqueue_text", "enqueue_character")]
    assert calls == [("enqueue_text", "binura."), ("enqueue_character", "B")]


def test_completed_text_only_stays_silent():
    engine = MockEngine()
    service = SpeechService(character_engine=engine, text_engine=engine, behavior="completed_text_only")
    service.speak_deleted("A")
    assert engine.spoken_items == []
