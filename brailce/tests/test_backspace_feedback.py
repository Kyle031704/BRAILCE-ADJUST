"""
Backspace says which character it removed: "a, deleted" (English) and
one whole sentence "Binura ang letrang ey." (Filipino).
"""

from __future__ import annotations

from unittest.mock import MagicMock

from brailce.i18n.fil_keys import DELETED_NAMES, get_filipino_deleted_sentence
from brailce.speech.filipino_engine import get_filipino_word_path, get_sentence_bank_mp3, sentence_bank_key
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


def test_english_says_letter_then_deleted():
    service, engine = _english_service()
    service.speak_deleted("A")
    assert engine.spoken_items == ["a.", "deleted."]


def test_english_digit_operator_and_space():
    service, engine = _english_service()
    for ch in ("1", "+", " "):
        service.speak_deleted(ch)
    assert engine.spoken_items == ["one.", "deleted.", "plus.", "deleted.", "space.", "deleted."]


def test_filipino_says_one_whole_sentence():
    service, fil = _filipino_service()
    service.speak_deleted("A")
    calls = [(c[0], c.args[0]) for c in fil.mock_calls if c[0] in ("enqueue_text", "enqueue_character")]
    assert calls == [("enqueue_text", "Binura ang letrang ey.")]


def test_filipino_space():
    service, fil = _filipino_service()
    service.speak_deleted(" ")
    texts = [c.args[0] for c in fil.mock_calls if c[0] == "enqueue_text"]
    assert texts == ["Binura ang space."]
    assert not [c for c in fil.mock_calls if c[0] == "enqueue_character"]


def test_filipino_words_have_recordings():
    # Spoken from the offline word bank, not the deeper MMS fallback voice
    for char in DELETED_NAMES:
        assert get_sentence_bank_mp3(get_filipino_deleted_sentence(char)), char
    keys = {sentence_bank_key(get_filipino_deleted_sentence(c)) for c in DELETED_NAMES}
    assert len(keys) == len(DELETED_NAMES)
    # Fallback words
    assert get_filipino_word_path("binura.")
    assert get_filipino_word_path("ispeys.")


def test_replay_repeats_the_whole_feedback():
    service, fil = _filipino_service()
    service.speak_deleted("B")
    fil.reset_mock()
    service.replay_last_utterance()
    calls = [(c[0], c.args[0]) for c in fil.mock_calls if c[0] in ("enqueue_text", "enqueue_character")]
    assert calls == [("enqueue_text", "Binura ang letrang bi.")]


def test_completed_text_only_stays_silent():
    engine = MockEngine()
    service = SpeechService(character_engine=engine, text_engine=engine, behavior="completed_text_only")
    service.speak_deleted("A")
    assert engine.spoken_items == []
