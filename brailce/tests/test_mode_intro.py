"""Mode announcements: instruction only the first time, never blocking the keypad."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from brailce.core.state import AppMode
from brailce.speech.service import SpeechService
from brailce.tests.test_speech_service import MockEngine


def _service(lang: str, setting: str = "first_time") -> tuple[SpeechService, MagicMock]:
    service = SpeechService(character_engine=MockEngine(), text_engine=MockEngine())
    service.language = lang
    service._mode_intro_setting = setting
    fil = MagicMock()
    service._filipino_engine = fil
    service._english_phrase_wav = lambda text, name: None
    return service, fil


def test_filipino_instruction_only_first_time() -> None:
    service, _ = _service("fil")
    first = service.speak_mode_intro(AppMode.MATH, interrupt=False)
    second = service.speak_mode_intro(AppMode.MATH, interrupt=False)
    assert first.startswith("Matematika.") and "Mag-type" in first
    assert second == "Matematika"


def test_each_mode_gets_its_instruction_once() -> None:
    service, _ = _service("en")
    said = [service.speak_mode_intro(m, interrupt=False)
            for m in (AppMode.FREE_INPUT, AppMode.MATH, AppMode.FREE_INPUT, AppMode.MATH)]
    assert said == ["Free Input Mode. Type letters and words.",
                    "Math Mode. Type numbers and operators.",
                    "Free Input Mode", "Math Mode"]


@pytest.mark.parametrize("setting,expected", [("always", "Math Mode. Type numbers and operators."),
                                              ("name_only", "Math Mode")])
def test_settings(setting, expected) -> None:
    service, _ = _service("en", setting)
    service.speak_mode_intro(AppMode.MATH, interrupt=False)
    assert service.speak_mode_intro(AppMode.MATH, interrupt=False) == expected


def test_intro_is_queued_not_played_in_place(monkeypatch) -> None:
    """Playing the intro in place blocked the keypad, so Space+Enter could not switch
    to the next mode until it finished."""
    service, fil = _service("fil")
    played = []
    monkeypatch.setattr("brailce.speech.audio_device.AudioDeviceCoordinator.play_wav_file",
                        lambda *a, **k: played.append(a) or True)
    service.speak_mode_intro(AppMode.SCANNER, interrupt=False)
    assert played == []
    assert [c[0] for c in fil.mock_calls if c[0] in ("enqueue_wav", "enqueue_text")]
