"""USB headphones / USB speaker take over from the built-in speaker when plugged in."""

from __future__ import annotations

import sys

import pytest

import brailce.speech.audio_device as audio_device
from brailce.speech.audio_device import AudioDeviceCoordinator


@pytest.fixture
def wav(tmp_path):
    path = tmp_path / "a.wav"
    path.write_bytes(b"RIFF0000WAVE")
    return str(path)


@pytest.fixture
def calls(monkeypatch):
    made = []

    def fake_run(cls, cmd, owner, timeout):
        made.append(cmd)
        return True

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(AudioDeviceCoordinator, "_run_aplay", classmethod(fake_run))
    monkeypatch.setattr(AudioDeviceCoordinator, "prefer_usb", True)
    return made


def test_usb_plugged_in_plays_original_file_on_usb(monkeypatch, wav, calls) -> None:
    monkeypatch.setattr(audio_device, "_playback_cards", lambda: ("1", "2"))
    assert AudioDeviceCoordinator.play_wav_file(wav)
    assert calls == [["aplay", "-D", "plughw:2,0", "-q", wav]]
    assert audio_device._find_best_alsa_device() == "plughw:2,0"


def test_no_usb_uses_built_in_speaker(monkeypatch, wav, calls) -> None:
    monkeypatch.setattr(audio_device, "_playback_cards", lambda: ("1", None))
    assert AudioDeviceCoordinator.play_wav_file(wav)
    assert calls[0][:2] == ["aplay", "-q"]
    assert audio_device._find_best_alsa_device() == "plughw:1,0"


def test_usb_preference_off(monkeypatch, wav, calls) -> None:
    monkeypatch.setattr(audio_device, "_playback_cards", lambda: ("1", "2"))
    monkeypatch.setattr(AudioDeviceCoordinator, "prefer_usb", False)
    assert AudioDeviceCoordinator.play_wav_file(wav)
    assert calls[0][:2] == ["aplay", "-q"]
    assert audio_device._find_best_alsa_device() == "plughw:1,0"
