"""
Test-suite wide settings.

Integration tests build a real BrailceApp. Without this, app.setup() opens the
computer's real USB webcam and leaves its OpenCV reader thread running, which on
Windows ends in "Windows fatal exception: access violation" dumps mid-run.
Tests that exercise the camera code mock it explicitly and are not affected.
"""

import os

os.environ.setdefault("BRAILCE_VISION_DRIVER", "simulated")

import pytest


@pytest.fixture(autouse=True)
def _filipino_online_allowed_by_default():
    """SpeechService.from_config() sets the class-wide FilipinoEngine.offline_only from
    config (True on the device). Reset it so one test's config does not leak into
    tests that exercise the online path."""
    from brailce.speech.filipino_engine import FilipinoEngine

    FilipinoEngine.offline_only = False
    yield
    FilipinoEngine.offline_only = False
