"""
Unit tests for Filipino Engine & Mode Toggle
"""

import os
from unittest.mock import MagicMock
import pytest

from brailce.speech.filipino_engine import (
    FilipinoEngine,
    filipino_to_phonetic,
    get_filipino_word_path,
    get_language_announcement_path,
    get_thinking_audio_path,
)
from brailce.modes.free_input import FreeInputMode
from brailce.modes.ai_assistant import AIAssistantMode
from brailce.ai.ollama_client import OllamaClient, FILIPINO_SYSTEM_PROMPT
from brailce.core.events import EventType, InputEvent


def test_filipino_to_phonetic():
    assert filipino_to_phonetic("mga bata") == "mang ah bah tah."
    assert filipino_to_phonetic("ng aso") == "nang ah soh."
    assert filipino_to_phonetic("bahay") == "bah heye."
    assert filipino_to_phonetic("ikaw") == "ee kow."


def test_filipino_word_path():
    path_aso = get_filipino_word_path("aso")
    assert path_aso is not None
    assert os.path.isfile(path_aso)

    path_nonexistent = get_filipino_word_path("supercalifragilistic")
    assert path_nonexistent is None


def test_language_announcement_path():
    path_fil = get_language_announcement_path("fil")
    assert path_fil is not None
    assert os.path.isfile(path_fil)

    path_en = get_language_announcement_path("en")
    assert path_en is not None
    assert os.path.isfile(path_en)


def test_free_input_language_toggle():
    app = MagicMock()
    app.state.text_buffer = ""
    app.state.ai_processing = False
    app.state.language = "en"
    app.config.get.return_value = True

    mode = FreeInputMode(app)
    assert mode.language == "en"

    # Type "FIL" and press ENTER
    app.state.text_buffer = "FIL"
    event_enter = InputEvent(event_type=EventType.ENTER_PRESSED)
    mode.handle_event(event_enter)

    assert mode.language == "fil"
    app.state.clear_buffer.assert_called()

    # Type "EN" and press ENTER
    app.state.text_buffer = "EN"
    mode.handle_event(event_enter)

    assert mode.language == "en"


def test_thinking_audio_path():
    p = get_thinking_audio_path()
    assert p is not None
    assert os.path.isfile(p)


def test_dedicated_language_toggle_event():
    app = MagicMock()
    app.state.language = "en"
    app.state.ai_processing = False
    mode = FreeInputMode(app)

    event_toggle = InputEvent(event_type=EventType.LANGUAGE_TOGGLE)
    mode.handle_event(event_toggle)
    app.toggle_language.assert_called_once()


def test_ai_assistant_filipino_offline_response():
    app = MagicMock()
    app.state.language = "fil"
    app.state.ai_query_buffer = "kumusta"
    app.state.get_ai_query.return_value = "kumusta"
    app.config.get.return_value = True

    mode = AIAssistantMode(app)
    mode._finish_processing = MagicMock()

    mode._process_query("kumusta")
    mode._finish_processing.assert_called_once()
    called_response = mode._finish_processing.call_args[0][0]
    assert "Mabuti naman ako" in called_response


def test_tagalog_number_conversion():
    from brailce.speech.filipino_engine import tagalog_number

    assert tagalog_number(0) == "sero"
    assert tagalog_number(7) == "pito"
    assert tagalog_number(10) == "sampu"
    assert tagalog_number(11) == "labing-isa"
    assert tagalog_number(14) == "labing-apat"
    assert tagalog_number(20) == "dalawampu"
    assert tagalog_number(21) == "dalawampu't isa"
    assert tagalog_number(100) == "isang daan"
    assert tagalog_number(114) == "isang daan at labing-apat"
    assert tagalog_number(999) == "siyam na daan at siyamnapu't siyam"


def test_normalize_for_sherpa_filipino():
    from brailce.speech.filipino_engine import normalize_for_sherpa_filipino

    res = normalize_for_sherpa_filipino("7 + 14 = 21")
    assert res == "pito dagdag labing-apat ay dalawampu't isa"

    res_math = normalize_for_sherpa_filipino("5 - 2 = 3.")
    assert res_math == "lima bawas dalawa ay tatlo"

    # Uppercase and punctuation stripping
    res_punct = normalize_for_sherpa_filipino("MAGANDANG UMAGA!")
    assert res_punct == "magandang umaga"


def test_filipino_numbers_use_linker_before_counted_noun():
    from brailce.speech.filipino_engine import filipino_numbers_to_words, filipino_speech_text

    assert filipino_numbers_to_words("May 3 pangkat ng 4.") == "May tatlong pangkat ng apat."
    assert filipino_numbers_to_words("sa 4 pangkat") == "sa apat na pangkat"
    assert filipino_numbers_to_words("May 7 araw") == "May pitong araw"
    assert filipino_numbers_to_words("May 10 daliri") == "May sampung daliri"
    assert filipino_numbers_to_words("Ang 25 na bata") == "Ang dalawampu't limang bata"
    assert filipino_numbers_to_words("may 1 na natira") == "may isang natira"
    # No linker before grammar words, operators or the end of a clause
    assert filipino_numbers_to_words("Ang 5 dagdagan ng 3 ay 8.") == "Ang lima dagdagan ng tatlo ay walo."
    assert filipino_numbers_to_words("6, 7, 8.") == "anim, pito, walo."
    assert filipino_numbers_to_words("2.5") == "dalawa punto lima"
    # Whole-sentence text keeps punctuation for natural phrasing
    assert filipino_speech_text("5 + 3 = 8.") == "lima dagdagan ng tatlo ay walo."


def test_normalize_for_sherpa_filipino_linker():
    from brailce.speech.filipino_engine import normalize_for_sherpa_filipino

    assert normalize_for_sherpa_filipino("May 3 pangkat ng 4.") == "may tatlong pangkat ng apat"
