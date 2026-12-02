"""Scanner: the Braille capital sign (dots 6) makes capital letters; others are lowercase."""

from __future__ import annotations

from brailce.modes.scanner_mode import ScannerMode


def _cell(ch, word=0, kind="char", cap=False):
    return {"char": ch, "kind": kind, "word_index": word, "line_index": 0, "capitalized": cap}


def test_capital_sign_marks_next_letter_only() -> None:
    cells = [_cell("^", kind="indicator"), _cell("M"), _cell("A"), _cell("R"), _cell("K", 0),
             _cell("A", 1), _cell("Y", 1)]
    assert ScannerMode._capital_flags(cells) == [False, True, False, False, False, False, False]
    assert ScannerMode._cased_text(cells) == "Mark ay"


def test_double_capital_sign_marks_whole_word() -> None:
    cells = [_cell("^", kind="indicator"), _cell("^", kind="indicator"), _cell("N"), _cell("B"),
             _cell("A"), _cell("H", 1), _cell("I", 1)]
    assert ScannerMode._cased_text(cells) == "NBA hi"


def test_no_capital_sign_is_lowercase() -> None:
    cells = [_cell("F"), _cell("I"), _cell("R"), _cell("S"), _cell("T"), _cell("E", 1), _cell("V", 1)]
    assert ScannerMode._cased_text(cells) == "first ev"


def test_decoder_capital_flag_is_respected() -> None:
    assert ScannerMode._cased_text([_cell("N", cap=True), _cell("O")]) == "No"
    # numbers and punctuation are untouched
    assert ScannerMode._cased_text([_cell("5", kind="digit"), _cell("?")]) == "5?"


def test_lone_key_letter_before_its_word_is_a_capital() -> None:
    """Map legend "k Kanluran": the key letter is shown as a capital too."""
    cells = [_cell("K"), _cell("^", 1, kind="indicator"), _cell("K", 1), _cell("A", 1), _cell("N", 1)]
    assert ScannerMode._cased_text(cells) == "K Kan"
    # a lone letter before a different or lowercase word stays lowercase
    assert ScannerMode._cased_text([_cell("A"), _cell("^", 1, kind="indicator"), _cell("B", 1), _cell("O", 1)]) == "a Bo"
    assert ScannerMode._cased_text([_cell("K"), _cell("K", 1), _cell("A", 1)]) == "k ka"
