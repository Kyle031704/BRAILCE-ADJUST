"""
Brailce Mode – Free Input (Stub)
===================================

STUB for Phase 1 — full implementation in Phase 4.

Free Input Mode allows the user to press dedicated character buttons
and receive immediate audible feedback for each character.

Pipeline per key press:
    CHARACTER_PRESSED → Braille lookup → buffer update →
    display update → speech → logging
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

from brailce.core.events import AppMode, EventType, InputEvent
from brailce.modes.base_mode import BaseMode
from brailce.speech.normalizer import prepare_spoken_word

if TYPE_CHECKING:
    from brailce.core.app import BrailceApp
    from brailce.speech.filipino_engine import FilipinoEngine

logger = logging.getLogger(__name__)


# Grade 1 Braille / UEB: Letters A-J correspond directly to numbers 1-0 under the # indicator
BRAILLE_LETTER_TO_NUMBER = {
    "A": ("1", "one", "⠁", "Dots 1", "● ○\n○ ○\n○ ○"),
    "B": ("2", "two", "⠃", "Dots 1-2", "● ○\n● ○\n○ ○"),
    "C": ("3", "three", "⠉", "Dots 1-4", "● ●\n○ ○\n○ ○"),
    "D": ("4", "four", "⠙", "Dots 1-4-5", "● ●\n○ ●\n○ ○"),
    "E": ("5", "five", "⠑", "Dots 1-5", "● ○\n○ ●\n○ ○"),
    "F": ("6", "six", "⠋", "Dots 1-2-4", "● ●\n● ○\n○ ○"),
    "G": ("7", "seven", "⠛", "Dots 1-2-4-5", "● ●\n● ●\n○ ○"),
    "H": ("8", "eight", "⠓", "Dots 1-2-5", "● ○\n● ●\n○ ○"),
    "I": ("9", "nine", "⠊", "Dots 2-4", "○ ●\n● ○\n○ ○"),
    "J": ("0", "zero", "⠚", "Dots 2-4-5", "○ ●\n● ●\n○ ○"),
}


class FreeInputMode(BaseMode):
    """
    Free Input Mode – character-by-character input with immediate feedback.
    Supports '#' number sign to switch between letter and number input.
    """

    def __init__(self, app: "BrailceApp") -> None:
        super().__init__(app)
        self._filipino_engine: Optional[FilipinoEngine] = None
        # Last word (Space) or sentence (Enter) that was spoken, for Fn + Enter
        self._last_spoken: str = ""

    @property
    def language(self) -> str:
        return self.state.language

    @language.setter
    def language(self, val: str) -> None:
        self.state.language = val

    @property
    def filipino_engine(self) -> FilipinoEngine:
        if self._filipino_engine is None:
            from brailce.speech.filipino_engine import FilipinoEngine
            self._filipino_engine = FilipinoEngine(fallback_speech=self.app.speech)
        return self._filipino_engine

    @property
    def mode_type(self) -> AppMode:
        return AppMode.FREE_INPUT

    @property
    def display_name(self) -> str:
        return "Free Input Mode"

    def handle_event(self, event: InputEvent) -> None:
        """Process an input event in Free Input Mode."""
        if self.state.ai_processing:
            return  # Ignore while processing AI

        if event.event_type == EventType.CHARACTER_PRESSED and event.character:
            self._handle_character(event.character)
        elif event.event_type == EventType.SPACE_PRESSED:
            self._handle_space()
        elif event.event_type == EventType.BACKSPACE_PRESSED:
            self._handle_backspace()
        elif event.event_type == EventType.CLEAR_PRESSED:
            self._handle_clear()
        elif event.event_type == EventType.ENTER_PRESSED:
            self._handle_enter()
        elif event.event_type == EventType.REPEAT_PRESSED:
            self._handle_repeat()
        elif event.event_type == EventType.LANGUAGE_TOGGLE:
            if hasattr(self.app, "toggle_language"):
                self.app.toggle_language()

    def _handle_character(self, character: str) -> None:
        """Handle a supported character press."""
        # 1. Number Indicator (#) Toggle
        if character == "#":
            is_active = self.state.toggle_number_mode()
            dots_str = "Dots 3-4-5-6"
            unicode_char = "⠼"
            self.state.update_braille_info(dots_str, unicode_char)

            status_text = "Number Mode: ON (A-J -> 1-0)" if is_active else "Number Mode: OFF"
            if self.app.display:
                self.app.display.show_character("# (Number Sign)")
                self.app.display.show_braille(unicode_char, dots_str, "○ ●\n○ ●\n● ●")
                self.app.display.show_status(status_text)
            if self.app.speech:
                self.app.speech.speak("number sign, number mode on" if is_active else "number mode off")
            logger.info("FreeInput: NUMBER_SIGN (mode=%s)", is_active)
            return

        # 2. Number Mode Active: Translate A-J to 1-0
        if self.state.number_mode:
            char_upper = character.upper()
            if char_upper in BRAILLE_LETTER_TO_NUMBER:
                digit, speech_val, unicode_char, dots_str, visual = BRAILLE_LETTER_TO_NUMBER[char_upper]
                self.state.append_character(digit)
                self.state.update_braille_info(dots_str, unicode_char)
                if self.app.display:
                    self.app.display.show_character(f"{digit} (from {char_upper.lower()})")
                    self.app.display.show_braille(unicode_char, dots_str, visual)
                    self.app.display.show_text_buffer(self.state.text_buffer)
                if self.app.speech and self.app.config.get("speech", "speak_each_character", default=True):
                    self.app.speech.speak_character(digit)
                logger.info("FreeInput: NUMBER=%s (key=%s)", digit, char_upper)
                return
            elif char_upper in "KLMNOPQRSTUVWXYZ":
                # Standard Braille rule: Non-numeric letters terminate number mode
                self.state.number_mode = False
                if self.app.display:
                    self.app.display.show_status("Letter Mode")

        if not self.app.encoder:
            logger.error("Encoder not available.")
            return

        mapping = self.app.encoder.encode(character)
        if not mapping:
            logger.warning("Character not supported: %r", character)
            if self.app.speech:
                self.app.speech.speak_text("Unsupported")
            return

        # 1. Update text buffer & Braille state
        self.state.append_character(mapping.character)
        self.state.update_braille_info(mapping.dots_string(), mapping.braille_unicode)

        # 2. Display update
        if self.app.display:
            self.app.display.show_character(mapping.display_label.lower())
            self.app.display.show_braille(
                mapping.braille_unicode,
                mapping.dots_string(),
                mapping.dots_visual()
            )
            self.app.display.show_text_buffer(self.state.text_buffer)

        # 3. Speech feedback (immediate character pronunciation via unified speech facade)
        if self.app.speech and self.app.config.get("speech", "speak_each_character", default=True):
            self.app.speech.speak_character(mapping.character)

        # 4. Logging
        logger.info("FreeInput: CHAR=%s, BRAILLE=%s", mapping.character, mapping.braille_unicode)

    def _handle_space(self) -> None:
        """Handle space button press - speak the last formed word."""
        # Standard Braille rule: Space terminates number mode
        if self.state.number_mode:
            self.state.number_mode = False

        # Get the word formed so far BEFORE adding the space.
        current_buf = self.state.text_buffer
        if current_buf and not current_buf.endswith(" "):
            words = current_buf.split()
            last_word = words[-1] if words else ""
        else:
            last_word = ""

        self.state.append_character(" ")
        self.state.update_braille_info("No dots", " ")

        if self.app.display:
            self.app.display.show_character("Space")
            self.app.display.show_braille(" ", "No dots", "○\n○\n○")
            self.app.display.show_text_buffer(self.state.text_buffer)

        if self.app.speech and last_word:
            self.app.speech.speak_word_clean(last_word)
        if last_word:
            self._last_spoken = last_word

        logger.info("FreeInput: SPACE (word: %r)", last_word)

    def _speak_phrase(self, text: str) -> None:
        """Say a typed word or sentence the way Enter does."""
        if not self.app.speech or not text:
            return
        words = text.split()
        if len(words) == 1:
            self.app.speech.speak_word_clean(words[0])
        elif getattr(self, "language", "en") == "fil":
            self.app.speech.speak_response_text(text, interrupt=False, lang="fil")
        else:
            self.app.speech.speak_sentence(text, interrupt=False)

    def _handle_repeat(self) -> None:
        """Fn + Enter (or Enter with nothing typed): say the last word / sentence again."""
        from brailce.i18n.strings import get_string
        text = self._last_spoken
        if not text:
            msg = get_string("REPEAT_NOTHING", self.language)
            if self.app.display:
                self.app.display.show_status(msg)
            if self.app.speech:
                self.app.speech.speak_text(msg, interrupt=True)
            return
        if self.app.speech:
            try:
                self.app.speech.stop()  # a repeat starts over instead of queueing behind itself
            except Exception:
                logger.debug("Could not stop speech before repeat.", exc_info=True)
        self._speak_phrase(text)
        if self.app.display:
            self.app.display.show_status(f'Spoken: "{text.lower()}"')
        logger.info("FreeInput: REPEAT %r", text)

    def _handle_enter(self) -> None:
        """Handle enter button press - speak the accumulated sentence."""
        query = self.state.text_buffer.strip()
        if not query:
            if self._last_spoken:  # nothing typed: Enter says the last one again
                self._handle_repeat()
            return

        # Bluetooth headphones: type "BT" + Enter to connect, "BTOFF" + Enter to go back
        # to the speaker.
        if query.upper() in ("BT", "BLUETOOTH", "BTOFF", "BT OFF"):
            self.state.clear_buffer()
            if self.app.display:
                self.app.display.show_text_buffer("")
            starter = getattr(self.app, "bluetooth_command", None)
            if callable(starter):
                starter(connect=query.upper() in ("BT", "BLUETOOTH"))
            return

        # Check for Language Mode Toggle: "FIL" or "EN"
        if query.upper() == "FIL":
            self.language = "fil"
            if self.app.speech and hasattr(self.app.speech, "language"):
                self.app.speech.language = "fil"
            self.state.clear_buffer()
            from brailce.i18n.strings import get_string
            status_text = get_string("LANG_STATUS_FIL", "fil")
            spoken_text = get_string("LANG_SWITCHED_FIL", "fil")
            if self.app.display:
                self.app.display.show_status(status_text)
                self.app.display.show_text_buffer("")
            if self.app.speech:
                self.app.speech.speak_text(spoken_text, interrupt=True)
            logger.info("FreeInput: Language switched to FIL (Filipino)")
            return

        if query.upper() == "EN":
            self.language = "en"
            if self.app.speech and hasattr(self.app.speech, "language"):
                self.app.speech.language = "en"
            self.state.clear_buffer()
            from brailce.i18n.strings import get_string
            status_text = get_string("LANG_STATUS_EN", "en")
            spoken_text = get_string("LANG_SWITCHED_EN", "en")
            if self.app.display:
                self.app.display.show_status(status_text)
                self.app.display.show_text_buffer("")
            if self.app.speech:
                self.app.speech.speak_text(spoken_text, interrupt=True)
            logger.info("FreeInput: Language switched to EN (English)")
            return

        self._speak_phrase(query)
        self._last_spoken = query

        # Reset buffer so next typing starts completely fresh without old inputs
        self.state.clear_buffer()

        if self.app.display:
            self.app.display.show_status(f"Spoken: \"{query.lower()}\"")
            self.app.display.show_text_buffer("")

    def _handle_backspace(self) -> None:
        """Remove the last character and say which one was removed ("a, deleted" / "Binura ang letrang ey.")."""
        removed = self.state.backspace()

        if self.app.display and removed:
            self.app.display.show_character("Backspace")
            self.app.display.show_braille(" ", "No dots", "○\n○\n○")  # not the old key's dots
            self.app.display.show_text_buffer(self.state.text_buffer)

        if removed and self.app.speech and self.app.config.get("speech", "speak_deleted_character", default=True):
            self.app.speech.speak_deleted(removed)
        elif self.app.speech and self.app.config.get("speech", "speak_control_events", default=False):
            self.app.speech.speak("backspace")

        logger.info("FreeInput: BACKSPACE (removed: %r)", removed)

    def _handle_clear(self) -> None:
        """Handle clear button press."""
        self.state.clear_buffer()
        
        if self.app.display:
            self.app.display.show_character("Cleared")
            self.app.display.show_braille(" ", "No dots", "○\n○\n○")
            self.app.display.show_text_buffer("")
            self.app.display.show_status("Buffer cleared")
            
        if self.app.speech and self.app.config.get("speech", "speak_control_events", default=False):
            self.app.speech.speak("cleared")
            
        logger.info("FreeInput: CLEAR")

    def on_enter(self) -> None:
        logger.info("Entered Free Input Mode.")
        if self.app.display:
            self.app.display.clear()
            self.app.display.show_mode(self.mode_type)
            self.app.display.show_text_buffer(self.state.text_buffer)
            self.app.display.show_status("Ready — press any key")

    def on_exit(self) -> None:
        logger.info("Exited Free Input Mode.")
        self.state.clear_buffer()
