"""
Brailce Mode – AI Assistant (Stub)
=====================================

STUB for Phase 1 — full implementation in Phase 7.

AI Assistant Mode accepts natural-language queries and sends them
to a locally hosted Ollama LLM for offline AI responses.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from typing import Any, Optional

from brailce.core.events import AppMode, EventType, InputEvent
from brailce.modes.base_mode import BaseMode
from brailce.utils.validation import validate_ai_query

logger = logging.getLogger(__name__)


# Common Filipino AI greetings and answers for offline instant playback
FILIPINO_AI_OFFLINE_RESPONSES = {
    "kumusta": "Mabuti naman ako! Masaya akong makasama ka sa pag-aaral ng Braille.",
    "kumusta ka": "Mabuti naman ako! Masaya akong makasama ka sa pag-aaral ng Braille.",
    "ano ang pangalan mo": "Ako si Brailce, ang iyong matalinong katulong sa pag-aaral ng Braille.",
    "sino ka": "Ako si Brailce, ang iyong matalinong katulong sa pag-aaral ng Braille.",
    "magandang umaga": "Magandang umaga sa iyo! Handa ka na bang mag-aral?",
    "magandang hapon": "Magandang hapon sa iyo!",
    "magandang gabi": "Magandang gabi sa iyo!",
    "salamat": "Walang anuman! Masaya akong makatulong sa iyo.",
    "tulong": "Narito ako upang tulungan ka sa pagbasa at pagsulat ng Braille.",
    "ano ang braille": "Ang Braille ay isang sistema ng pagbasa at pagsulat gamit ang mga nakataas na tuldok para sa mga bulag.",
    "sino ang gumawa ng braille": "Si Louis Braille ang lumikha ng sistemang Braille noong taong 1824.",
    "sino nag imbento ng braille": "Si Louis Braille ang nag-imbento ng sistemang Braille noong 1824 sa Pransya.",
    "sino si louis braille": "Si Louis Braille ay isang Pranses na tagapagturo na lumikha ng sistemang Braille para sa mga bulag.",
    "kailan naimbento ang braille": "Naimbento ang sistemang Braille noong taong 1824.",
    "ano ang grade 1 braille": "Ang Grade 1 Braille ay titik-sa-titik na pagsasalin kung saan bawat karakter ay may katumbas na titik nang walang pagpapaikli.",
    "ilang tuldok mayroon sa isang braille cell": "Mayroong anim na nakataas na tuldok ang isang karaniwang Braille cell sa dalawang hanay.",
    "ilang araw sa isang linggo": "Mayroong pitong araw sa isang linggo: Linggo, Lunes, Martes, Miyerkules, Huwebes, Biyernes, at Sabado.",
    "ilang araw mayroon sa isang linggo": "Mayroong pitong araw sa isang linggo: Linggo, Lunes, Martes, Miyerkules, Huwebes, Biyernes, at Sabado.",
    "ilan ang araw sa isang linggo": "Mayroong pitong araw sa isang linggo: Linggo, Lunes, Martes, Miyerkules, Huwebes, Biyernes, at Sabado.",
    "ano ang mga araw sa isang linggo": "Ang mga araw sa isang linggo ay Linggo, Lunes, Martes, Miyerkules, Huwebes, Biyernes, at Sabado.",
    "mga araw sa isang linggo": "Ang pitong araw sa isang linggo ay Linggo, Lunes, Martes, Miyerkules, Huwebes, Biyernes, at Sabado.",
    "ano ang linggo": "Ang linggo ay may pitong araw mula Linggo hanggang Sabado, at ito rin ang unang araw ng sanlinggo.",
    "linggo": "Mayroong pitong araw sa isang linggo: Linggo, Lunes, Martes, Miyerkules, Huwebes, Biyernes, at Sabado.",
    "ilang buwan mayroon sa isang taon": "Mayroong labindalawang buwan sa isang taon mula Enero hanggang Disyembre.",
    "ilang buwan sa isang taon": "Mayroong labindalawang buwan sa isang taon mula Enero hanggang Disyembre.",
    "ano ang buwan": "Ang Buwan ay ang likas na satelayt na umiikot sa planetang Daigdig.",
    "ano ang araw": "Ang Araw ay ang bituin sa gitna ng ating sistemang solar na nagbibigay ng liwanag at init.",
    "ano ang pambansang ibon ng pilipinas": "Ang Agila ng Pilipinas ang ating pambansang ibon.",
    "ano ang pambansang bayani ng pilipinas": "Si Doktor Jose Rizal ang ating pambansang bayani.",
    "ano ang pambansang bulaklak ng pilipinas": "Ang Sampaguita ang pambansang bulaklak ng Pilipinas.",
    "ano ang kabisera ng pilipinas": "Ang Maynila ang kabisera ng Pilipinas.",
    "ilan ang titik sa alpabetong filipino": "Mayroong 28 titik sa modernong alpabetong Filipino.",
    "ano ang brailce": "Ang Brailce ay isang kagamitan at katulong sa pag-aaral ng Braille.",
    "paano magbasa ng braille": "Binabasa ang Braille gamit ang mga dulo ng daliri sa pamamagitan ng pagdama sa mga nakataas na tuldok.",
    # --- Grade 1 general knowledge (every word has a cached Filipino recording) ---
    "ano ang mga kulay ng bahaghari": 'Ang mga kulay ng bahaghari ay pula, kahel, dilaw, berde, asul, indigo, at lila.',
    "ano ang mga pangunahing kulay": 'Ang mga pangunahing kulay ay pula, dilaw, at asul.',
    "ilan ang paa ng gagamba": 'Ang gagamba ay may walong paa.',
    "ilan ang paa ng insekto": 'Ang insekto ay may anim na paa.',
    "ilan ang paa ng aso": 'Ang aso ay may apat na paa.',
    "ilan ang paa ng manok": 'Ang manok ay may dalawang paa.',
    "ano ang kailangan ng halaman": 'Kailangan ng halaman ang sikat ng araw, tubig, hangin, at lupa upang lumaki.',
    "ano ang limang pandama": 'Ang limang pandama ay paningin, pandinig, pang-amoy, panlasa, at pansalat.',
    "ano ang gamit ng mata": 'Ginagamit natin ang mata upang makakita.',
    "ano ang gamit ng tainga": 'Ginagamit natin ang tainga upang makarinig.',
    "ano ang gamit ng ilong": 'Ginagamit natin ang ilong upang makaamoy.',
    "ano ang gamit ng dila": 'Ginagamit natin ang dila upang malasahan ang pagkain.',
    "ilan ang planeta": 'Mayroong walong planeta sa ating sistemang solar.',
    "ilan ang planeta sa sistemang solar": 'Mayroong walong planeta sa ating sistemang solar.',
    "ano ang mga planeta": 'Ang mga planeta ay Merkuryo, Benus, Daigdig, Marte, Hupiter, Saturno, Urano, at Neptuno.',
    "ano ang pinakamaliit na planeta": 'Ang Merkuryo ang pinakamaliit na planeta sa sistemang solar.',
    "ano ang ulan": 'Ang ulan ay tubig na bumabagsak mula sa mga ulap.',
    "saan galing ang ulan": 'Galing ang ulan sa mga ulap na binubuo ng maliliit na patak ng tubig.',
    "ano ang bahaghari": 'Ang bahaghari ay mga kulay sa langit na lumalabas kapag tumatama ang sikat ng araw sa patak ng ulan.',
    "ano ang mga panahon sa pilipinas": 'Dalawa ang panahon sa Pilipinas: tag-init at tag-ulan.',
    "ilan ang gilid ng tatsulok": 'Ang tatsulok ay may tatlong gilid.',
    "ilan ang gilid ng parisukat": 'Ang parisukat ay may apat na magkakapantay na gilid.',
    "ano ang bilog": 'Ang bilog ay hugis na walang sulok at walang tuwid na gilid.',
    "ilang minuto sa isang oras": 'Mayroong animnapung minuto sa isang oras.',
    "ilang segundo sa isang minuto": 'Mayroong animnapung segundo sa isang minuto.',
    "ano ang mga buwan sa isang taon": 'Ang mga buwan ay Enero, Pebrero, Marso, Abril, Mayo, Hunyo, Hulyo, Agosto, Setyembre, Oktubre, Nobyembre, at Disyembre.',
    "ano ang pinakamalaking hayop": 'Ang asul na balyena ang pinakamalaking hayop sa mundo.',
    "ano ang pinakamataas na hayop": 'Ang dyirap ang pinakamataas na hayop.',
    "ano ang pambansang hayop ng pilipinas": 'Ang kalabaw ang pambansang hayop ng Pilipinas.',
    "ano ang pambansang wika ng pilipinas": 'Filipino ang pambansang wika ng Pilipinas.',
    "ano ang pambansang prutas ng pilipinas": 'Ang mangga ang pambansang prutas ng Pilipinas.',
    "ano ang pambansang puno ng pilipinas": 'Ang narra ang pambansang puno ng Pilipinas.',
    "ano ang pambansang isda ng pilipinas": 'Ang bangus ang pambansang isda ng Pilipinas.',
    "ano ang pinakamalaking karagatan": 'Ang Karagatang Pasipiko ang pinakamalaking karagatan sa mundo.',
    "ilan ang kontinente": 'Mayroong pitong kontinente sa mundo.',
    "bakit kailangan matulog": 'Kailangan nating matulog upang makapagpahinga at lumakas ang ating katawan.',
    "bakit kailangan maghugas ng kamay": 'Naghuhugas tayo ng kamay upang maalis ang mga mikrobyo na nagdudulot ng sakit.',
    "bakit kailangan uminom ng tubig": 'Kailangan ng ating katawan ang tubig upang manatiling malusog.',
    "ano ang pangngalan": 'Ang pangngalan ay salitang tumutukoy sa tao, hayop, bagay, o lugar.',
    "ano ang pandiwa": 'Ang pandiwa ay salitang nagsasaad ng kilos, tulad ng takbo, kain, at basa.',
    "paano patayin ang brailce": 'Pindutin nang sabay ang Backspace at ang Power button.',
}


_QUESTION_WORDS = {
    "fil": ("ano", "sino", "saan", "saang", "kailan", "bakit", "paano", "ilan", "ilang", "alin", "magkano", "kumusta"),
    "en": ("what", "who", "where", "when", "why", "how", "which", "is", "are", "do", "does", "can", "will"),
}


def format_spoken_question(query: str, language: str = "en") -> str:
    """Turn a typed query ("ANO ANG ULAN") into a natural spoken sentence
    ("Ano ang ulan?"): lower case, capitalised first letter, and a question mark
    when it starts with a question word and has no end punctuation. Shared with
    tools/prerender_filipino_sentences.py so the pre-rendered audio matches."""
    q = " ".join((query or "").split()).lower()
    if not q:
        return q
    lang = "fil" if (language or "en").lower() == "fil" else "en"
    if q[-1] not in ".?!":
        first = q.split(" ", 1)[0]
        if first in _QUESTION_WORDS[lang] or (lang == "en" and first in _QUESTION_WORDS["en"]):
            q += "?"
    # Keep Braille / Brailce / Louis capitalised like the answers do
    q = re.sub(r"\b(braille|brailce|louis|pilipinas|philippines)\b", lambda m: m.group(1).capitalize(), q)
    return q[0].upper() + q[1:]


# Grade 1 Braille / UEB: Letters A-J correspond directly to numbers 1-0 under the # indicator
BRAILLE_LETTER_TO_NUMBER = {
    "A": ("1", "one"),
    "B": ("2", "two"),
    "C": ("3", "three"),
    "D": ("4", "four"),
    "E": ("5", "five"),
    "F": ("6", "six"),
    "G": ("7", "seven"),
    "H": ("8", "eight"),
    "I": ("9", "nine"),
    "J": ("0", "zero"),
}


class AIAssistantMode(BaseMode):
    """
    AI Assistant Mode – text query → Ollama → response → speech.
    Supports '#' number sign to enter digits using keys A-J.
    """

    def __init__(self, app: Any) -> None:
        super().__init__(app)
        self._cancel_event = threading.Event()

    @property
    def filipino_engine(self):
        if not hasattr(self, "_filipino_engine") or self._filipino_engine is None:
            from brailce.speech.filipino_engine import FilipinoEngine
            self._filipino_engine = FilipinoEngine(fallback_speech=self.app.speech)
        return self._filipino_engine

    @property
    def mode_type(self) -> AppMode:
        return AppMode.AI_ASSISTANT

    @property
    def display_name(self) -> str:
        return "AI Assistant Mode"

    def handle_event(self, event: InputEvent) -> None:
        """Process an input event in AI Assistant Mode."""
        if event.event_type == EventType.STOP_PRESSED:
            # Esc: cancel a pending AI request so typing works again immediately
            self._cancel_pending_request()
            return

        if self.state.ai_processing:
            # Ignore inputs while processing
            return

        if event.event_type == EventType.CHARACTER_PRESSED and event.character:
            self._handle_character(event.character)
        elif event.event_type == EventType.SPACE_PRESSED:
            if self.state.number_mode:
                self.state.number_mode = False
            self._handle_character(" ")
        elif event.event_type == EventType.BACKSPACE_PRESSED:
            self._handle_backspace()
        elif event.event_type == EventType.CLEAR_PRESSED:
            self._handle_clear()
        elif event.event_type == EventType.ENTER_PRESSED:
            self._handle_enter()
        elif event.event_type == EventType.LANGUAGE_TOGGLE:
            if hasattr(self.app, "toggle_language"):
                self.app.toggle_language()

    def _handle_character(self, character: str) -> None:
        # 1. Number Indicator (#) Toggle
        if character == "#":
            is_active = self.state.toggle_number_mode()
            if self.app.display:
                self.app.display.show_character("# (Number Sign)")
                self.app.display.show_status("Number Mode: ON (A-J -> 1-0)" if is_active else "Number Mode: OFF")
            if self.app.speech:
                self.app.speech.speak_character("#")
            return

        # 2. Number Mode Active: Translate A-J to 1-0
        speech_override = None
        if self.state.number_mode:
            char_upper = character.upper()
            if char_upper in BRAILLE_LETTER_TO_NUMBER:
                digit, speech_val = BRAILLE_LETTER_TO_NUMBER[char_upper]
                character = digit
                speech_override = digit
            elif char_upper in "KLMNOPQRSTUVWXYZ":
                self.state.number_mode = False

        # Check if space pressed to pronounce the word just completed
        last_word = ""
        if character == " ":
            current_buf = self.state.ai_query_buffer
            if current_buf and not current_buf.endswith(" "):
                words = current_buf.split()
                last_word = words[-1] if words else ""

        self.state.append_ai_character(character)
        if self.app.display:
            self.app.display.show_character("Space" if character == " " else character.lower())
            self.app.display.show_text_buffer(self.state.ai_query_buffer)
        if self.app.speech:
            if character == " ":
                if last_word:
                    self.app.speech.speak_word_clean(last_word)
            elif speech_override:
                self.app.speech.speak_character(speech_override)
            elif self.app.config.get("speech", "speak_each_character", default=True):
                mapping = self.app.encoder.encode(character) if self.app.encoder else None
                char_val = mapping.character if mapping else character
                self.app.speech.speak_character(char_val)

    def _handle_backspace(self) -> None:
        """Remove the last character and say which one was removed ("a, deleted" / "Binura ang letrang ey.")."""
        if not self.state.ai_query_buffer:
            if self.app.display:
                from brailce.i18n.strings import get_string
                self.app.display.show_status(get_string("BUFFER_EMPTY", self.state.language))
            return

        removed = self.state.ai_query_buffer[-1]
        self.state.ai_query_buffer = self.state.ai_query_buffer[:-1]
        if self.app.display:
            self.app.display.show_character("Backspace")
            self.app.display.show_text_buffer(self.state.ai_query_buffer)
        if self.app.speech and self.app.config.get("speech", "speak_deleted_character", default=True):
            self.app.speech.speak_deleted(removed)

    def _handle_clear(self) -> None:
        """Handle clear button press."""
        self.state.clear_ai_buffer()
        if self.app.display:
            self.app.display.show_character("Cleared")
            self.app.display.show_text_buffer("")
        if self.app.speech and self.app.config.get("speech", "speak_control_events", default=False):
            from brailce.i18n.strings import get_string
            self.app.speech.speak_text(get_string("CLEARED", self.state.language), interrupt=True)

    def _cancel_pending_request(self) -> None:
        """Esc: cancel a pending AI request and reset the processing state."""
        if not self.state.ai_processing:
            return
        logger.info("AI request cancelled by stop pressed.")
        self._cancel_event.set()
        self.state.ai_processing = False
        if self.app.display:
            self.app.display.show_text_buffer(self.state.ai_query_buffer)

    def _handle_enter(self) -> None:
        """Submit the accumulated query to Ollama and speak response."""
        query = self.state.get_ai_query()

        valid, msg = validate_ai_query(query)
        if not valid:
            if self.app.display:
                self.app.display.show_error(msg)
            if self.app.speech:
                self.app.speech.speak_text(msg, interrupt=False)
            # Restore query buffer if invalid (so user can edit it)
            self.state.ai_query_buffer = query
            return

        self.state.ai_processing = True
        if self.app.display:
            self.app.display.show_ai_processing(query)

        # Speak the submitted question/phrase immediately so learner hears what was sent.
        # Spoken as a normal sentence ("Ano ang ulan?"): the keypad types ALL CAPS
        # without punctuation, which TTS reads with flat, spelled-out-looking prosody.
        spoken_q = format_spoken_question(query, self.state.language)
        if self.app.speech:
            if self.state.language == "fil":
                self.app.speech.speak_response_text(spoken_q, interrupt=True, allow_ai_cache=False, lang="fil")
            elif hasattr(self.app.speech, "speak_sentence"):
                self.app.speech.speak_sentence(spoken_q, interrupt=False)
            else:
                self.app.speech.speak_text(spoken_q, interrupt=True)

        # Start background thread for Ollama inference
        self._cancel_event.clear()
        threading.Thread(target=self._process_query, args=(query,), daemon=True).start()

    def _process_query(self, query: str) -> None:
        from brailce.i18n.strings import get_string
        lang = self.state.language

        if self._cancel_event.is_set():
            return

        # Check for pre-cached offline Filipino AI responses first
        if lang == "fil":
            clean_q = re.sub(r"[^a-zA-Z0-9\s]", "", query.replace("-", " ")).strip().lower()
            clean_q = " ".join(clean_q.split())
            if clean_q in FILIPINO_AI_OFFLINE_RESPONSES:
                resp = FILIPINO_AI_OFFLINE_RESPONSES[clean_q]
                logger.info("AI: Instant offline response matched for '%s'", clean_q)
                self._finish_processing(resp, query=query)
                return

        if not hasattr(self.app, "ai_client") or not self.app.ai_client:
            self._finish_processing(get_string("AI_UNAVAILABLE", lang), query=query)
            return

        response = self.app.ai_client.generate(query, language=lang)
        if not response:
            self._finish_processing(get_string("AI_UNAVAILABLE", lang), query=query)
        else:
            self._finish_processing(response, query=query)

    def _finish_processing(self, response: str, query: str = "") -> None:
        if self._cancel_event.is_set():
            # Esc cancelled this request: discard the late response silently
            return
        self.state.ai_processing = False
        from brailce.ai.ollama_client import clean_ai_response
        cleaned = clean_ai_response(response) if response else response
        final_resp = cleaned if cleaned else response
        self.state.ai_last_response = final_resp
        if self.app.display:
            self.app.display.show_ai_response(final_resp)
        if self.app.speech:
            time.sleep(0.40)  # ~400ms natural prosody pause between query and answer
            if getattr(self.state, "language", "en") == "fil":
                self.app.speech.speak_response_text(final_resp, interrupt=False, allow_ai_cache=True, lang="fil")
            else:
                self.app.speech.speak_text(final_resp, interrupt=False)

    def on_enter(self) -> None:
        logger.info("Entered AI Assistant Mode.")
        self.state.clear_ai_buffer()
        self.state.ai_processing = False
        if self.app.display:
            if hasattr(self.app.display, "_current_query"):
                self.app.display._current_query = ""
            self.app.display.show_mode(self.mode_type)
            self.app.display.show_text_buffer("")

    def on_exit(self) -> None:
        logger.info("Exited AI Assistant Mode.")
        self.state.clear_ai_buffer()
        self.state.ai_processing = False
        if self.app.display:
            if hasattr(self.app.display, "_current_query"):
                self.app.display._current_query = ""
