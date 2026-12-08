"""
Brailce Mode — Scanner Mode
===========================

Live viewfinder with cheap classical Braille presence detection (~3-5 Hz,
hysteresis + cooldown), sharpest still-frame capture on Enter, classical dot-grid
Grade 1 Braille decoding, and systematic letter-by-letter -> word-by-word readout
that cancels cleanly on any key.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from brailce.core.events import AppMode, EventType, InputEvent
from brailce.i18n.strings import get_mode_name, get_string
from brailce.modes.base_mode import BaseMode
from brailce.speech.audio_device import AudioDeviceCoordinator
from brailce.vision.camera import CameraNotConnectedError, compute_sharpness
from brailce.vision.obr_engine import UNKNOWN_CELL_CHAR

logger = logging.getLogger(__name__)


class ScannerMode(BaseMode):
    """Optical Braille Recognition (OBR) camera scanner mode."""

    # Presence detection tuning (~3-4 Hz)
    PRESENCE_POLL_S: float = 0.28
    PRESENCE_POSITIVE_FRAMES: int = 2
    PRESENCE_NEGATIVE_FRAMES: int = 4
    ANNOUNCEMENT_COOLDOWN_S: float = 6.0

    # Readout pacing (seconds; overridable in tests)
    CHAR_PACE_S: float = 0.04
    WORD_PAUSE_S: float = 0.35
    LINE_PAUSE_S: float = 0.60

    _REASON_TO_STRING_KEY = {
        "blurry": "SCANNER_BLURRY",
        "too_small": "SCANNER_MOVE_CLOSER",
        "too_large": "SCANNER_MOVE_FARTHER",
        "no_braille": "SCANNER_NO_BRAILLE",
    }

    _PUNCT_FILE_MAP = {
        ",": "char_comma.wav",
        ".": "char_period.wav",
        "?": "char_question.wav",
        "!": "char_exclamation.wav",
        "'": "char_apostrophe.wav",
        "-": "char_minus.wav",
        "+": "char_plus.wav",
        "=": "char_equals.wav",
        "/": "char_divide.wav",
        "*": "char_times.wav",
        "#": "char_hash.wav",
    }

    def __init__(self, app: Any) -> None:
        super().__init__(app)
        self.scanned_text: Optional[str] = None
        self._last_result: Optional[Dict[str, Any]] = None
        self._scanned_frame: Optional[Any] = None
        self._is_scanning: bool = False
        self._is_reading: bool = False
        self._preview_running: bool = False
        self._preview_thread: Optional[threading.Thread] = None
        self._detector_thread: Optional[threading.Thread] = None
        self._readout_thread: Optional[threading.Thread] = None
        self._stop_readout_event = threading.Event()
        self._frame_lock = threading.Lock()
        self._sharp_frames: Deque[Tuple[float, float, Any]] = deque(maxlen=15)
        self._latest_frame: Any = None
        self._braille_detected: Optional[bool] = None
        self._camera_error_reported: bool = False
        self._last_announce_time: float = 0.0
        self._distance_state: str = "no_braille"
        self._last_distance_announce_time: float = 0.0
        self._last_distance_announced_state: Optional[str] = None
        # Once the user has pressed Enter they already know the distance is right:
        # never speak "Distance is good" again until Clear or re-entering Scanner Mode.
        self._distance_ok_muted: bool = False
        # Each scan gets an id; the 7 s watchdog bumps it so a late result is ignored.
        self._scan_id: int = 0
        self._scan_lock = threading.Lock()

    @property
    def mode_type(self) -> AppMode:
        return AppMode.SCANNER

    @property
    def display_name(self) -> str:
        lang = self.state.language if self.state else "en"
        return get_mode_name(self.mode_type, lang)

    def _lang(self) -> str:
        return self.state.language if self.state else "en"

    def _announce_capital_sign(self) -> bool:
        cfg = getattr(self.app, "config", None)
        if cfg and hasattr(cfg, "get"):
            return bool(cfg.get("vision", "announce_capital_sign", default=True))
        return True

    def _get_char_pace_s(self) -> float:
        """Pause after each spelled letter. The letter recordings already end in about
        0.25 s of silence, so the extra pause is short (it used to be 0.2 s in Filipino and
        0.8 s in English, which made the spelling slow). speech.scanner_char_gap_ms overrides."""
        cfg = getattr(self.app, "config", None)
        if cfg and hasattr(cfg, "get"):
            gap_ms = cfg.get("speech", "scanner_char_gap_ms", default=None)
            if isinstance(gap_ms, (int, float)):
                return max(0.0, float(gap_ms) / 1000.0)
        return self.CHAR_PACE_S

    def _get_word_pause_s(self) -> float:
        if self._lang() == "fil":
            cfg = getattr(self.app, "config", None)
            if cfg and hasattr(cfg, "get"):
                gap_ms = cfg.get("speech", "filipino_word_gap_ms", default=None)
                if gap_ms is not None:
                    return max(0.05, float(gap_ms) / 1000.0)
        return self.WORD_PAUSE_S

    def _stop_readout(self, announce_stopped: bool = False) -> None:
        """Stop active letter-by-letter/word-by-word readout immediately."""
        was_reading = self._is_reading
        self._stop_readout_event.set()
        self._is_reading = False
        if getattr(self.app, "speech", None):
            self.app.speech.stop()
        if announce_stopped and was_reading and getattr(self.app, "display", None):
            self.app.display.show_status(get_string("SCANNER_STOPPED", self._lang()))

    def handle_event(self, event: InputEvent) -> None:
        """Handle user input in Scanner Mode."""
        if event.event_type == EventType.STOP_PRESSED:
            # Esc: wind down readout/spelling via the existing stop flag (app already stopped speech)
            self._stop_readout(announce_stopped=self._is_reading)
            return

        if self._is_reading:
            # Any key cleanly interrupts active speech readout
            self._stop_readout(announce_stopped=True)
            if event.event_type == EventType.CLEAR_PRESSED:
                self._distance_ok_muted = False
                self._reset_scan_state()
            return

        if self._is_scanning or self.state.ai_processing:
            return

        if event.event_type == EventType.ENTER_PRESSED:
            # Always interrupt active readout, clear old state, and trigger a fresh scan
            self._stop_readout(announce_stopped=False)
            self._reset_scan_state()
            self._distance_ok_muted = True
            self._start_scan()
        elif event.event_type == EventType.CLEAR_PRESSED:
            self._distance_ok_muted = False
            self._reset_scan_state()

    def _reset_scan_state(self) -> None:
        """Clear previously scanned text and return to viewfinder ready state."""
        lang = self._lang()
        self.scanned_text = None
        self._last_result = None
        self._scanned_frame = None
        self._braille_detected = None
        self._distance_state = "no_braille"
        self._last_distance_announced_state = None
        if getattr(self.app, "display", None):
            ready = get_string("SCANNER_READY", lang)
            if hasattr(self.app.display, "show_scanner_viewfinder"):
                self.app.display.show_scanner_viewfinder(status=ready)
            else:
                self.app.display.show_status(ready)

    def _report_camera_missing(self) -> None:
        """Surface missing camera clearly via LCD + Voice once (no fake Braille)."""
        if self._camera_error_reported:
            return
        self._camera_error_reported = True
        msg = get_string("SCANNER_CAMERA_NOT_CONNECTED", self._lang())
        if getattr(self.app, "display", None):
            if hasattr(self.app.display, "show_error"):
                self.app.display.show_error(msg)
            else:
                self.app.display.show_status(msg)
        if getattr(self.app, "speech", None):
            self.app.speech.speak_text(msg, interrupt=True)

    def _detection_worker(self) -> None:
        """
        Cheap classical Braille presence monitor (~3-4 Hz) with hysteresis + cooldown.
        Uses braille_presence_confidence() >= confidence_threshold (default 0.60) so
        polka-dot grids, text pages, and noise are rejected before triggering the
        "Braille detected" announcement.
        """
        pos_streak = 0
        neg_streak = 0

        while self._preview_running:
            try:
                if self._is_scanning or self._is_reading or not getattr(self.app, "obr", None):
                    time.sleep(self.PRESENCE_POLL_S)
                    continue

                with self._frame_lock:
                    frame = self._latest_frame

                if frame is None:
                    time.sleep(self.PRESENCE_POLL_S)
                    continue

                # Read confidence threshold from config (default 0.42, was 0.60 — too strict)
                cfg = getattr(self.app, "config", None)
                conf_threshold = 0.42
                if cfg and hasattr(cfg, "get"):
                    try:
                        conf_threshold = float(cfg.get("vision", "confidence_threshold", default=0.42))
                    except Exception:
                        pass

                obr = self.app.obr
                distance_state = "no_braille"
                if hasattr(obr, "assess_braille_distance"):
                    # Evaluate strictly the center-strip ROI matching the LCD viewfinder reticle
                    h_f, w_f = frame.shape[:2]
                    from brailce.vision.obr_engine import ROI_W_FRAC, ROI_H_FRAC
                    roi_w = int(w_f * ROI_W_FRAC)
                    roi_h = int(h_f * ROI_H_FRAC)
                    rx0 = (w_f - roi_w) // 2
                    ry0 = (h_f - roi_h) // 2
                    roi_frame = frame[ry0 : ry0 + roi_h, rx0 : rx0 + roi_w]
                    dist_info = obr.assess_braille_distance(roi_frame, confidence_threshold=conf_threshold)
                    conf = dist_info.get("confidence", 0.0)
                    dot_count = dist_info.get("dot_count", 0)
                    state = dist_info.get("state", "no_braille")
                    # Gate on presence only. The pitch range must NOT be gated here:
                    # assess_braille_distance() reports pitch < 8 as "too_far" and pitch > 55
                    # as "too_close", so gating on 8..55 made the move closer/farther
                    # guidance unreachable for exactly the cases it exists for.
                    if state != "no_braille" and dot_count >= 5 and conf >= conf_threshold:
                        detected = True
                        distance_state = state
                    else:
                        distance_state = "no_braille"
                        detected = False
                    logger.debug("Braille distance assessment: %s conf=%.2f dots=%d", dist_info, conf, dot_count)
                elif hasattr(obr, "braille_presence_confidence"):
                    conf = obr.braille_presence_confidence(frame)
                    detected = conf >= conf_threshold
                    logger.debug("Braille presence confidence=%.2f threshold=%.2f detected=%s", conf, conf_threshold, detected)
                else:
                    detected = bool(obr.detect_braille_presence(frame))

                self._distance_state = distance_state

                if detected:
                    pos_streak += 1
                    neg_streak = 0
                    if pos_streak >= self.PRESENCE_POSITIVE_FRAMES:
                        became_detected = self._braille_detected is not True
                        self._braille_detected = True
                        now = time.monotonic()

                        # Intelligent, rate-limited voice distance & presence guidance
                        if not self.scanned_text and (now - self._last_distance_announce_time) >= 3.0:
                            prompt_key = None
                            if distance_state == "ok" and self._last_distance_announced_state != "ok":
                                if not self._distance_ok_muted:
                                    prompt_key = "SCANNER_DISTANCE_OK"
                                self._last_distance_announced_state = "ok"
                            elif distance_state == "too_far" and self._last_distance_announced_state != "too_far":
                                prompt_key = "SCANNER_GUIDE_CLOSER"
                                self._last_distance_announced_state = "too_far"
                            elif distance_state == "too_close" and self._last_distance_announced_state != "too_close":
                                prompt_key = "SCANNER_GUIDE_FARTHER"
                                self._last_distance_announced_state = "too_close"
                            elif became_detected and (now - self._last_announce_time) >= self.ANNOUNCEMENT_COOLDOWN_S:
                                prompt_key = "SCANNER_BRAILLE_DETECTED"
                                self._last_announce_time = now

                            if prompt_key and getattr(self.app, "speech", None):
                                self._last_distance_announce_time = now
                                self.app.speech.speak_text(
                                    get_string(prompt_key, self._lang()),
                                    interrupt=False,
                                )
                else:
                    neg_streak += 1
                    pos_streak = 0
                    if neg_streak >= self.PRESENCE_NEGATIVE_FRAMES:
                        self._braille_detected = False
                        self._distance_state = "no_braille"
                        self._last_distance_announced_state = None
            except Exception as exc:
                logger.debug("Presence detection error: %s", exc)

            time.sleep(self.PRESENCE_POLL_S)

    def _preview_loop(self) -> None:
        """Live camera viewfinder loop maintaining a rolling buffer of sharpest frames."""
        consecutive_failures = 0
        last_reprobe_time = 0.0

        while self._preview_running:
            try:
                cam = getattr(self.app, "camera", None)
                if not self._is_scanning and cam is not None:
                    frame = None
                    try:
                        frame = cam.capture_image()
                    except CameraNotConnectedError:
                        frame = None
                    except Exception as exc:
                        logger.debug("Preview capture error: %s", exc)
                        frame = None

                    if frame is not None and getattr(frame, "size", 0) > 0:
                        consecutive_failures = 0
                        if self._camera_error_reported:
                            self._camera_error_reported = False
                            self._reset_scan_state()

                        sharpness = compute_sharpness(frame)
                        with self._frame_lock:
                            self._latest_frame = frame
                            self._sharp_frames.append((time.monotonic(), sharpness, frame))

                        if getattr(self.app, "display", None) and not self._is_reading:
                            lang = self._lang()
                            if self.scanned_text:
                                status = self.scanned_text
                            elif self._distance_state == "ok":
                                status = get_string("SCANNER_DISTANCE_OK", lang)
                            elif self._distance_state == "too_close":
                                status = get_string("SCANNER_MOVE_FARTHER", lang)
                            elif self._distance_state == "too_far":
                                status = get_string("SCANNER_MOVE_CLOSER", lang)
                            elif self._braille_detected is True:
                                status = get_string("SCANNER_BRAILLE_DETECTED", lang)
                            else:
                                status = get_string("SCANNER_READY", lang)
                            try:
                                self.app.display.show_camera_preview(
                                    frame,
                                    status=status,
                                    distance_state=self._distance_state,
                                )
                            except TypeError:
                                self.app.display.show_camera_preview(frame, status=status)
                            except Exception as disp_exc:
                                logger.debug("Display show_camera_preview error: %s", disp_exc)
                    else:
                        consecutive_failures += 1
                        if consecutive_failures >= 10:
                            self._report_camera_missing()
                            now = time.monotonic()
                            if now - last_reprobe_time >= 3.0:
                                last_reprobe_time = now
                                if hasattr(cam, "reconnect"):
                                    threading.Thread(target=cam.reconnect, daemon=True).start()
                        time.sleep(0.05)
                        continue
            except Exception as loop_exc:
                logger.warning("Preview loop iteration warning: %s", loop_exc)

            # Short pause only: sending the picture to the LCD already takes most of the
            # frame time, and it lets other threads (status bar, voice) get the screen.
            time.sleep(0.02)

    def _get_char_wav_path(self, ch: str, lang: str) -> Optional[str]:
        """Resolve path to pre-rendered char_<char>.wav in English or Filipino folder."""
        root = Path(__file__).resolve().parent.parent / "audio"
        folder = "filipino" if lang == "fil" else "characters"
        char_dir = root / folder

        ch_clean = ch.strip()
        if not ch_clean:
            return None

        if len(ch_clean) == 1 and ch_clean.isalpha():
            fname = f"char_{ch_clean.upper()}.wav"
        elif ch_clean.isdigit():
            fname = f"char_{ch_clean}.wav"
        elif ch_clean in self._PUNCT_FILE_MAP:
            fname = self._PUNCT_FILE_MAP[ch_clean]
        else:
            fname = f"char_{ch_clean}.wav"

        path = str(char_dir / fname)
        if os.path.isfile(path) and os.path.getsize(path) > 44:
            return path
        return None

    @staticmethod
    def _capital_flags(cells: List[Dict[str, Any]]) -> List[bool]:
        """Per cell: is it a capital letter? One capital sign (dots 6) makes the next
        letter a capital; two in a row make the rest of the word capitals."""
        flags: List[bool] = []
        pending = 0          # capital signs seen just before this cell
        word_caps = False
        key = None
        for c in cells:
            k = (c.get("line_index", 0), c.get("word_index", 0))
            if k != key:
                key, pending, word_caps = k, 0, False
            ch = str(c.get("char", ""))
            if c.get("kind") == "indicator":
                if ch == "^":
                    pending += 1
                    if pending >= 2:
                        word_caps = True
                else:
                    pending = 0
                flags.append(False)
                continue
            is_letter = ch.isalpha()
            cap = is_letter and (word_caps or pending > 0 or bool(c.get("capitalized")))
            flags.append(cap)
            pending = 0
        return flags

    @classmethod
    def _drop_stray_letters(cls, result: Dict[str, Any]) -> Dict[str, Any]:
        """A lone lowercase letter just before a capitalised word that starts with the same
        letter ("k Kanluran") is dropped: the line starts with the capitalised word."""
        cells = list(result.get("cells") or [])
        if not cells:
            return result
        caps = cls._capital_flags(cells)
        words: Dict[Any, List[int]] = {}
        for i, c in enumerate(cells):
            words.setdefault((c.get("line_index", 0), c.get("word_index", 0)), []).append(i)
        order = list(words)
        drop: List[int] = []
        text = str(result.get("text", ""))
        for a, b in zip(order[:-1], order[1:]):
            one = [i for i in words[a] if cells[i].get("kind") != "indicator"]
            nxt = [i for i in words[b] if cells[i].get("kind") != "indicator"]
            if (a[0] == b[0] and len(one) == 1 and len(nxt) >= 2 and caps[nxt[0]] and not caps[one[0]]
                    and str(cells[one[0]].get("char", "")).isalpha()
                    and str(cells[one[0]]["char"]).lower() == str(cells[nxt[0]].get("char", "")).lower()):
                drop.extend(words[a])
                letter = re.escape(str(cells[one[0]]["char"]))
                text = re.sub(rf"(?<!\S){letter} +(?={letter})", "", text, count=1, flags=re.IGNORECASE)
        if not drop:
            return result
        out = dict(result)
        out["cells"] = [c for i, c in enumerate(cells) if i not in set(drop)]
        out["text"] = text.strip()
        if "words" in out:
            out["words"] = out["text"].split()
        logger.info("Scanner: dropped a stray letter before a capitalised word -> %r", out["text"])
        return out

    @classmethod
    def _cased_text(cls, cells: List[Dict[str, Any]]) -> str:
        """Scanned text with real letter case: lowercase, capitals where marked."""
        if not cells:
            return ""
        caps = cls._capital_flags(cells)
        out: List[str] = []
        key = None
        for c, cap in zip(cells, caps):
            k = (c.get("line_index", 0), c.get("word_index", 0))
            if key is not None and k != key and out and out[-1] != " ":
                out.append(" ")
            key = k
            if c.get("kind") == "indicator":
                continue
            ch = str(c.get("char", ""))
            out.append(ch.upper() if cap else ch.lower())
        return "".join(out).strip()

    def _speak_capital(self) -> None:
        """Say "capital" / "malaking titik" before a capital letter, played to the end
        so it is heard before the letter."""
        speech = getattr(self.app, "speech", None)
        if not speech:
            return
        lang = self._lang()
        word = get_string("SCANNER_CAPITAL", lang)
        try:
            if lang != "fil" and hasattr(speech, "_english_phrase_wav"):
                wav = speech._english_phrase_wav(word, "word_capital")
                if wav and AudioDeviceCoordinator.play_wav_file(wav, owner="scanner", timeout=3.0):
                    return
            if hasattr(speech, "speak_word_now"):
                speech.speak_word_now(word)
        except Exception as exc:
            logger.debug("Capital announcement failed: %s", exc)

    def _speak_letter(self, ch: str) -> None:
        """
        Step 1 (Spell): Pronounce each letter individually with a short pause between letters,
        using brailce/audio/characters/char_<char>.wav when in English mode and
        brailce/audio/filipino/char_<char>.wav when in Filipino mode.
        """
        speech = getattr(self.app, "speech", None)
        if not ch:
            return

        lang = self._lang()
        wav_path = self._get_char_wav_path(ch, lang)
        played = False
        if wav_path:
            try:
                played = AudioDeviceCoordinator.play_wav_file(wav_path, owner="scanner", timeout=3.0)
            except Exception as exc:
                logger.debug("Scanner char playback fallback: %s", exc)

        if not played and speech:
            speech.speak_character(ch)

    def _capture_candidate_frames(self) -> List[Any]:
        """
        Acquire candidate frames for OBR decode:
        1. Pre-press stable frame: sharpest frame captured 0.25s to 1.2s before ENTER
           (immune to the hand moving over the keyboard/device).
        2. Fresh camera capture right now (or capture_sharpest if available).
        3. Most recent sharp frame from the preview buffer.
        """
        cam = getattr(self.app, "camera", None)
        if cam is None or (hasattr(cam, "is_available") and not cam.is_available()):
            self._report_camera_missing()
            return []

        now = time.monotonic()
        candidates: List[Any] = []

        # 1. Fresh camera capture (with hardware buffer flush)
        try:
            fresh = None
            if hasattr(cam, "flush_and_capture"):
                try:
                    res = cam.flush_and_capture(num_grabs=5)
                    if isinstance(res, np.ndarray) and res.size > 0:
                        fresh = res
                except Exception:
                    pass
            if fresh is None:
                if hasattr(cam, "capture_sharpest"):
                    res = cam.capture_sharpest()
                    if isinstance(res, np.ndarray) and res.size > 0:
                        fresh = res
                elif hasattr(cam, "capture_still"):
                    res = cam.capture_still()
                    if isinstance(res, np.ndarray) and res.size > 0:
                        fresh = res
                else:
                    res = cam.capture_image()
                    if isinstance(res, np.ndarray) and res.size > 0:
                        fresh = res
            if fresh is not None:
                candidates.append(fresh)
        except CameraNotConnectedError:
            self._report_camera_missing()
            return candidates
        except Exception as exc:
            logger.debug("Candidate fresh capture failed: %s", exc)

        with self._frame_lock:
            buffer_items = list(self._sharp_frames)

        # 2. Look for pre-press stable frames (0.25s - 1.2s ago)
        pre_press = [
            item for item in buffer_items
            if isinstance(item, (tuple, list)) and len(item) >= 3 and (0.25 <= (now - item[0]) <= 1.20)
        ]
        if pre_press:
            best_pre = max(pre_press, key=lambda item: item[1])[2].copy()
            candidates.append(best_pre)

        # 3. Add overall sharpest buffered frame
        if buffer_items:
            def _get_sharp_frame(item):
                if len(item) == 3:
                    return item[1], item[2]
                return item[0], item[1]

            best_all = max(buffer_items, key=lambda item: _get_sharp_frame(item)[0])
            candidates.append(_get_sharp_frame(best_all)[1].copy())
        elif self._latest_frame is not None and getattr(self._latest_frame, "size", 0) > 0:
            candidates.append(self._latest_frame.copy())

        return candidates

    def _capture_best_still(self) -> Optional[Any]:
        """Acquire sharpest candidate frame for OBR scan."""
        cands = self._capture_candidate_frames()
        return cands[0] if cands else None

    def _start_scan(self) -> None:
        """Start full capture + classical OBR decode in background thread."""
        self._is_scanning = True
        self.scanned_text = None
        self._last_result = None
        self._stop_readout_event.clear()
        lang = self._lang()

        if getattr(self.app, "display", None):
            self.app.display.show_status(get_string("SCANNER_SCANNING", lang))
        if getattr(self.app, "speech", None):
            self.app.speech.speak_text(get_string("SCANNER_SCANNING", lang), interrupt=False)

        with self._scan_lock:
            self._scan_id += 1
            scan_id = self._scan_id
        timeout_s = self._scan_timeout_s()
        obr = getattr(self.app, "obr", None)
        if obr is not None:
            # The engine stops trying more strategies once this passes. It must be well before
            # the watchdog: the step in progress still has to finish, and a line that was
            # already read must be spoken instead of being thrown away as "no Braille".
            obr.deadline = time.monotonic() + 0.8 * timeout_s
        threading.Thread(target=self._scan_worker, args=(scan_id,), daemon=True).start()
        watchdog = threading.Timer(timeout_s, self._on_scan_timeout, args=(scan_id,))
        watchdog.daemon = True
        watchdog.start()

    def _scan_timeout_s(self) -> float:
        cfg = getattr(self.app, "config", None)
        if cfg and hasattr(cfg, "get"):
            try:
                return max(1.0, float(cfg.get("vision", "scan_timeout_seconds", default=12.0)))
            except (TypeError, ValueError):
                pass
        return 12.0

    def _claim_scan(self, scan_id: int) -> bool:
        """
        Atomically take ownership of a finished scan. Returns False when the watchdog
        already reported it (too slow) or a newer scan started; afterwards the watchdog
        for this scan does nothing.
        """
        with self._scan_lock:
            if scan_id != self._scan_id:
                return False
            self._scan_id += 1
            return True

    def _on_scan_timeout(self, scan_id: int) -> None:
        """Scan still running after the time limit: give up and say "No braille detected"."""
        with self._scan_lock:
            if scan_id != self._scan_id or not self._is_scanning:
                return  # finished in time, cancelled, or a newer scan is running
            self._scan_id += 1  # the worker's late result is now stale
        if not self._preview_running or self._stop_readout_event.is_set():
            self._is_scanning = False
            return
        print(f"Scanner result: readable=False reason=timeout (> {self._scan_timeout_s():.0f}s)", flush=True)
        logger.warning("Scanner mode: scan took longer than %.1fs, reporting no braille", self._scan_timeout_s())
        self.scanned_text = None
        self._last_result = None
        self._scanned_frame = None
        self._braille_detected = None
        self._distance_state = "no_braille"
        self._last_distance_announced_state = None
        self._announce_scan_failure("no_braille", self._lang())
        self._is_scanning = False

    def _announce_scan_failure(self, reason: str, lang: str) -> None:
        """Show + speak the message for an unreadable scan."""
        key = self._REASON_TO_STRING_KEY.get(reason, "SCANNER_NO_BRAILLE")
        msg = get_string(key, lang)
        if getattr(self.app, "display", None):
            self.app.display.show_status(msg)
        speech = getattr(self.app, "speech", None)
        if not speech:
            return
        if reason == "no_braille" and lang == "fil":
            # Resolve relative to the package, not the CWD (systemd/launcher CWD varies)
            no_braille_wav = str(Path(__file__).resolve().parent.parent / "audio" / "filipino" / "no_braille_fil.wav")
            if os.path.isfile(no_braille_wav) and AudioDeviceCoordinator.play_wav_file(
                no_braille_wav, owner="scanner", timeout=4.0
            ):
                return
        speech.speak_text(msg, interrupt=True)

    def _scan_worker(self, scan_id: int = 0) -> None:
        """Capture candidate frames, run OBR engine, report actionable error or start readout."""
        lang = self._lang()
        result: Optional[Dict[str, Any]] = None
        owned = False
        try:
            if not getattr(self.app, "obr", None):
                self._report_camera_missing()
                return

            candidates = self._capture_candidate_frames()
            if not candidates:
                owned = self._claim_scan(scan_id)
                if not owned:
                    return
                if not self._camera_error_reported:
                    msg = get_string("SCANNER_NO_BRAILLE", lang)
                    if getattr(self.app, "display", None):
                        self.app.display.show_status(msg)
                    if getattr(self.app, "speech", None):
                        self.app.speech.speak_text(msg, interrupt=True)
                return

            best_result, best_frame = self._decode_candidates(candidates)

            self._scanned_frame = best_frame
            result = self._drop_stray_letters(best_result or {"readable": False, "reason": "no_braille"})
            self._save_raw_frame(best_frame, result)

            # Log Scanner result to terminal on every scan for PuTTY visibility
            readable = bool(result.get("readable", False))
            text_res = str(result.get("text", "")).strip()
            reason_res = str(result.get("reason", "unknown"))
            cells_count = len(result.get("cells", []))
            print(f"Scanner result: readable={readable} text='{text_res}' cells={cells_count} reason={reason_res}", flush=True)
            logger.info("Scanner result: readable=%s text='%s' cells=%d reason=%s", readable, text_res, cells_count, reason_res)

            if self._stop_readout_event.is_set():
                # Esc pressed during scan: discard result without announcements or readout
                return
            owned = self._claim_scan(scan_id)
            if not owned:
                # Too slow: the watchdog already said "No braille detected"
                return

            if not readable or not text_res:
                logger.warning("Scanner mode: scan unreadable, result=%r", result)
                reason = str(result.get("reason", "no_braille"))
                self._braille_detected = False
                self._announce_scan_failure(reason, lang)
                return

            cased = self._cased_text(result.get("cells") or [])
            same = cased.replace(" ", "").upper() == text_res.replace(" ", "").upper()
            self.scanned_text = cased if cased and same else text_res
            self._last_result = result
            if getattr(self.app, "display", None):
                self.app.display.show_text_buffer(self.scanned_text)
        except Exception as exc:
            logger.exception("Scanner worker encountered error: %s", exc)
            print(f"Scanner result: readable=False error={exc}", flush=True)
        finally:
            if not owned:
                owned = self._claim_scan(scan_id)
            # Not owned: the watchdog already reported this scan and released the scanner.
            if owned:
                self._finish_scan(result)

    def _finish_scan(self, result: Optional[Dict[str, Any]]) -> None:
        """Release the scanner after a scan this worker still owns."""
        # If scan was unreadable or failed: clear scan locks so preview + distance guidance resume
        if result is None or not result.get("readable") or not str(result.get("text", "")).strip():
            self.scanned_text = None
            self._last_result = None
            self._scanned_frame = None
            self._braille_detected = None
            self._distance_state = "no_braille"
            self._last_distance_announced_state = None
        # Start readout BEFORE releasing the scanning flag: otherwise there is a window where
        # neither _is_scanning nor _is_reading is set, so the detector can talk over the
        # readout and a second Enter can launch an overlapping scan.
        try:
            if self._last_result is not None and not self._stop_readout_event.is_set():
                self._start_readout_thread(self._last_result)
        finally:
            self._is_scanning = False

    def _decode_candidates(self, candidates: List[Any]) -> Tuple[Optional[Dict[str, Any]], Optional[Any]]:
        """
        Run OBR on each candidate frame and keep the best result.

        Uses OBREngine.scan_frame(), which handles BOTH ink-printed and embossed Braille.
        (This used to hard-code embossed_only=True, which erases solid ink dots, so printed
        Braille could never be read.)
        """
        obr = self.app.obr
        best_result: Optional[Dict[str, Any]] = None
        best_frame: Optional[Any] = None
        best_score = -2.0
        score_fn = getattr(type(obr), "_score_result", None)
        for cand in candidates:
            if self._stop_readout_event.is_set():
                break
            deadline = getattr(obr, "deadline", None)
            if best_result is not None and isinstance(deadline, (int, float)) and time.monotonic() > deadline:
                break
            self._scanned_frame = cand
            res = obr.scan_frame(cand) if hasattr(obr, "scan_frame") else None
            if not isinstance(res, dict):
                res = obr.process_image(cand, full_frame=False)
                if not (res.get("readable") and str(res.get("text", "")).strip()):
                    res = obr.process_image(cand, full_frame=True)
            if callable(score_fn) and isinstance(score_fn(res), (int, float)):
                score = float(score_fn(res))
            else:
                score = 1.0 if (res.get("readable") and str(res.get("text", "")).strip()) else -1.0
            if best_result is None or score > best_score:
                best_result, best_frame, best_score = res, cand, score
            text = str(res.get("text", ""))
            if score >= 0 and UNKNOWN_CELL_CHAR not in text:
                break  # clean read: don't spend time on older buffered frames
        return best_result, best_frame

    def _start_readout_thread(self, result: Dict[str, Any]) -> None:
        """Launch interruptible letter-by-letter + word-by-word readout."""
        self._stop_readout(announce_stopped=False)
        self._stop_readout_event.clear()
        self._is_reading = True
        self._readout_thread = threading.Thread(
            target=self._readout_worker,
            args=(result,),
            daemon=True,
        )
        self._readout_thread.start()

    def _speak_completed_word(self, word_chars: List[str], has_unknown: bool) -> None:
        """
        Step 2 (Pronounce Word):
        Pause briefly, then pronounce the full word using the active language's audio pipeline:
        - In Filipino mode: prioritize matching brailce/audio/filipino/word_*.wav files
          before falling back to Filipino TTS.
        - In English mode: use existing English audio/TTS.
        """
        speech = getattr(self.app, "speech", None)
        if not speech or not word_chars or has_unknown:
            return
        word = "".join(word_chars)
        if len(word) <= 1:
            return

        lang = self._lang()
        if lang == "fil":
            try:
                from brailce.speech.filipino_engine import get_filipino_word_path
                fil_word_wav = get_filipino_word_path(word)
                if fil_word_wav and os.path.isfile(fil_word_wav) and os.path.getsize(fil_word_wav) > 44:
                    played = AudioDeviceCoordinator.play_wav_file(fil_word_wav, owner="scanner", timeout=5.0)
                    if played:
                        return
            except Exception as exc:
                logger.debug("Failed playing filipino word wav for '%s': %s", word, exc)

        if lang == "fil" and hasattr(speech, "speak_word_now"):
            # Blocking: the readout (and its return to the live preview) waits for
            # the word, so a slow first-time synthesis can no longer be dropped.
            speech.speak_word_now(word, max_wait=6.0)
        elif hasattr(speech, "speak_word_clean"):
            speech.speak_word_clean(word, interrupt=False)
        elif hasattr(speech, "speak_word"):
            speech.speak_word(word)
        else:
            speech.speak_text(word, interrupt=False)

    PHRASE_PAUSE_S: float = 0.6

    def _speak_whole_phrase(self, result: Dict[str, Any]) -> None:
        """Say all the scanned words together as one natural phrase and wait for it."""
        speech = getattr(self.app, "speech", None)
        phrase = " ".join((self.scanned_text or self._cased_text(result.get("cells") or [])
                           or str(result.get("text", ""))).split()).lower()
        if not speech or not phrase or not self._speak_phrase_enabled():
            return
        try:
            engine = getattr(speech, "filipino_engine", None)
            if self._lang() == "fil" and engine is not None and hasattr(engine, "speak_filipino"):
                engine.speak_filipino(phrase, max_wait=8.0)  # returns after it has played
                return
            speech.speak_text(phrase, interrupt=False)
            # speak_text only queues: wait for it to start, then until the speaker is free
            limit = time.monotonic() + 3.0 + 0.6 * len(phrase.split())
            started = False
            while time.monotonic() < limit and not self._stop_readout_event.wait(0.1):
                playing = getattr(AudioDeviceCoordinator, "_active_process", None) is not None
                started = started or playing
                if started and not playing:
                    break
                if not started and time.monotonic() > limit - 0.6 * len(phrase.split()):
                    break  # nothing started within 3 s
        except Exception as exc:
            logger.debug("Whole-phrase readout failed: %s", exc)

    def _speak_phrase_enabled(self) -> bool:
        cfg = getattr(self.app, "config", None)
        if cfg and hasattr(cfg, "get"):
            val = cfg.get("vision", "speak_whole_phrase", default=True)
            if isinstance(val, bool):
                return val
        return True

    def _prefetch_words(self, cells: List[Dict[str, Any]], speech: Any) -> None:
        """Start preparing every scanned word's audio now, while the letters are being
        spelled, so the word is spoken right after its letters (no synthesis wait)."""
        if not speech or not hasattr(speech, "prefetch_word"):
            return
        words: List[str] = []
        cur: List[str] = []
        bad = False
        key = None
        for c in cells:
            k = (c.get("line_index", 0), c.get("word_index", 0))
            if key is not None and k != key:
                if cur and not bad:
                    words.append("".join(cur))
                cur, bad = [], False
            key = k
            kind = c.get("kind", "char")
            if kind == "indicator":
                continue
            ch = str(c.get("char", "")).upper()
            if kind == "unknown" or not ch.strip():
                bad = True
                continue
            cur.append(ch)
        if cur and not bad:
            words.append("".join(cur))
        for w in dict.fromkeys(words):
            if len(w) > 1:
                speech.prefetch_word(w)

    RAW_FRAMES_KEEP = 40

    def _save_raw_frame(self, frame: Any, result: Dict[str, Any]) -> None:
        """Keep the untouched camera frame of each scan (debug_scan/raw_<time>_<text>.jpg,
        newest RAW_FRAMES_KEEP only) so misreads can be reproduced offline; the
        annotated scan_*.jpg images have overlays drawn on them."""
        if frame is None or os.environ.get("BRAILCE_SAVE_RAW_SCANS", "1") == "0":
            return
        try:
            import cv2
            import glob
            out_dir = os.path.abspath("debug_scan")
            os.makedirs(out_dir, exist_ok=True)
            text = str(result.get("text", "")) if result.get("readable") else str(result.get("reason", "none"))
            tag = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")[:24] or "none"
            path = os.path.join(out_dir, f"raw_{time.strftime('%Y%m%d_%H%M%S')}_{tag}.jpg")
            cv2.imwrite(path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            old = sorted(glob.glob(os.path.join(out_dir, "raw_*.jpg")))
            for p in old[:-self.RAW_FRAMES_KEEP]:
                try:
                    os.remove(p)
                except OSError:
                    pass
        except Exception as exc:
            logger.debug("Could not save raw scan frame: %s", exc)

    @staticmethod
    def _display_batch(display: Any) -> Any:
        """Group several display calls into one LCD flush when the driver supports it."""
        batch = getattr(display, "batch", None)
        if callable(batch):
            try:
                return batch()
            except Exception:
                pass
        import contextlib
        return contextlib.nullcontext()

    def _readout_worker(self, result: Dict[str, Any]) -> None:
        """
        Systematically read decoded cells:
          1. Each cell letter/digit spoken & displayed (show_braille + show_character)
          2. Completed word/number spoken cleanly at word end
          3. Unknown cell spoken as SCANNER_UNKNOWN_CELL
        Interrupts cleanly whenever _stop_readout_event is set.
        """
        lang = self._lang()
        speech = getattr(self.app, "speech", None)
        display = getattr(self.app, "display", None)
        cells: List[Dict[str, Any]] = list(result.get("cells") or [])
        self._prefetch_words(cells, speech)

        try:
            if not cells:
                text = str(result.get("text", "")).strip()
                if text and speech:
                    speech.speak_text(text, interrupt=False)
                return

            caps = self._capital_flags(cells)
            cur_word: List[str] = []
            cur_has_unknown = False
            any_unknown = False
            words_spoken = 0
            prev_word_idx: Optional[int] = None
            prev_line_idx: Optional[int] = None

            for cell_no, cell in enumerate(cells):
                if self._stop_readout_event.is_set():
                    return

                word_idx = cell.get("word_index", 0)
                line_idx = cell.get("line_index", 0)

                if prev_word_idx is not None and (word_idx != prev_word_idx or line_idx != prev_line_idx):
                    if cur_word:
                        self._stop_readout_event.wait(self._get_word_pause_s())
                        self._speak_completed_word(cur_word, cur_has_unknown)
                        words_spoken += 1
                    cur_word = []
                    cur_has_unknown = False
                    pause = self.LINE_PAUSE_S if (prev_line_idx is not None and line_idx != prev_line_idx) else self._get_word_pause_s()
                    if self._stop_readout_event.wait(pause):
                        return

                prev_word_idx = word_idx
                prev_line_idx = line_idx

                kind = cell.get("kind", "char")
                ch = str(cell.get("char", ""))
                dots_str = str(cell.get("dots_str", ""))

                if kind == "indicator":
                    continue

                ch = str(cell.get("char", "")).upper()
                is_cap = caps[cell_no] and ch.isalpha()
                # Letters show lowercase unless the Braille capital sign came before them
                shown = ch if is_cap else ch.lower()

                if display:
                    # One steady result screen (character + Braille cell + scanned text),
                    # sent to the LCD in a single flush. Alternating it with the camera
                    # frame every letter made the slow SPI panel tear and flicker.
                    with self._display_batch(display):
                        if hasattr(display, "show_character"):
                            display.show_character(shown)
                        if dots_str and hasattr(display, "show_braille"):
                            display.show_braille(shown, dots_str, "")
                        if self.scanned_text and hasattr(display, "show_text_buffer"):
                            display.show_text_buffer(self.scanned_text)

                if kind == "unknown" or not ch.strip():
                    cur_has_unknown = any_unknown = True
                    if speech:
                        speech.speak_text(get_string("SCANNER_UNKNOWN_CELL", lang), interrupt=False)
                    if self._stop_readout_event.wait(self._get_char_pace_s()):
                        return
                    continue

                cur_word.append(ch)
                if is_cap and self._announce_capital_sign():
                    self._speak_capital()
                self._speak_letter(ch)

                if self._stop_readout_event.wait(self._get_char_pace_s()):
                    return

            if cur_word and not self._stop_readout_event.is_set():
                if not cur_has_unknown:
                    self._stop_readout_event.wait(self._get_word_pause_s())
                self._speak_completed_word(cur_word, cur_has_unknown)
                words_spoken += 1
                # Two or more words: after the last word, say the whole line once,
                # naturally ("sixth event"), so the pupil hears it as a phrase.
                if words_spoken >= 2 and not any_unknown and not self._stop_readout_event.is_set():
                    if not self._stop_readout_event.wait(self.PHRASE_PAUSE_S):
                        self._speak_whole_phrase(result)
                if not self._stop_readout_event.is_set():
                    self._stop_readout_event.wait(1.5)
        finally:
            if not self._stop_readout_event.is_set():
                # Show the final text while the live preview is still paused, so the
                # preview thread never draws over the result screen mid-update.
                if display and self.scanned_text:
                    display.show_text_buffer(self.scanned_text)
                self._stop_readout_event.wait(0.6)
                self._is_reading = False
                self._is_scanning = False
                # Auto-return to live preview and distance guidance
                self._reset_scan_state()
            else:
                self._is_reading = False
                self._is_scanning = False
            if self._stop_readout_event.is_set():
                # Cancelled by Esc or keypress: clear locks so preview resumes
                self.scanned_text = None
                self._last_result = None
                self._scanned_frame = None
                self._braille_detected = None
                self._distance_state = "no_braille"
                self._last_distance_announced_state = None

    def on_enter(self) -> None:
        logger.info("Entered Scanner Mode.")
        self._distance_ok_muted = False
        self.scanned_text = None
        self._last_result = None
        self._is_scanning = False
        self._is_reading = False
        self._braille_detected = None
        self._latest_frame = None
        self._sharp_frames.clear()
        self._camera_error_reported = False
        self._stop_readout_event.clear()

        if getattr(self.app, "display", None):
            # show_mode() already draws the scanner screen; clear() would first redraw
            # the PREVIOUS mode's screen, and a second viewfinder draw is redundant.
            with self._display_batch(self.app.display):
                self.app.display.show_mode(self.mode_type)
                self.app.display.show_status(get_string("SCANNER_READY", self._lang()))

        self._set_camera_paused(False)
        self._preview_running = True
        if self._preview_thread is None or not self._preview_thread.is_alive():
            self._preview_thread = threading.Thread(target=self._preview_loop, daemon=True, name="scanner-preview")
            self._preview_thread.start()
        if self._detector_thread is None or not self._detector_thread.is_alive():
            self._detector_thread = threading.Thread(target=self._detection_worker, daemon=True, name="scanner-detector")
            self._detector_thread.start()

    def on_exit(self) -> None:
        logger.info("Exited Scanner Mode.")
        self._preview_running = False
        self._is_scanning = False
        self._stop_readout(announce_stopped=False)
        self._braille_detected = None
        self._latest_frame = None
        self._sharp_frames.clear()
        if self._preview_thread and self._preview_thread.is_alive():
            self._preview_thread.join(timeout=0.2)
        if self._detector_thread and self._detector_thread.is_alive():
            self._detector_thread.join(timeout=0.2)
        if getattr(self.app, "display", None):
            self.app.display.close_camera_preview()
        self._set_camera_paused(True)

    def _set_camera_paused(self, paused: bool) -> None:
        """The camera only reads frames while Scanner Mode is on screen."""
        setter = getattr(getattr(self.app, "camera", None), "set_paused", None)
        if callable(setter):
            try:
                setter(paused)
            except Exception:
                logger.debug("Camera pause/resume failed.", exc_info=True)
