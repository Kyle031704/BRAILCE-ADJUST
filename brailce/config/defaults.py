"""
Brailce Default Configuration
===============================

Defines the complete default configuration dictionary.

All keys and their default values are declared here.
The config loader merges user-supplied config.json on top of these defaults.
"""

from __future__ import annotations

from typing import Any, Dict

DEFAULT_CONFIG: Dict[str, Any] = {
    # ---- System ----
    "system": {
        "simulation_mode": True,
        "debug": False,
        "log_level": "INFO",
    },

    # ---- Input ----
    "input": {
        # "keyboard" (default): AUTO - direct USB /dev/input input (evdev)
        #     when available (headless-safe, no SSH needed), else the
        #     keyboard hook/terminal simulation; "evdev" forces the direct
        #     USB path; "terminal" forces the hook/terminal path;
        #     "gpio" for Raspberry Pi hardware keypad (future)
        "device": "keyboard",
        # Optional substring filter on the USB keyboard device name for the
        # direct evdev path ("" = accept any keyboard)
        "usb_name_match": "",
        # Ignore a second press of the same key within this many ms (keypad
        # switch bounce: "h" -> "hh"). 0 = off.
        "repeat_guard_ms": 150,
        # evdev name of the keypad key that works as Fn (Fn + "+" / "-" = volume,
        # Fn + Enter = say the last word / sentence again). tools/key_probe.py shows
        # what each key sends.
        "fn_key": "KEY_FN",
        # Extra keys: {"KEY_...": app key name}, e.g. {"KEY_F13": "repeat"}
        "key_map": {},
        # GPIO pin assignments — only used when device == "gpio"
        "gpio_pins": {
            "mode": None,
            "volume_up": None,
            "volume_down": None,
            "backspace": None,
            "clear": None,
            "enter": None,
            "space": None,
        },
        # Key-matrix dimensions — only used when a matrix keypad is configured
        "key_matrix": {
            "rows": None,
            "columns": None,
            "row_pins": [],
            "column_pins": [],
        },
    },

    # ---- Braille ----
    "braille": {
        # Paths to JSON mapping files (relative to project root)
        "mapping_files": [
            "brailce/braille/mappings/letters.json",
            "brailce/braille/mappings/numbers.json",
            "brailce/braille/mappings/punctuation.json",
            "brailce/braille/mappings/math.json",
        ],
        # Whether to load optional Nemeth math mappings
        "load_nemeth": False,
        "nemeth_file": "brailce/braille/mappings/nemeth.json",
    },

    # ---- Speech ----
    "speech": {
        "enabled": True,
        "engine": "piper",
        "character_engine": "piper",
        "text_engine": "piper",
        "behavior": "character_and_word",
        "voice": "en",
        "rate": 165,
        "pitch": 52,
        "volume": 100,
        # Speaker loudness (brailce/speech/speaker_master.py): 0 = original sound.
        # config.json sets the value measured by ear with tools/loudness_listen_test.py.
        "loudness_boost_db": 0.0,
        "loudness_ceiling": 28000,
        "loudness_highpass_hz": 180,
        # USB headphones / USB speaker, when plugged in, play instead of the built-in
        # speaker (original sound, no loudness boost). false = always the built-in speaker.
        "prefer_usb_audio": True,
        # Bluetooth headphones (tools/setup_bluetooth_audio.sh; "BT" + Enter in Free
        # Input connects them). false = never look for a Bluetooth headset.
        "bluetooth_audio": True,
        # Mode announcement on Space+Enter: "first_time" = name + instruction the first
        # time each mode is entered after start-up, then only the name; "always" = always
        # with the instruction; "name_only" = only the name ("Math Mode").
        "mode_intro": "first_time",
        "filipino_pitch_semitones": 0.0,
        "word_gap_ms": 5,
        "speak_each_character": True,
        "speak_words": True,
        "speak_control_events": False,
        # Backspace says which character it removed ("a, deleted" / "Binura ang letrang ey.")
        "speak_deleted_character": True,
        # Voice for single letters in Filipino mode: "filipino" (default) or "english"
        "filipino_letter_voice": "filipino",
        # Letter naming style in Filipino mode: "english_names" (ey, bi, si, ...) or "abakada" (ah, ba, ka, ...)
        "filipino_letter_style": "english_names",
        # Filipino voice architecture: "friendly_prerendered_plus_offline" (default) or "offline_only"
        "filipino_voice": "friendly_prerendered_plus_offline",
        "filipino_offline_only": True,
        # Filipino speech rate multiplier
        "filipino_speed": 1.0,
        # Filipino synthesis rate setting for edge-tts build
        "filipino_rate": "-5%",
        # Inter-word gap inside a clause for offline concatenation (ms)
        "filipino_word_gap_ms": 30,
        # Clause pause at comma / colon / semicolon (ms)
        "filipino_comma_pause_ms": 220,
        # Sentence pause at period / exclamation / question mark (ms)
        "filipino_sentence_pause_ms": 380,
        # Inter-character pause during spell-out in Scanner and Free Input (ms)
        "filipino_char_gap_ms": 200,
        # Maximum speech queue size before dropping events
        "max_queue_size": 50,
    },

    # ---- Sound Effects ----
    "sound": {
        "enabled": False,
        "volume": 0,
    },

    # ---- Display ----
    "display": {
        # "console" for laptop, "ili9488" for Raspberry Pi TFT
        "driver": "console",
        "width": 480,
        "height": 320,
        "show_braille_unicode": True,
        "show_braille_dots": True,
        "show_braille_visual": True,
    },

    # ---- AI ----
    "ai": {
        "enabled": True,
        "host": "http://127.0.0.1:11434",
        "model": "MODEL_NAME_HERE",
        "timeout_seconds": 30,
        "max_response_tokens": 80,
        "temperature": 0.5,
        "system_prompt": (
            "You are Brailce, a friendly voice assistant for Grade 1 Braille learners. "
            "Answer ONLY the user's actual question in 1 to 2 short, complete sentences. "
            "Never mention math unless the user asks a math question. "
            "Always finish your sentence completely."
        ),
    },

    # ---- Logging / Analytics ----
    "logging": {
        "enabled": True,
        "log_directory": "logs",
        "csv_filename_prefix": "brailce_session",
        "log_characters": True,
        "log_mode_changes": True,
        "log_ai_interactions": True,
        "log_errors": True,
        "record_timing": True,
    },

    # ---- Power ----
    "power": {
        # "auto" (default): real sysfs battery when a capacity source exists
        # (/sys/class/power_supply/*/capacity), else the simulated behavior.
        # "sysfs", "simulated", and "rpi" (I2C UPS HAT) remain selectable.
        # NOTE: battery HATs that do not expose /sys/class/power_supply make
        # "auto" fall back to simulated -- a HAT-specific driver may be needed.
        "driver": "auto",
        "low_battery_threshold": 15,
        "poll_interval_seconds": 60,
        # Background battery poller interval (LCD refresh + announcements)
        "poll_seconds": 30,
        # Safe shutdown power button:
        # shutdown_gpio: BCM pin number when a power switch is wired (e.g. 17); null = disabled.
        # shutdown_requires_backspace: when True, pressing both Backspace and the
        # power button at the same time triggers safe shutdown.
        "shutdown_gpio": None,
        "shutdown_hold_seconds": 2.0,
        # Internal pull-up: wire the button between the pin and GND
        "shutdown_pull_up": True,
        "shutdown_requires_backspace": False,
        # "hold" (2s long press on momentary button) or "release" (latching NO switch unlatched)
        "shutdown_trigger": "hold",
    },

    # ---- Vision ----
    "vision": {
        # "auto" to probe USB then Picamera, "usb" for USB webcam, "picamera" for Pi Cam v2, "simulated" for file/test
        "driver": "auto",
        "usb_device": 0,
        "autofocus": True,
        "focus_value": -1,
        "resolution": [1280, 720],
        "still_resolution": [1920, 1080],
        "model_path": "brailce/vision/yolov8_braille.pt",
        "confidence_threshold": 0.42,  # Lowered from 0.60; real partial Braille pages scored ~0.47-0.58
        "iou_threshold": 0.45,
        "use_yolo_secondary": False,
        # Say "capital" / "malaking titik" before a letter marked with the capital sign
        "announce_capital_sign": True,
        "speak_whole_phrase": True,  # Scanner: after the last word, say the whole line once
        # Scanner gives up and says "No braille detected" when a scan takes longer than this
        "scan_timeout_seconds": 12.0,
        "test_image_path": "",
    },
}
