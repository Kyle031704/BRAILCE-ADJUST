"""
Brailce – 100% Offline Grade 1 Filipino Playback Engine
=======================================================

Provides pure offline vocal feedback for Grade 1 Filipino (FIL) using ONE
consistent Filipino voice (sherpa-onnx MMS-TTS tgl VITS model):
1. Pre-rendered Studio Audio Bank (brailce/audio/filipino/word_<word>.wav,
   mode_*.wav, switched_*.wav, thinking_fil.wav, char_*.wav) generated from
   sherpa-onnx MMS-TTS tgl VITS and loudness/format-standardized to 22050 Hz mono s16.
2. Live offline synthesis via sherpa-onnx MMS-TTS tgl VITS (brailce/models/filipino/model.onnx)
   for any unseen Filipino sentence, math explanation, or AI response, cached to disk
   and played strictly through AudioDeviceCoordinator.play_wav_file().
3. Pure offline cached-word concatenation fallback if sherpa_onnx binary/model is missing
   (never falls back to online edge-tts or English Ryan phonetic respelling).
"""

from __future__ import annotations

import hashlib
import logging
import os
import queue
import re
import socket
import tempfile
import threading
import time
import wave
from typing import Optional, List, Tuple, Any

import numpy as np

from brailce.i18n.fil_lexicon import apply_filipino_lexicon
from brailce.speech.audio_device import AudioDeviceCoordinator
from brailce.speech.audio_normalize import (
    DEFAULT_POST_SILENCE_MS,
    DEFAULT_PRE_SILENCE_MS,
    TARGET_SAMPLE_RATE,
    resample_mono_pcm,
    standardize_wav_file,
)
from brailce.speech.base import SpeechEngine

logger = logging.getLogger(__name__)


_LAST_INTERNET_CHECK_TIME = 0.0
_LAST_INTERNET_CHECK_RESULT = False

def is_internet_available(cache_ttl_s: float = 5.0) -> bool:
    """Fast check whether an internet connection is actively reachable."""
    global _LAST_INTERNET_CHECK_TIME, _LAST_INTERNET_CHECK_RESULT
    now = time.time()
    if now - _LAST_INTERNET_CHECK_TIME < cache_ttl_s:
        return _LAST_INTERNET_CHECK_RESULT
    try:
        sock = socket.create_connection(("1.1.1.1", 53), timeout=0.25)
        sock.close()
        _LAST_INTERNET_CHECK_RESULT = True
    except Exception:
        _LAST_INTERNET_CHECK_RESULT = False
    _LAST_INTERNET_CHECK_TIME = now
    return _LAST_INTERNET_CHECK_RESULT


def _fft_resample(samples: Any, target_len: int) -> Any:
    """FFT resampling (same method as scipy.signal.resample). Uses scipy when it is
    installed (PC), numpy otherwise (the Pi venv has no scipy)."""
    try:
        from scipy import signal
        return signal.resample(samples, target_len)
    except ImportError:
        pass
    x = np.asarray(samples, dtype=np.float64)
    n = x.size
    if n == 0 or target_len <= 0:
        return np.zeros(max(0, target_len))
    spec = np.fft.rfft(x)
    out = np.zeros(target_len // 2 + 1, dtype=complex)
    k = min(spec.size, out.size)
    out[:k] = spec[:k]
    return np.fft.irfft(out, n=target_len) * (target_len / n)


def pitch_shift_pcm(samples: Any, semitones: float, sr: int = TARGET_SAMPLE_RATE) -> Any:
    """
    Fast, dependency-light phase-vocoder pitch shifter in pure numpy.
    Raises pitch by the given semitones while preserving duration and formants.
    """
    if abs(semitones) < 0.05 or getattr(samples, "size", 0) < 512:
        return samples
    try:
        import numpy as np

        factor = 2.0 ** (semitones / 12.0)
        target_len = samples.size
        n_fft = 1024
        hop = n_fft // 4
        synth_hop = int(round(hop / factor))
        if synth_hop < 1:
            return samples

        window = np.hanning(n_fft)
        padded = np.pad(samples.astype(np.float64), (0, n_fft), mode="constant")
        num_frames = samples.size // hop
        if num_frames < 2:
            return samples

        frames = np.lib.stride_tricks.as_strided(
            padded,
            shape=(num_frames, n_fft),
            strides=(padded.strides[0] * hop, padded.strides[0]),
        )
        stft = np.fft.rfft(frames * window, axis=1)

        phase_adv = np.linspace(0, np.pi * 2 * hop, n_fft // 2 + 1)
        out_stft = np.zeros_like(stft)
        phase = np.angle(stft[0])
        out_stft[0] = stft[0]

        for i in range(1, num_frames):
            mag = np.abs(stft[i])
            dphase = np.angle(stft[i]) - np.angle(stft[i - 1]) - phase_adv
            dphase = dphase - 2 * np.pi * np.round(dphase / (2 * np.pi))
            freq = (phase_adv + dphase) / hop
            phase += freq * synth_hop
            out_stft[i] = mag * np.exp(1j * phase)

        out_len = num_frames * synth_hop + n_fft
        out_arr = np.zeros(out_len, dtype=np.float64)
        win_sum = np.zeros(out_len, dtype=np.float64)
        inv_frames = np.fft.irfft(out_stft, axis=1) * window

        for i in range(num_frames):
            st = i * synth_hop
            out_arr[st : st + n_fft] += inv_frames[i]
            win_sum[st : st + n_fft] += window ** 2

        mask = win_sum > 1e-4
        out_arr[mask] /= win_sum[mask]

        x_old = np.linspace(0, 1, out_arr.size)
        x_new = np.linspace(0, 1, target_len)
        resampled = np.interp(x_new, x_old, out_arr)
        return resampled
    except Exception as exc:
        logger.debug("pitch_shift_pcm error: %s", exc)
        return samples


def _pad_wav_with_silence(wav_path: str, pre_ms: int = 120, post_ms: int = 180) -> None:
    """Prepend digital zero PCM silence and append post-silence to WAV file with gentle envelope."""
    try:
        import numpy as np

        with wave.open(wav_path, "rb") as wf:
            params = wf.getparams()
            raw = wf.readframes(wf.getnframes())

        if params.sampwidth == 2 and len(raw) >= 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float64)
            # Gentle envelope on edges to eliminate click/pop
            fade_len = min(int(params.framerate * 0.005), arr.size // 4)
            if fade_len > 1:
                fade_in = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, fade_len)))
                fade_out = 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, fade_len)))
                arr[:fade_len] *= fade_in
                arr[-fade_len:] *= fade_out
            pcm = np.clip(np.round(arr), -32767, 32767).astype(np.int16).tobytes()
        else:
            pcm = raw

        bytes_per_sample = params.sampwidth * params.nchannels
        pre_silence = b"\x00" * bytes_per_sample * int(params.framerate * (pre_ms / 1000.0))
        post_silence = b"\x00" * bytes_per_sample * int(params.framerate * (post_ms / 1000.0))

        with wave.open(wav_path, "wb") as wf:
            wf.setparams(params)
            wf.writeframes(pre_silence + pcm + post_silence)
    except Exception as exc:
        logger.debug("Silence padding error: %s", exc)


def _find_filipino_audio_dir() -> str:
    """Locate the pre-rendered Filipino audio cache directory."""
    local_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "audio", "filipino")
    )
    if os.path.isdir(local_dir):
        return local_dir
    home_dir = os.path.expanduser(os.path.join("~", "brailce", "brailce", "audio", "filipino"))
    if os.path.isdir(home_dir):
        return home_dir
    return local_dir


FILIPINO_AUDIO_DIR = _find_filipino_audio_dir()


def _find_filipino_sherpa_model_dir() -> Optional[str]:
    """Locate the sherpa-onnx Filipino model directory."""
    candidates = [
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "filipino")),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models", "filipino")),
        os.path.expanduser(os.path.join("~", "brailce", "brailce", "models", "filipino")),
    ]
    for d in candidates:
        model_path = os.path.join(d, "model.onnx")
        tokens_path = os.path.join(d, "tokens.txt")
        if os.path.isfile(model_path) and os.path.isfile(tokens_path):
            return d
    return None


def _load_sherpa_tts():
    """
    Load the offline Filipino MMS-TTS tgl VITS model, or None when it is missing.
    noise_scale 0.667 / noise_scale_w 0.8 / length_scale 1.05: natural rhythm and
    intonation. The old 0.01/0.01 made a flat, robotic voice; ASR checks on sample
    sentences were also clearer with these values.
    """
    model_dir = _find_filipino_sherpa_model_dir()
    if not model_dir:
        return None
    model_path = os.path.join(model_dir, "model.onnx")
    tokens_path = os.path.join(model_dir, "tokens.txt")
    try:
        import sherpa_onnx
        vits_config = sherpa_onnx.OfflineTtsVitsModelConfig(
            model=model_path,
            tokens=tokens_path,
            data_dir="",
            noise_scale=0.667,
            noise_scale_w=0.8,
            length_scale=1.05,
        )
        model_config = sherpa_onnx.OfflineTtsModelConfig(
            vits=vits_config,
            num_threads=4,
            debug=False,
            provider="cpu",
        )
        tts = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=model_config))
        logger.info("Initialized sherpa_onnx.OfflineTts (num_threads=4) with model: %s", model_path)
        return tts
    except Exception as exc:
        logger.warning("Failed to initialize sherpa_onnx.OfflineTts: %s", exc)
        return None


FILIPINO_CHAR_FILENAMES = {
    # Letters A-Z
    **{chr(c): f"char_{chr(c)}.wav" for c in range(ord("A"), ord("Z") + 1)},
    **{chr(c).lower(): f"char_{chr(c)}.wav" for c in range(ord("A"), ord("Z") + 1)},
    # Digits 0-9
    **{str(d): f"char_{d}.wav" for d in range(10)},
    # Math & Punctuation
    "+": "char_plus.wav",
    "-": "char_minus.wav",
    "*": "char_times.wav",
    "/": "char_divide.wav",
    "=": "char_equals.wav",
    ".": "char_period.wav",
    ",": "char_comma.wav",
    "?": "char_question.wav",
    "!": "char_exclamation.wav",
    "#": "char_hash.wav",
    "'": "char_apostrophe.wav",
    ":": "char_colon.wav",
    ";": "char_semicolon.wav",
    " ": "char_space.wav",
}

FILIPINO_MODE_FILENAMES = {
    "free_input": "mode_free_input.wav",
    "math": "mode_math.wav",
    "ai_assistant": "mode_ai.wav",
    "ai": "mode_ai.wav",
    "scanner": "mode_scanner.wav",
}


def get_filipino_character_path(char: str) -> Optional[str]:
    """
    Return path to cached Filipino character WAV if it exists on disk.
    Case-safe for Linux / Raspberry Pi: single letters A-Z strictly resolve to char_{UPPER}.wav.
    """
    if not char:
        return None
    clean = char.strip()
    cache_dir = _find_filipino_audio_dir()
    if len(clean) == 1 and clean.isalpha():
        upper_p = os.path.join(cache_dir, f"char_{clean.upper()}.wav")
        if os.path.isfile(upper_p):
            return upper_p

    fname = FILIPINO_CHAR_FILENAMES.get(clean)
    if not fname:
        upper = clean.upper()
        fname = FILIPINO_CHAR_FILENAMES.get(upper)
    if not fname:
        return None
    wav_path = os.path.join(cache_dir, fname)
    if os.path.isfile(wav_path):
        return wav_path
    return None


def get_filipino_mode_path(mode: Any) -> Optional[str]:
    """Return path to cached Filipino mode announcement WAV if it exists on disk."""
    mode_name = str(mode).lower()
    if hasattr(mode, "name"):
        mode_name = mode.name.lower()
    for key, fname in FILIPINO_MODE_FILENAMES.items():
        if key in mode_name:
            cache_dir = _find_filipino_audio_dir()
            wav_path = os.path.join(cache_dir, fname)
            if os.path.isfile(wav_path):
                return wav_path
    return None


def get_english_mode_path(mode: Any) -> Optional[str]:
    """Return path to cached English mode announcement WAV if it exists on disk."""
    mode_name = str(mode).lower()
    if hasattr(mode, "name"):
        mode_name = mode.name.lower()
    mapping = {
        "free_input": "mode_free_input_en.wav",
        "math": "mode_math_en.wav",
        "ai_assistant": "mode_ai_en.wav",
        "ai": "mode_ai_en.wav",
        "scanner": "mode_scanner_en.wav",
    }
    for key, fname in mapping.items():
        if key in mode_name:
            p1 = os.path.join(os.path.dirname(__file__), "..", "audio", "characters", fname)
            if os.path.isfile(p1):
                return p1
            p2 = os.path.join(os.path.dirname(__file__), "..", "audio", "filipino", fname)
            if os.path.isfile(p2):
                return p2
    return None


def get_filipino_word_path(word: str) -> Optional[str]:
    """
    Return path to cached Filipino word WAV if it exists on disk.
    Preserves internal hyphens (e.g. 'labing-isa', 'nag-iisip') and handles digits.
    """
    raw = word.strip().lower().rstrip(".,!?:;")
    if not raw:
        return None
    cache_dir = _find_filipino_audio_dir()
    # 1. Exact hyphen-preserving slug (e.g. 'labing-isa')
    slug_hyphen = re.sub(r"[^a-z0-9\-]", "", raw.replace("'", ""))
    # 2. Compact alphanumeric slug (e.g. 'dalawamput', 'labingisa')
    slug_plain = re.sub(r"[^a-z0-9]", "", raw)

    candidates = []
    if slug_hyphen:
        candidates.append(f"word_{slug_hyphen}.wav")
    if slug_plain and slug_plain != slug_hyphen:
        candidates.append(f"word_{slug_plain}.wav")

    # Map phonetic pronunciations to cached word WAVs
    phonetic_to_word = {
        "breyl": "braille",
        "breyls": "brailce",
        "greyd": "grade",
        "ey-ay": "ai",
        "eyay": "ai",
        "mowd": "mode",
        "iskaner": "scanner",
        "ispeys": "space",
        "bak-ispeys": "backspace",
        "bakispeys": "backspace",
    }
    orig = phonetic_to_word.get(slug_hyphen) or phonetic_to_word.get(slug_plain)
    if orig:
        candidates.append(f"word_{orig}.wav")

    for fname in candidates:
        wav_path = os.path.join(cache_dir, fname)
        if os.path.isfile(wav_path) and os.path.getsize(wav_path) > 44:
            return wav_path
    return None


def get_filipino_mid_word_path(word: str) -> Optional[str]:
    """
    Mid-sentence recording of a word (audio/filipino/mid/<slug>.wav, built by
    tools/build_filipino_mid_words.py): same voice, continuing tone, used for every
    word of an offline sentence except the last. Same slug as word_<slug>.wav.
    """
    bank = get_filipino_word_path(word)
    if not bank:
        return None
    slug = os.path.basename(bank)[len("word_"):-len(".wav")]
    path = os.path.join(os.path.dirname(bank), "mid", f"{slug}.wav")
    if os.path.isfile(path) and os.path.getsize(path) > 44:
        return path
    return None


def get_filipino_end_word_path(word: str) -> Optional[str]:
    """
    Sentence-final recording of a word (audio/filipino/end/<slug>.wav), recorded at the
    end of "Ito ay para sa iyo, <word>." so it falls naturally in the same register as
    the mid forms. The isolated word_<slug>.wav sits ~6 semitones higher.
    """
    bank = get_filipino_word_path(word)
    if not bank:
        return None
    slug = os.path.basename(bank)[len("word_"):-len(".wav")]
    path = os.path.join(os.path.dirname(bank), "end", f"{slug}.wav")
    if os.path.isfile(path) and os.path.getsize(path) > 44:
        return path
    return None


def get_language_announcement_path(lang: str) -> Optional[str]:
    """Return path to language switch announcement WAV."""
    cache_dir = _find_filipino_audio_dir()
    filename = "switched_fil.wav" if lang.lower() == "fil" else "switched_en.wav"
    wav_path = os.path.join(cache_dir, filename)
    if os.path.isfile(wav_path):
        return wav_path
    return None


def get_thinking_audio_path() -> Optional[str]:
    """Return path to thinking_fil.wav if it exists on disk."""
    cache_dir = _find_filipino_audio_dir()
    wav_path = os.path.join(cache_dir, "thinking_fil.wav")
    if os.path.isfile(wav_path):
        return wav_path
    return None


def filipino_to_phonetic(text: str) -> str:
    """
    100% Offline Filipino-to-Phonetic Transcriber.
    Maps standard 26-letter A-Z Tagalog/Filipino words into phonetic vowel
    syllables so English Piper TTS pronounces Tagalog vowels with natural clarity.
    
    Rules:
      - "mga" -> "mang ah"
      - "ng" -> "nang"
      - Vowels:
          a -> ah
          e -> eh
          i -> ee
          o -> oh
          u -> oo
          ay -> eye
          oy -> oy
          aw -> ow
    """
    tokens = text.strip().split()
    converted_tokens: List[str] = []

    for raw_token in tokens:
        word = raw_token.strip().lower().rstrip(".,!?:;")
        if not word:
            continue

        # Keep "braille" intact as "braille" (no Tagalog phonetic mangling)
        if word == "braille":
            converted_tokens.append("braille")
            continue

        # Keep numbers/digits intact as numbers
        if word.isdigit():
            converted_tokens.append(word)
            continue

        # Common Tagalog grammatical markers
        if word == "mga":
            converted_tokens.append("mang ah")
            continue
        if word == "ng":
            converted_tokens.append("nang")
            continue
        if word == "ang":
            converted_tokens.append("ahng")
            continue
        if word == "sa":
            converted_tokens.append("sah")
            continue
        if word == "at":
            converted_tokens.append("aht")
            continue
        if word == "ay":
            converted_tokens.append("eye")
            continue

        # Diphthongs
        w = word
        w = re.sub(r"ay\b", "__EYE__", w)
        w = re.sub(r"oy\b", "__OY__", w)
        w = re.sub(r"aw\b", "__OW__", w)
        w = re.sub(r"iw\b", "__EEW__", w)

        # Tagalog vowel transcription
        # Map a, e, i, o, u to phonemic equivalents
        w = re.sub(r"a", "ah ", w)
        w = re.sub(r"e", "eh ", w)
        w = re.sub(r"i", "ee ", w)
        w = re.sub(r"o", "oh ", w)
        w = re.sub(r"u", "oo ", w)

        # Restore diphthongs
        w = w.replace("__EYE__", "eye")
        w = w.replace("__OY__", "oy")
        w = w.replace("__OW__", "ow")
        w = w.replace("__EEW__", "eew")

        # Clean spaces
        phonetic_word = " ".join(w.split())
        converted_tokens.append(phonetic_word)

    result = " ".join(converted_tokens).strip()
    if result and not result.endswith("."):
        result += "."
    return result


TAGALOG_ONES = {
    0: "sero",
    1: "isa",
    2: "dalawa",
    3: "tatlo",
    4: "apat",
    5: "lima",
    6: "anim",
    7: "pito",
    8: "walo",
    9: "siyam",
    10: "sampu",
}

TAGALOG_TEENS = {
    11: "labing-isa",
    12: "labindalawa",
    13: "labintatlo",
    14: "labing-apat",
    15: "labinlima",
    16: "labing-anim",
    17: "labimpito",
    18: "labing-walo",
    19: "labinsiyam",
}

TAGALOG_TENS = {
    2: "dalawampu",
    3: "tatlumpu",
    4: "apatnapu",
    5: "limampu",
    6: "animnapu",
    7: "pitumpu",
    8: "walumpu",
    9: "siyamnapu",
}

TAGALOG_HUNDREDS = {
    1: "isang daan",
    2: "dalawang daan",
    3: "tatlong daan",
    4: "apat na daan",
    5: "limang daan",
    6: "anim na daan",
    7: "pitong daan",
    8: "walong daan",
    9: "siyam na daan",
}


def tagalog_number(n: int) -> str:
    """Convert an integer 0-999,999 into natural Tagalog number words."""
    if n < 0:
        return f"negatibong {tagalog_number(-n)}"
    if n in TAGALOG_ONES:
        return TAGALOG_ONES[n]
    if n in TAGALOG_TEENS:
        return TAGALOG_TEENS[n]
    if 20 <= n <= 99:
        tens = n // 10
        rem = n % 10
        if rem == 0:
            return TAGALOG_TENS[tens]
        return f"{TAGALOG_TENS[tens]}'t {TAGALOG_ONES[rem]}"
    if 100 <= n <= 999:
        hundreds = n // 100
        rem = n % 100
        if rem == 0:
            return TAGALOG_HUNDREDS[hundreds]
        return f"{TAGALOG_HUNDREDS[hundreds]} at {tagalog_number(rem)}"
    if 1000 <= n <= 999999:
        thousands = n // 1000
        rem = n % 1000
        t_str = tagalog_number(thousands)
        if t_str[-1] in "aeiou":
            prefix = f"{t_str}ng libo"
        elif t_str.endswith("n"):
            prefix = f"{t_str}g libo"
        else:
            prefix = f"{t_str} na libo"
        if rem == 0:
            return prefix
        return f"{prefix} {tagalog_number(rem)}"
    return str(n)


# Words that do NOT take a linker (-ng / na) when they follow a number: grammar
# words, pronouns, math operator words. Any other word after a number is treated
# as the thing being counted, so "3 pangkat" is spoken "tatlong pangkat" and
# "4 pangkat" is spoken "apat na pangkat" (Filipino pang-angkop).
_NO_LINKER_AFTER_NUMBER = frozenset({
    "ay", "at", "ang", "ng", "nang", "sa", "pa", "ni", "kay", "mula", "kaya", "o",
    "upang", "para", "lang", "lamang", "din", "rin", "ba", "po", "ho", "naman",
    "nga", "kapag", "kung", "ito", "iyan", "iyon", "dito", "diyan", "doon",
    "hanggang", "ngunit", "pero", "tapos", "pagkatapos", "lahat", "muna", "na",
    "mo", "ko", "ka", "ako", "ikaw", "siya", "kami", "tayo", "kayo", "sila",
    "natin", "namin", "ninyo", "nila", "niya", "pala", "kasi", "dahil",
    "dagdag", "dagdagan", "bawas", "bawasan", "hatiin", "hinati", "beses",
    "pinarami", "paramihin", "katumbas", "punto", "plus", "minus", "times",
    "divided", "equals", "and", "or", "is",
})

_DIGIT_WORDS = {str(d): TAGALOG_ONES[d] for d in range(10)}


def _with_linker(number_words: str) -> str:
    """Attach the Filipino linker: vowel -> +ng, final n -> +g, else ' na'."""
    if number_words[-1:] in ("a", "e", "i", "o", "u"):
        return number_words + "ng"
    if number_words.endswith("n"):
        return number_words + "g"
    return number_words + " na"


_NUMBER_IN_TEXT = re.compile(
    r"(?<![\w.])(\d{1,6})(?:\.(\d{1,4}))?(?!\w)(?!\.\d)(?:(\s+na)(?=\s+[^\W\d_]))?"
    r"(?=(?:\s+([^\W\d_][\w'’-]*))?)",
    re.UNICODE,
)


def filipino_numbers_to_words(text: str) -> str:
    """
    Spell the digits in Filipino text as Tagalog words, with the correct linker
    before a counted noun. Keeps punctuation and casing of everything else, so it
    is safe for whole-sentence TTS (Edge Blessica) as well as the offline paths.

        "May 3 pangkat ng 4."   -> "May tatlong pangkat ng apat."
        "May 4 na pangkat."     -> "May apat na pangkat."
        "Ang 5 dagdagan ng 3"   -> "Ang lima dagdagan ng tatlo"
        "2.5"                   -> "dalawa punto lima"
    """
    if not text:
        return ""

    def _repl(m: re.Match) -> str:
        whole, frac, explicit_na, next_word = m.group(1), m.group(2), m.group(3), m.group(4)
        words = tagalog_number(int(whole))
        if frac:
            words = f"{words} punto {' '.join(_DIGIT_WORDS[d] for d in frac)}"
            return words + (explicit_na or "")
        if explicit_na:
            # Written "5 na pangkat": use the linker form ("limang pangkat").
            return _with_linker(words)
        if next_word and len(next_word) > 1 and next_word.lower() not in _NO_LINKER_AFTER_NUMBER:
            return _with_linker(words)
        return words

    return _NUMBER_IN_TEXT.sub(_repl, text)


def filipino_speech_text(text: str) -> str:
    """
    Prepare written Filipino text for whole-sentence synthesis: math symbols
    between numbers become Filipino words and digits become Tagalog number words
    with linkers. Punctuation is kept so the voice still phrases the sentence.
    """
    if not text:
        return ""
    s = text
    s = re.sub(r"(?<=\d)\s*\+\s*(?=\d)", " dagdagan ng ", s)
    s = re.sub(r"(?<=\d)\s*[-–]\s*(?=\d)", " bawasan ng ", s)
    s = re.sub(r"(?<=\d)\s*[*×]\s*(?=\d)", " ulit ng ", s)
    s = re.sub(r"(?<=\d)\s*[/÷]\s*(?=\d)", " hatiin sa ", s)
    s = re.sub(r"(?<=\d)\s*=\s*(?=\d)", " ay ", s)
    s = filipino_numbers_to_words(s)
    return re.sub(r"[ \t]+", " ", s).strip()


# ---------------------------------------------------------------------------
# Offline sentence bank: whole Filipino sentences pre-rendered on the PC with the
# Blessica voice (tools/prerender_filipino_bank.py), stored as the voice's own MP3
# in audio/filipino/sentences/<key>.mp3 (about 8x smaller than WAV). Played offline:
# decoded once to a WAV in the temp folder.
# ---------------------------------------------------------------------------
SENTENCE_BANK_SUBDIR = "sentences"
_RUNTIME_SENTENCE_DIR = os.path.join(tempfile.gettempdir(), "brailce_sentences")
_RUNTIME_SENTENCE_MAX_FILES = 400


def split_filipino_sentences(text: str) -> List[str]:
    """Split text at sentence ends (. ! ? or a new line), keeping the punctuation.
    The render tool and the device use this same split, so keys match."""
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p and p.strip()]


def sentence_bank_key(text: str) -> str:
    """Bank file name for a sentence: sha1 of its normalized words, so spacing,
    capitals and punctuation differences between call sites don't matter."""
    norm = normalize_for_sherpa_filipino(text) or (text or "").strip().lower()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def get_sentence_bank_mp3(text: str) -> Optional[str]:
    """Path of the pre-rendered MP3 for this exact sentence, or None."""
    if not text or not text.strip():
        return None
    path = os.path.join(_find_filipino_audio_dir(), SENTENCE_BANK_SUBDIR, sentence_bank_key(text) + ".mp3")
    return path if os.path.isfile(path) else None


def edge_blessica_mp3(text: str, timeout: float = 12.0) -> Optional[bytes]:
    """Whole-sentence MP3 from fil-PH-BlessicaNeural (needs internet). Digits become
    Tagalog number words with linkers first ("tatlong pangkat")."""
    clean = filipino_speech_text((text or "").strip())
    if not clean:
        return None
    import asyncio
    import edge_tts

    async def _run():
        comm = edge_tts.Communicate(
            clean,
            "fil-PH-BlessicaNeural",
            rate="-5%",
            connect_timeout=6,
            receive_timeout=10,
        )
        data = bytearray()

        async def _stream():
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    data.extend(chunk["data"])
            return bytes(data)

        return await asyncio.wait_for(_stream(), timeout=timeout)

    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(_run()) or None
    finally:
        loop.close()


def decode_blessica_mp3(audio_bytes: bytes, out_wav_path: str) -> bool:
    """Blessica MP3 -> 22050 Hz mono 16-bit WAV, trimmed and loudness-standardized
    like every other bank sound."""
    if not audio_bytes:
        return False
    import miniaudio

    # Ask for mono at the bank rate. miniaudio.decode() defaults to 2 channels at
    # 44100 Hz; reading that interleaved stereo as mono doubled the length, so
    # Filipino sentences played at half speed, an octave too low.
    dec = miniaudio.decode(audio_bytes, nchannels=1, sample_rate=TARGET_SAMPLE_RATE)
    samples = np.array(dec.samples, dtype=np.float64)
    if dec.sample_rate != TARGET_SAMPLE_RATE:
        samples = _fft_resample(samples, int(round(len(samples) * TARGET_SAMPLE_RATE / dec.sample_rate)))
    pcm_int16 = np.clip(np.round(samples), -32767, 32767).astype(np.int16)
    os.makedirs(os.path.dirname(os.path.abspath(out_wav_path)), exist_ok=True)
    with wave.open(out_wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SAMPLE_RATE)
        wf.writeframes(pcm_int16.tobytes())
    if os.path.isfile(out_wav_path) and os.path.getsize(out_wav_path) > 1000:
        return standardize_wav_file(
            out_wav_path,
            target_sr=TARGET_SAMPLE_RATE,
            pre_ms=DEFAULT_PRE_SILENCE_MS,
            post_ms=DEFAULT_POST_SILENCE_MS,
        )
    return False


def _runtime_sentence_path(name: str) -> str:
    os.makedirs(_RUNTIME_SENTENCE_DIR, exist_ok=True)
    return os.path.join(_RUNTIME_SENTENCE_DIR, name)


def _prune_runtime_sentences() -> None:
    """Keep the temp folder of decoded/joined sentences small."""
    try:
        files = [os.path.join(_RUNTIME_SENTENCE_DIR, f) for f in os.listdir(_RUNTIME_SENTENCE_DIR)]
        if len(files) <= _RUNTIME_SENTENCE_MAX_FILES:
            return
        files.sort(key=lambda p: os.path.getmtime(p))
        for p in files[: len(files) - _RUNTIME_SENTENCE_MAX_FILES]:
            try:
                os.remove(p)
            except OSError:
                pass
    except OSError:
        pass


def normalize_for_sherpa_filipino(text: str) -> str:
    """
    Normalize text for sherpa-onnx Filipino VITS TTS:
    - Applies Filipino pronunciation lexicon (loanwords, mode names, symbols).
    - Converts math operators: '+' -> 'dagdag', '=' -> 'ay', '-' -> 'bawas', etc.
    - Converts digits (0-999,999) into Tagalog number words (e.g. 7 -> pito, 14 -> labing-apat, 1000 -> isang libo).
    - Expands 'mga' -> 'manga' for natural phonetic realization.
    - Lowercases string (.lower()) so all characters match tokens.txt.
    - Strips unsupported characters not in tokens.txt.
    """
    if not text:
        return ""

    s = apply_filipino_lexicon(text)

    # 1. Convert math operators / symbols
    s = s.replace("+", " dagdag ")
    s = s.replace("=", " ay ")
    s = s.replace("×", " beses ").replace("*", " beses ")
    s = s.replace("÷", " hatiin sa ").replace("/", " hatiin sa ")
    s = re.sub(r"(?<=\d)\s*-\s*(?=\d)", " bawas ", s)
    s = re.sub(r"\s+-\s+", " bawas ", s)

    # 2. Respell 'mga' -> 'manga'
    s = re.sub(r"\bmga\b", "manga", s, flags=re.IGNORECASE)

    # 3. Convert digits 0-999,999 into Tagalog words (with linker before a counted noun)
    s = filipino_numbers_to_words(s)

    # 4. Lowercase
    s = s.lower()

    # 5. Remove punctuation not present in tokens.txt
    s = re.sub(r"[^\w\s\-\'–]", " ", s)

    # Normalize whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s


class FilipinoEngine:
    """
    Grade 1 Filipino Speech Controller.
    Synthesis hierarchy:
    1. Pre-cached word/character audio bank (brailce/audio/filipino/).
    2. Online Edge-TTS (fil-PH-AngeloNeural, 3.0s timeout).
    3. Offline Sherpa-ONNX (brailce/models/filipino/model.onnx, num_threads=4).
    4. Fallback to concatenative / phonetic Piper synthesis if model.onnx is missing.
    """

    def __init__(
        self,
        fallback_speech: Optional[SpeechEngine] = None,
        max_queue_size: int = 50,
        pitch_semitones: float = 0.0,
        word_gap_ms: int = 10,
        comma_pause_ms: int = 100,
        sentence_pause_ms: int = 160,
        char_gap_ms: int = 250,
    ) -> None:
        self.fallback_speech = fallback_speech
        self.letter_style = "english_names"
        self.pitch_semitones = pitch_semitones
        self.word_gap_ms = int(word_gap_ms)
        self.comma_pause_ms = int(comma_pause_ms)
        self.sentence_pause_ms = int(sentence_pause_ms)
        self.char_gap_ms = int(char_gap_ms)
        self._sherpa_tts = None
        self._sherpa_initialized = False
        self._queue: queue.Queue[Optional[Tuple[str, Any]]] = queue.Queue(maxsize=max_queue_size)
        self._worker: Optional[threading.Thread] = None
        self._running = False
        self._queue_lock = threading.Lock()
        self._prefetch_lock = threading.Lock()
        self._prefetch_inflight: dict = {}

    def _ensure_worker(self) -> None:
        with self._queue_lock:
            if self._worker is None or not self._worker.is_alive():
                self._running = True
                self._worker = threading.Thread(
                    target=self._worker_loop,
                    daemon=True,
                    name="filipino-speech-worker",
                )
                self._worker.start()

    def _worker_loop(self) -> None:
        while self._running:
            try:
                item = self._queue.get(timeout=1.0)
            except queue.Empty:
                continue
            if item is None:
                break
            kind, payload = item
            try:
                if kind == "wav":
                    AudioDeviceCoordinator.play_wav_file(payload, owner="filipino", timeout=30.0)
                elif kind == "char":
                    if len(payload) >= 3:
                        ch, use_fil, style = payload[0], payload[1], payload[2]
                    else:
                        ch, use_fil = payload[0], payload[1]
                        style = None
                    self.speak_character(ch, use_filipino_voice=use_fil, style=style)
                elif kind == "text":
                    if isinstance(payload, tuple) and len(payload) >= 2:
                        self.speak_filipino(payload[0], allow_ai_cache=bool(payload[1]))
                    else:
                        self.speak_filipino(payload, allow_ai_cache=False)
            except Exception as exc:
                logger.debug("Filipino worker error: %s", exc)

    def stop(self) -> None:
        """Clear pending Filipino utterances and interrupt active playback."""
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        AudioDeviceCoordinator.interrupt_active("filipino")

    def _enqueue(self, kind: str, payload: Any, interrupt: bool = False) -> None:
        self._ensure_worker()
        if interrupt:
            self.stop()
        try:
            self._queue.put_nowait((kind, payload))
        except queue.Full:
            logger.warning("Filipino speech queue full — dropping item")

    def enqueue_text(self, text: str, interrupt: bool = False, allow_ai_cache: bool = False) -> None:
        """Non-blocking queued Filipino speech synthesis/playback."""
        if text and text.strip():
            self._enqueue("text", (text, allow_ai_cache), interrupt=interrupt)

    def enqueue_wav(self, wav_path: str, interrupt: bool = False) -> None:
        """Non-blocking queued playback of a pre-rendered WAV on the single Filipino worker."""
        if wav_path and os.path.isfile(wav_path):
            self._enqueue("wav", wav_path, interrupt=interrupt)

    def enqueue_character(self, character: str, use_filipino_voice: bool = True, style: Optional[str] = None) -> None:
        """Non-blocking queued character feedback using the single worker thread."""
        if not character:
            return
        self._enqueue("char", (character, use_filipino_voice, style), interrupt=False)

    def play_announcement(self, lang: str) -> bool:
        """Play 'Wikang Filipino' or 'English language' announcement."""
        ann_path = get_language_announcement_path(lang)
        if ann_path and os.path.isfile(ann_path):
            return AudioDeviceCoordinator.play_wav_file(ann_path, owner="filipino", timeout=5.0)
        return False

    def play_thinking(self) -> bool:
        """Play 'Nag-iisip, mangyaring maghintay' thinking clip in the same Filipino voice."""
        thinking_path = get_thinking_audio_path()
        if thinking_path and os.path.isfile(thinking_path):
            return AudioDeviceCoordinator.play_wav_file(thinking_path, owner="filipino_thinking", timeout=6.0)
        return self.speak_filipino("Nag-iisip, mangyaring maghintay.")

    def _resolve_audio(self, text: str, allow_ai_cache: bool = False, synthesize: bool = True) -> Optional[str]:
        """Find (or synthesize and cache) the WAV for text without playing it. Steps 1-5 of speak_filipino()."""
        if not text:
            return None

        trimmed = text.strip()
        if not trimmed:
            return None

        # 1. Single-word cache lookup (preserves hyphens like 'labing-isa')
        words = trimmed.split()
        if len(words) == 1:
            wav_path = get_filipino_word_path(words[0])
            if wav_path and os.path.isfile(wav_path):
                logger.info("FilipinoEngine: Playing cached word '%s' (%s)", words[0], wav_path)
                return wav_path

        cache_dir = _find_filipino_audio_dir()
        os.makedirs(cache_dir, exist_ok=True)
        norm_key = normalize_for_sherpa_filipino(trimmed) or trimmed.lower()

        # 2. Check pre-rendered named UI files (whole phrases, mode intros, scanner messages)
        named_aliases = {
            "sinusuri ang pahina ng braille": "scanning_fil.wav",
            "walang nakitang braille": "no_braille_fil.wav",
            "walang nakitang braille ayusin ang posisyon ng kamera": "no_braille_fil.wav",
            "nakitang braille pindutin ang enter upang basahin": "braille_detected_fil.wav",
            "nag-iisip, mangyaring maghintay": "thinking_fil.wav",
            "nag-iisip mangyaring maghintay": "thinking_fil.wav",
            "nag iisip mangyaring maghintay": "thinking_fil.wav",
            "wikang filipino": "switched_fil.wav",
            "malayang paglalagay mag-type ng mga titik at salita": "mode_free_input.wav",
            "matematika mag-type ng mga numero at operasyon": "mode_math.wav",
            "ai assistant mode i-type ang iyong tanong pagkatapos ay pindutin ang enter": "mode_ai.wav",
            "ai assistant mode": "mode_ai.wav",
            "katulong na ai i-type ang iyong tanong pagkatapos ay pindutin ang enter": "mode_ai.wav",
            "ai mode i-type ang iyong tanong pagkatapos ay pindutin ang enter": "mode_ai.wav",
            "ey-ay mowd i-type ang iyong tanong pagkatapos ay pindutin ang enter": "mode_ai.wav",
            "ai mode": "mode_ai.wav",
            "ey-ay mowd": "mode_ai.wav",
            "pagbasa ng braille ilagay ang pahina ng braille sa tapat ng kamera pagkatapos ay pindutin ang enter": "mode_scanner.wav",
        }
        clean_key = re.sub(r"[^\w\s]", "", trimmed.lower()).strip()
        matched_named = named_aliases.get(clean_key) or named_aliases.get(norm_key)
        if matched_named:
            named_p = os.path.join(cache_dir, matched_named)
            if os.path.isfile(named_p) and os.path.getsize(named_p) > 1000:
                logger.info("FilipinoEngine: Playing pre-rendered named phrase (%s)", named_p)
                return named_p

        # 3. Check if a pre-cached AI offline answer exists (only if explicitly allowed, e.g. from AI assistant)
        if allow_ai_cache:
            slug_key = re.sub(r"[^a-z0-9]", "_", norm_key).strip("_")
            ai_path = os.path.join(cache_dir, f"ai_{slug_key}.wav")
            if os.path.isfile(ai_path) and os.path.getsize(ai_path) > 1000:
                logger.info("FilipinoEngine: Playing pre-cached AI answer (%s)", ai_path)
                return ai_path

        # 4. Hash cache for full sentences / math explanations / AI replies
        for candidate_key in (norm_key, trimmed.strip().lower(), trimmed):
            h_sha1 = hashlib.sha1(candidate_key.encode("utf-8")).hexdigest()
            h_md5 = hashlib.md5(candidate_key.encode("utf-8")).hexdigest()
            for h in (f"sentence_{h_sha1}.wav", f"sentence_{h_md5}.wav"):
                cached_sentence = os.path.join(cache_dir, h)
                if os.path.isfile(cached_sentence) and os.path.getsize(cached_sentence) > 1000:
                    logger.info("FilipinoEngine: Playing hash-cached sentence (%s)", cached_sentence)
                    return cached_sentence

        # 5. Whole-phrase/sentence synthesis: Edge-TTS fil-PH-BlessicaNeural (rate='-5%') saved to sentence_<sha1>.wav.
        # Online only: an offline (MMS) rendering must not be cached, or it would be
        # replayed forever after the natural voice is reachable again.
        h_main = hashlib.sha1(trimmed.encode("utf-8")).hexdigest()
        target_wav = os.path.join(cache_dir, f"sentence_{h_main}.wav")
        if synthesize and not FilipinoEngine.offline_only and self.synthesize_to_wav(trimmed, target_wav, allow_offline=False):
            if os.path.isfile(target_wav) and os.path.getsize(target_wav) > 1000:
                return target_wav

        # 6. Offline sentence bank: the whole text, or every sentence of it with at
        # least one pre-rendered (natural) sentence; the rest are stitched words.
        return self._bank_sentences_wav(trimmed)

    def _bank_sentence_wav(self, sentence: str) -> Optional[str]:
        """One pre-rendered bank sentence as a playable WAV (decoded once to temp)."""
        mp3 = get_sentence_bank_mp3(sentence)
        if not mp3:
            return None
        out = _runtime_sentence_path(os.path.basename(mp3)[:-4] + ".wav")
        if os.path.isfile(out) and os.path.getsize(out) > 1000:
            return out
        tmp = out + ".part"
        try:
            with open(mp3, "rb") as f:
                data = f.read()
            if decode_blessica_mp3(data, tmp):
                os.replace(tmp, out)
                _prune_runtime_sentences()
                return out
        except Exception as exc:
            logger.warning("FilipinoEngine: cannot decode bank sentence %s: %s", mp3, exc)
        try:
            os.remove(tmp)
        except OSError:
            pass
        return None

    def _bank_sentences_wav(self, text: str) -> Optional[str]:
        """
        Text from the offline sentence bank:
        - the whole text is one bank entry -> that recording;
        - several sentences, at least one in the bank -> bank sentences joined with
          the sentence pause; a sentence not in the bank is stitched from words.
        None when no sentence is in the bank (the caller then stitches everything).
        """
        whole = self._bank_sentence_wav(text)
        if whole:
            logger.info("FilipinoEngine: bank sentence for %r", text)
            return whole
        sentences = split_filipino_sentences(text)
        if len(sentences) < 2:
            return None
        paths = [self._bank_sentence_wav(s) for s in sentences]
        if not any(paths):
            return None

        sr = TARGET_SAMPLE_RATE
        pause = int(sr * max(220, getattr(self, "sentence_pause_ms", 380)) / 1000.0)
        clips: List[np.ndarray] = []
        for sentence, path in zip(sentences, paths):
            clip = None
            if path:
                clip = self._read_clip(path)
            else:
                fd, tmp = tempfile.mkstemp(prefix="brailce_stitch_", suffix=".wav")
                os.close(fd)
                try:
                    if self._play_offline_concatenated_sentence(sentence, tmp):
                        clip = self._read_clip(tmp)
                finally:
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
            if clip is not None and clip.size:
                clips.append(clip)
        if not clips:
            return None

        pieces: List[np.ndarray] = []
        for i, clip in enumerate(clips):
            pieces.append(clip)
            if i < len(clips) - 1:
                gap = pause - self._quiet_edges(clip)[1] - self._quiet_edges(clips[i + 1])[0]
                pieces.append(np.zeros(max(int(sr * 0.05), gap)))
        out = _runtime_sentence_path("join_" + sentence_bank_key(text) + ".wav")
        pcm = np.clip(np.round(np.concatenate(pieces)), -32767, 32767).astype(np.int16)
        try:
            with wave.open(out, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())
        except Exception as exc:
            logger.warning("FilipinoEngine: cannot write joined sentence: %s", exc)
            return None
        _prune_runtime_sentences()
        logger.info("FilipinoEngine: %d/%d bank sentences for %r", sum(1 for p in paths if p), len(paths), text)
        return out


    def prefetch(self, text: str) -> None:
        """Prepare text's audio in the background (cache lookup or synthesis) so a later
        speak_filipino(text) plays at once. Used by Scanner while it spells the letters."""
        key = (text or "").strip()
        if not key:
            return
        with self._prefetch_lock:
            if key in self._prefetch_inflight:
                return
            done = threading.Event()
            self._prefetch_inflight[key] = done

        def _run() -> None:
            try:
                self._resolve_audio(key)
            except Exception as exc:
                logger.debug("Filipino prefetch failed for %r: %s", key, exc)
            finally:
                done.set()
                with self._prefetch_lock:
                    self._prefetch_inflight.pop(key, None)

        threading.Thread(target=_run, name="filipino-prefetch", daemon=True).start()

    def speak_filipino(self, text: str, allow_ai_cache: bool = False, max_wait: float = 20.0) -> bool:
        """
        Speak Filipino text: cached word -> named phrase -> AI cache -> sentence hash
        cache -> synthesis (_resolve_audio), then offline fallbacks. If a prefetch of the
        same text is still running, wait for it instead of synthesizing twice.
        """
        if not text or not text.strip():
            return False
        key = text.strip()
        with self._prefetch_lock:
            pending = self._prefetch_inflight.get(key)
        ready = True
        if pending is not None:
            ready = pending.wait(timeout=max(0.0, float(max_wait)))
        # Still synthesizing after max_wait (slow internet): don't start a second
        # synthesis; use what is cached, else the offline fallbacks below.
        path = self._resolve_audio(text, allow_ai_cache=allow_ai_cache, synthesize=ready)
        if path:
            return AudioDeviceCoordinator.play_wav_file(path, owner="filipino", timeout=45.0)
        trimmed = key

        # 6. Offline: the sentence stitched from the Blessica word bank (mid-sentence word
        # forms + final-tone last word; words missing from the bank come from the offline
        # MMS voice). Clearer than MMS for whole sentences, same voice as single words.
        # Then the offline MMS voice for the whole sentence. Both are written to a temp
        # file, NOT to the sentence cache (see step 5).
        fd, concat_wav = tempfile.mkstemp(prefix="brailce_concat_", suffix=".wav")
        os.close(fd)
        try:
            if self._play_offline_concatenated_sentence(trimmed, concat_wav):
                if os.path.isfile(concat_wav) and os.path.getsize(concat_wav) > 1000:
                    logger.info("FilipinoEngine: offline stitched sentence for %r", trimmed)
                    return AudioDeviceCoordinator.play_wav_file(concat_wav, owner="filipino", timeout=45.0)
            if self._synthesize_sherpa_filipino(trimmed, concat_wav):
                if os.path.isfile(concat_wav) and os.path.getsize(concat_wav) > 1000:
                    logger.info("FilipinoEngine: offline MMS voice for %r", trimmed)
                    return AudioDeviceCoordinator.play_wav_file(concat_wav, owner="filipino", timeout=45.0)
        finally:
            try:
                os.remove(concat_wav)
            except OSError:
                pass

        # 7. Fallback to English/Piper engine if offline Filipino synthesis cannot produce audio (loanwords/English flashcards)
        if self.fallback_speech is not None:
            engine = getattr(self.fallback_speech, "_text_engine", None) or getattr(self.fallback_speech, "_engine", None) or self.fallback_speech
            if hasattr(engine, "speak"):
                from brailce.speech.piper_engine import normalize_for_piper
                norm = normalize_for_piper(trimmed)
                logger.info("FilipinoEngine: Falling back to English/Piper speech for %r (normalized: %r)", trimmed, norm)
                engine.speak(norm)
                return True
            elif hasattr(engine, "speak_text"):
                logger.info("FilipinoEngine: Falling back to speech.speak_text for %r", trimmed)
                engine.speak_text(trimmed, interrupt=False)
                return True

        logger.warning("FilipinoEngine: Unable to synthesize offline Filipino speech for %r", trimmed)
        return False

    # Set from config speech.filipino_offline_only (True on the device): no online
    # synthesis; sentences come from the pre-rendered cache or the offline word bank.
    offline_only = False

    # One MMS model (~114 MB) shared by every FilipinoEngine (Math, Free Input and the
    # speech service each make their own engine).
    _shared_sherpa_tts = None
    _shared_sherpa_loaded = False
    _shared_sherpa_lock = threading.Lock()

    def _get_sherpa_tts(self):
        """Lazy, shared loader for the offline Filipino MMS-TTS tgl VITS model."""
        if self._sherpa_initialized:          # set directly by tests/tools
            return self._sherpa_tts
        cls = FilipinoEngine
        with cls._shared_sherpa_lock:
            if not cls._shared_sherpa_loaded:
                cls._shared_sherpa_tts = _load_sherpa_tts()
                cls._shared_sherpa_loaded = True
        return cls._shared_sherpa_tts

    def preload_offline_voice(self) -> None:
        """Load the offline model in the background so the first offline sentence
        with an unknown word does not wait several seconds for it."""
        if FilipinoEngine._shared_sherpa_loaded or not _find_filipino_sherpa_model_dir():
            return
        threading.Thread(target=self._get_sherpa_tts, name="filipino-mms-preload", daemon=True).start()

    def _synthesize_edge_blessica(self, text: str, out_wav_path: str) -> bool:
        """
        Synthesize full Filipino sentence with fil-PH-BlessicaNeural via Edge-TTS,
        resample to 22050 Hz mono s16, RMS-normalized, with standard pre/post silence.
        """
        if not text:
            return False
        try:
            return decode_blessica_mp3(edge_blessica_mp3(text) or b"", out_wav_path)
        except Exception as exc:
            logger.debug("Edge-TTS fil-PH-BlessicaNeural synthesis failed for %r: %s", text, exc)
            return False

    def synthesize_to_wav(self, text: str, out_wav_path: str, allow_offline: bool = True) -> bool:
        """
        Synthesize full Filipino sentence with natural prosody.
        1. Primary: Edge-TTS fil-PH-BlessicaNeural if internet is reachable.
        2. Secondary offline fallback (allow_offline): sherpa-onnx MMS-TTS tgl VITS if installed.
        """
        if is_internet_available():
            if self._synthesize_edge_blessica(text, out_wav_path):
                return True
        if allow_offline and self._synthesize_sherpa_filipino(text, out_wav_path):
            return True
        return False

    def _synthesize_sherpa_filipino(self, text: str, out_wav_path: str) -> bool:
        """
        Synthesize Filipino text using sherpa-onnx OfflineTts (MMS-TTS tgl VITS),
        split gently on sentence boundaries for natural pacing, apply optional pitch shift,
        then convert to 22050 Hz mono s16, RMS-normalized, with standard pre/post silence padding.
        """
        tts = self._get_sherpa_tts()
        if not tts:
            return False

        # Split on sentence ends only. Splitting on every comma made the model add a
        # vowel to short clause-final words ("apat," -> "apata"), heard by ASR checks.
        tokens = re.split(r"([.!?\n]+)", text)
        clauses_with_delims: List[Tuple[str, str]] = []
        i = 0
        while i < len(tokens):
            clause = tokens[i].strip()
            delim = tokens[i + 1] if i + 1 < len(tokens) else ""
            if clause:
                clauses_with_delims.append((clause, delim))
            i += 2

        if not clauses_with_delims:
            return False

        try:
            import numpy as np

            all_chunks: List[np.ndarray] = []
            src_sr = 16000
            for idx, (clause, delim) in enumerate(clauses_with_delims):
                norm_clause = normalize_for_sherpa_filipino(clause)
                if not norm_clause:
                    continue
                # Fixed constant speed regardless of sentence length
                speed_val = 1.00
                audio = tts.generate(norm_clause, sid=0, speed=speed_val)
                if audio is None or len(audio.samples) == 0:
                    continue
                src_sr = audio.sample_rate
                chunk = np.asarray(audio.samples, dtype=np.float64) * 32767.0
                all_chunks.append(chunk)

                if idx < len(clauses_with_delims) - 1:
                    # Natural juncture pauses: 100-250ms (150ms) for commas/clauses, longer (300ms) at sentence ends
                    if any(c in delim for c in ".?!\n"):
                        pause_sec = getattr(self, "sentence_pause_ms", 300) / 1000.0
                    else:
                        pause_sec = getattr(self, "comma_pause_ms", 150) / 1000.0
                    all_chunks.append(np.zeros(int(src_sr * pause_sec), dtype=np.float64))

            if not all_chunks:
                return False

            combined = np.concatenate(all_chunks)

            # Apply pitch shift only when a non-zero shift is configured
            if getattr(self, "pitch_semitones", 0.0) != 0.0:
                combined = pitch_shift_pcm(combined, self.pitch_semitones, src_sr)

            pcm_int16 = np.clip(np.round(combined), -32767, 32767).astype(np.int16)

            os.makedirs(os.path.dirname(os.path.abspath(out_wav_path)), exist_ok=True)
            with wave.open(out_wav_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(src_sr)
                wf.writeframes(pcm_int16.tobytes())

            if os.path.isfile(out_wav_path) and os.path.getsize(out_wav_path) > 44:
                return standardize_wav_file(
                    out_wav_path,
                    target_sr=TARGET_SAMPLE_RATE,
                    pre_ms=DEFAULT_PRE_SILENCE_MS,
                    post_ms=DEFAULT_POST_SILENCE_MS,
                )
            return False
        except Exception as exc:
            logger.warning("sherpa_onnx generation error for text %r: %s", text, exc)
            return False

    # Silence between the voiced parts of two stitched words. Each recording has its own
    # lead/tail silence (2-25 ms), so a fixed inserted gap made the pauses uneven; the
    # inserted gap is now reduced by the silence already at the clip edges, so every
    # word-to-word pause is the same. Comma and sentence pauses are measured the same way.
    STITCH_WORD_GAP_MS = 50
    STITCH_MIN_GAP_MS = 8
    STITCH_TARGET_RMS = 4200.0

    @staticmethod
    def _read_clip(path: str) -> Optional[np.ndarray]:
        """Load a mono 16-bit WAV as float64 at TARGET_SAMPLE_RATE."""
        try:
            with wave.open(path, "rb") as wf:
                sr = wf.getframerate()
                channels = wf.getnchannels()
                x = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float64)
            if channels == 2:
                x = x.reshape(-1, 2).mean(axis=1)
        except Exception:
            return None
        if x.size and sr != TARGET_SAMPLE_RATE:
            x = _fft_resample(x, int(round(len(x) * TARGET_SAMPLE_RATE / sr)))
        return x if x.size else None

    @staticmethod
    def _trim_clip(x: np.ndarray) -> np.ndarray:
        """Drop the lead/tail silence of a word-bank clip (keeps 5/10 ms margins)."""
        peak = float(np.max(np.abs(x))) if x.size else 0.0
        nz = np.where(np.abs(x) > max(180.0, peak * 0.035))[0]
        if nz.size == 0:
            return x
        sr = TARGET_SAMPLE_RATE
        return x[max(0, nz[0] - int(sr * 0.005)): min(len(x), nz[-1] + 1 + int(sr * 0.010))].copy()

    def _level_clip(self, x: np.ndarray) -> np.ndarray:
        """Same loudness for every stitched word, with 4 ms edge fades (no clicks)."""
        x = np.array(x, dtype=np.float64)
        active = np.abs(x) > 200
        cur = float(np.sqrt(np.mean(x[active] ** 2))) if np.any(active) else 0.0
        if cur > 10.0:
            gain = self.STITCH_TARGET_RMS / cur
            peak = float(np.max(np.abs(x)))
            if peak * gain > 28000:
                gain = 28000 / peak
            x = x * gain
        f = min(int(TARGET_SAMPLE_RATE * 0.004), len(x) // 4)
        if f > 1:
            x[:f] *= 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, f)))
            x[-f:] *= 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, f)))
        return x

    @staticmethod
    def _quiet_edges(x: np.ndarray) -> Tuple[int, int]:
        """Samples of near-silence at the start and end of a clip (5 ms envelope, 6 % of peak)."""
        if x.size == 0:
            return 0, 0
        k = max(1, int(TARGET_SAMPLE_RATE * 0.005))
        env = np.convolve(np.abs(x), np.ones(k) / k, mode="same")
        nz = np.where(env > float(env.max()) * 0.06)[0]
        if nz.size == 0:
            return 0, 0
        return int(nz[0]), int(len(x) - 1 - nz[-1])

    def _sherpa_word_clip(self, word: str) -> Optional[np.ndarray]:
        """A word missing from the bank, spoken by the offline MMS voice (no pitch shift)."""
        tts = self._get_sherpa_tts()
        if not tts:
            return None
        try:
            audio = tts.generate(word, sid=0, speed=1.0)
            if audio is None or len(audio.samples) == 0:
                return None
            x = np.asarray(audio.samples, dtype=np.float64) * 32767.0
            if audio.sample_rate != TARGET_SAMPLE_RATE:
                x = _fft_resample(x, int(round(len(x) * TARGET_SAMPLE_RATE / audio.sample_rate)))
            return self._trim_clip(x)
        except Exception as exc:
            logger.debug("sherpa word synthesis failed for %r: %s", word, exc)
            return None

    def _word_clip(self, word: str, sentence_final: bool) -> Optional[np.ndarray]:
        """
        Audio for one word inside an offline sentence:
        - not the last word: the mid-sentence recording (audio/filipino/mid/), which has a
          continuing tone, so consecutive words flow like one sentence;
        - the last word: the sentence-final recording (audio/filipino/end/), same voice
          register falling naturally (the isolated word recording is ~6 semitones higher);
        - no in-sentence form: the normal word recording;
        - not in the bank at all: the offline MMS voice, so no word is silently dropped.
        """
        form_path = get_filipino_end_word_path(word) if sentence_final else get_filipino_mid_word_path(word)
        if form_path:
            clip = self._read_clip(form_path)
            if clip is not None:
                return self._level_clip(clip)
        bank = get_filipino_word_path(word)
        if not bank and len(word) == 1:
            bank = get_filipino_character_path(word)
        if bank and os.path.isfile(bank):
            clip = self._read_clip(bank)
            if clip is not None:
                return self._level_clip(self._trim_clip(clip))
        clip = self._sherpa_word_clip(word)
        if clip is not None:
            logger.info("FilipinoEngine: '%s' not in word bank, used offline voice", word)
            return self._level_clip(clip)
        logger.warning("FilipinoEngine: no offline audio for word '%s'", word)
        return None

    def bank_covers(self, text: str) -> bool:
        """True when every word of text has a word-bank recording (stitching sounds right)."""
        words = normalize_for_sherpa_filipino(text).split()
        return bool(words) and all(
            get_filipino_word_path(w) or (len(w) == 1 and get_filipino_character_path(w))
            for w in words
        )

    def _play_offline_concatenated_sentence(self, text: str, out_wav_path: str) -> bool:
        """
        Build an offline Filipino sentence from the Blessica word bank, written to
        out_wav_path (the caller plays it):
        - mid-sentence word forms, the sentence-final form for the last word;
        - the SAME silence between the voiced parts of every two words (STITCH_WORD_GAP_MS),
          one comma pause at , ; :  and one sentence pause at . ! ? or newline.
        """
        if not text or not text.strip():
            return False
        sr = TARGET_SAMPLE_RATE
        word_ms = float(self.STITCH_WORD_GAP_MS)
        comma_ms = float(max(120, getattr(self, "comma_pause_ms", 140)))
        period_ms = float(max(220, getattr(self, "sentence_pause_ms", 260)))

        # (clip, pause wanted after it in ms, measured voiced-to-voiced)
        items: List[Tuple[np.ndarray, float]] = []
        sentences = [x for x in re.split(r"[.!?\n]+", text) if x.strip()]
        for sentence in sentences:
            clauses = [c for c in re.split(r"[,;:]+", sentence) if c.strip()]
            for ci, clause in enumerate(clauses):
                words = normalize_for_sherpa_filipino(clause).split()
                for wi, w in enumerate(words):
                    final = ci == len(clauses) - 1 and wi == len(words) - 1
                    clip = self._word_clip(w, sentence_final=final)
                    if clip is None or clip.size == 0:
                        continue
                    items.append((clip, word_ms))
                if items:
                    items[-1] = (items[-1][0], period_ms if ci == len(clauses) - 1 else comma_ms)

        if not items:
            return False
        pieces: List[np.ndarray] = []
        min_gap = int(sr * self.STITCH_MIN_GAP_MS / 1000.0)
        for i, (clip, pause_ms) in enumerate(items):
            pieces.append(clip)
            if i == len(items) - 1:
                break
            tail = self._quiet_edges(clip)[1]
            lead = self._quiet_edges(items[i + 1][0])[0]
            pieces.append(np.zeros(max(min_gap, int(sr * pause_ms / 1000.0) - tail - lead)))
        if not any(p.size and np.any(p) for p in pieces):
            return False
        pcm = np.clip(np.round(np.concatenate(pieces)), -32767, 32767).astype(np.int16)
        try:
            with wave.open(out_wav_path, "wb") as wf_out:
                wf_out.setnchannels(1)
                wf_out.setsampwidth(2)
                wf_out.setframerate(sr)
                wf_out.writeframes(pcm.tobytes())
            return standardize_wav_file(
                out_wav_path,
                target_sr=sr,
                pre_ms=DEFAULT_PRE_SILENCE_MS,
                post_ms=DEFAULT_POST_SILENCE_MS,
            )
        except Exception as exc:
            logger.warning("Error writing concatenated sentence WAV: %s", exc)
            return False

    def _play_offline_concatenated(self, words: List[str]) -> bool:
        """
        Concatenate cached Filipino word WAVs with exact 10ms inter-word gap
        and dynamic silence trimming.
        """
        tmp_fd, tmp_path = tempfile.mkstemp(prefix="brailce_fil_concat_", suffix=".wav")
        os.close(tmp_fd)

        try:
            framerate = TARGET_SAMPLE_RATE
            gap_samples = int(framerate * 0.010)  # Exactly 10ms
            gap_pcm = b"\x00\x00" * gap_samples
            combined_pcm = bytearray()

            for i, raw_word in enumerate(words):
                cached_wav = get_filipino_word_path(raw_word)
                pcm_data = None
                if cached_wav and os.path.isfile(cached_wav):
                    try:
                        with wave.open(cached_wav, "rb") as wf:
                            raw_frames = wf.readframes(wf.getnframes())
                        import numpy as np
                        arr = np.frombuffer(raw_frames, dtype=np.int16).copy()
                        nz = np.where(np.abs(arr) > 120)[0]
                        if nz.size > 0:
                            trimmed = arr[nz[0] : nz[-1] + 1].copy().astype(np.float64)

                            # Normalize RMS loudness
                            active_mask = np.abs(trimmed) > 200
                            cur_rms = np.sqrt(np.mean(trimmed[active_mask] ** 2)) if np.any(active_mask) else 0.0
                            if cur_rms > 10.0:
                                target_rms = 4200.0
                                gain = target_rms / cur_rms
                                peak_pre = np.max(np.abs(trimmed))
                                if peak_pre * gain > 28000:
                                    gain = 28000 / peak_pre
                                trimmed *= gain

                            mf_len = min(int(framerate * 0.004), len(trimmed) // 4)
                            if mf_len > 1:
                                mf_in = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, mf_len)))
                                mf_out = 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, mf_len)))
                                trimmed[:mf_len] *= mf_in
                                trimmed[-mf_len:] *= mf_out
                            pcm_data = np.clip(np.round(trimmed), -32767, 32767).astype(np.int16).tobytes()
                        else:
                            pcm_data = raw_frames
                    except Exception:
                        pcm_data = None

                if pcm_data:
                    combined_pcm.extend(pcm_data)
                    if i < len(words) - 1:
                        combined_pcm.extend(gap_pcm)

            if not combined_pcm:
                return False

            with wave.open(tmp_path, "wb") as wf_out:
                wf_out.setnchannels(1)
                wf_out.setsampwidth(2)
                wf_out.setframerate(framerate)
                wf_out.writeframes(combined_pcm)

            standardize_wav_file(tmp_path, pre_ms=DEFAULT_PRE_SILENCE_MS, post_ms=DEFAULT_POST_SILENCE_MS)
            return AudioDeviceCoordinator.play_wav_file(tmp_path, owner="filipino", timeout=25.0)
        except Exception as exc:
            logger.warning("Error in offline Filipino concatenation: %s", exc)
            return False
        finally:
            if os.path.isfile(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

    def speak_character(self, character: str, use_filipino_voice: bool = True, style: Optional[str] = None) -> bool:
        """
        Play character pronunciation in Filipino mode using the same speech call that words use.

        Single letters A-Z ALWAYS resolve strictly to brailce/audio/filipino/char_{ch.upper()}.wav
        (case-safe for Raspberry Pi Linux).
        Never falls back to English voice, Piper, MMS-TTS, sherpa-onnx, or espeak.
        """
        if not character:
            return False

        clean = character.strip()
        if use_filipino_voice:
            # Single letters A-Z: strictly resolve to char_{ch.upper()}.wav
            if len(clean) == 1 and clean.isalpha():
                char_wav = get_filipino_character_path(clean.upper())
                if char_wav and os.path.isfile(char_wav):
                    logger.info("FilipinoEngine.speak_character: playing char WAV '%s'", char_wav)
                    return AudioDeviceCoordinator.play_wav_file(char_wav, owner="filipino", timeout=5.0)
                # Never fall back to English/male TTS or sherpa for single letters
                return False

            # Digits, operators, punctuation
            char_wav = get_filipino_character_path(clean)
            if char_wav and os.path.isfile(char_wav):
                return AudioDeviceCoordinator.play_wav_file(char_wav, owner="filipino", timeout=5.0)

            from brailce.i18n.fil_keys import get_filipino_keystroke_name
            ch_name = get_filipino_keystroke_name(character, style=style or self.letter_style)
            if ch_name:
                return self.speak_word(ch_name)
            return False

        # Non-letter / English characters
        if self.fallback_speech and hasattr(self.fallback_speech, "_character_engine"):
            char_eng = self.fallback_speech._character_engine
            if hasattr(char_eng, "play_cached_character") and char_eng.play_cached_character(character):
                return True
        return False

    def speak_word(self, word: str) -> bool:
        """Play single Filipino word (delegates to speak_filipino)."""
        return self.speak_filipino(word)

    def speak_sentence(self, sentence: str) -> bool:
        """Speak a multi-word Filipino sentence (delegates to speak_filipino)."""
        return self.speak_filipino(sentence)


# Backward-compatibility alias
FilipinoSpeechEngine = FilipinoEngine
