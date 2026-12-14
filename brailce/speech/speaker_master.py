"""
Speaker loudness mastering (louder, still clean)
================================================
The MAX98357A / hifiberry-dac route has no hardware or ALSA volume control, so
loudness is decided by the WAV level alone. Raising plain gain would clip. This
module makes speech louder without clipping:

  1. High-pass filter (2nd-order Butterworth, default 180 Hz). Small speakers
     cannot reproduce deep bass; it only makes the cone over-travel and rattle,
     and it eats headroom. Speech intelligibility lives above 300 Hz.
  2. Gain of ``boost_db``.
  3. Look-ahead peak limiter with a smooth release, so peaks never pass
     ``ceiling``: no hard clipping, no "basag" from the DAC. The limiter may
     squeeze at most MAX_REDUCTION_DB; sharper-peaked sounds get less boost.

With ``boost_db <= 0`` the audio is returned untouched (exactly the old sound).

Playback policy is unchanged: AudioDeviceCoordinator writes the mastered result
to a cache file and passes that file whole to ``aplay -q`` (no stdin piping,
no resampling). Original bank WAVs are never modified.

numpy only (scipy is not installed on the Pi).
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import sys
import tempfile
import wave
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_CEILING = 28000.0      # int16 peak ceiling after limiting (full scale = 32767)
DEFAULT_HPF_HZ = 180.0
LOOKAHEAD_MS = 5.0
RELEASE_MS = 80.0
# Most the limiter may squeeze any sound. Heavy, fast limiting is what made
# sharp-peaked letters (o, s, f, x, m, 1) sound raspy at +12 dB; a sound whose
# peaks would need more than this gets a smaller boost instead.
MAX_REDUCTION_DB = 8.0


def _highpass(x: np.ndarray, sr: int, fc: float) -> np.ndarray:
    """2nd-order Butterworth high-pass (RBJ biquad), direct form I."""
    if fc <= 0 or fc >= sr / 2:
        return x
    w0 = 2.0 * math.pi * fc / sr
    q = 1.0 / math.sqrt(2.0)
    alpha = math.sin(w0) / (2.0 * q)
    cosw = math.cos(w0)
    b0 = (1 + cosw) / 2
    b1 = -(1 + cosw)
    b2 = (1 + cosw) / 2
    a0 = 1 + alpha
    a1 = -2 * cosw
    a2 = 1 - alpha
    b0, b1, b2, a1, a2 = b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0

    # Feed-forward part vectorised, recursive part in a tight loop.
    xp = np.concatenate(([0.0, 0.0], x))
    ff = b0 * xp[2:] + b1 * xp[1:-1] + b2 * xp[:-2]
    y = np.empty_like(ff)
    y1 = y2 = 0.0
    for i in range(ff.size):
        v = ff[i] - a1 * y1 - a2 * y2
        y[i] = v
        y2, y1 = y1, v
    return y


PHASE_ROTATION_HZ = (100.0, 200.0, 400.0, 800.0)


def _phase_rotate(x: np.ndarray, sr: int) -> np.ndarray:
    """Chain of 1st-order all-pass filters. Same frequency content (sounds the same),
    but the voice's lop-sided glottal peaks get flatter: ~1.5-2.5 dB less crest on
    sharp letters, so they need less limiting for the same loudness."""
    y = x
    for fc in PHASE_ROTATION_HZ:
        t = math.tan(math.pi * fc / sr)
        a = (t - 1.0) / (t + 1.0)
        out = np.empty_like(y)
        x1 = y1 = 0.0
        for i in range(y.size):
            v = a * y[i] + x1 - a * y1
            out[i] = v
            x1 = y[i]
            y1 = v
        y = out
    return y


def _limiter_gain(x: np.ndarray, sr: int, ceiling: float,
                  lookahead_ms: float = None, release_ms: float = None) -> np.ndarray:
    """Gain curve (<= 1) that keeps |x * gain| <= ceiling with smooth attack/release."""
    lookahead_ms = LOOKAHEAD_MS if lookahead_ms is None else lookahead_ms
    release_ms = RELEASE_MS if release_ms is None else release_ms
    need = np.minimum(1.0, ceiling / (np.abs(x) + 1e-9))
    if float(need.min()) >= 1.0:
        return np.ones_like(x)
    look = max(1, int(sr * lookahead_ms / 1000.0))
    # Look-ahead minimum over [n, n + look]
    gmin = need.copy()
    for k in range(1, look + 1):
        np.minimum(gmin[:-k], need[k:], out=gmin[:-k])
    # Smooth attack: average over [n - look, n] (never above the requirement at the peak)
    csum = np.cumsum(np.concatenate(([0.0], gmin)))
    idx = np.arange(gmin.size)
    lo = np.maximum(0, idx - look)
    gavg = (csum[idx + 1] - csum[lo]) / (idx + 1 - lo)
    gavg = np.minimum(gavg, gmin)
    # Release back towards 1 (one-pole), never above the attack curve
    rc = math.exp(-1.0 / (sr * release_ms / 1000.0))
    g = np.empty_like(gavg)
    prev = 1.0
    for i in range(gavg.size):
        rel = prev + (1.0 - prev) * (1.0 - rc)
        v = gavg[i] if gavg[i] < rel else rel
        g[i] = v
        prev = v
    return g


def master_samples(samples: np.ndarray, sr: int, boost_db: float,
                   ceiling: float = DEFAULT_CEILING, hpf_hz: float = DEFAULT_HPF_HZ,
                   phase_rotation: bool = True, max_reduction_db: float = None,
                   lookahead_ms: float = None, release_ms: float = None,
                   volume_db: float = 0.0) -> np.ndarray:
    """Return int16 samples made louder by boost_db without exceeding ceiling.
    volume_db is the user's volume setting on top (Fn + "+" / "-"): above 0 it adds
    gain and lets the limiter squeeze that much more; below 0 it turns the result down.
    The keyword options exist for A/B listening tests; defaults are the tuned values."""
    s = np.asarray(samples)
    if s.size == 0:
        return s.astype(np.int16, copy=False)
    if volume_db > 0:
        boost_db = max(0.0, boost_db) + volume_db
        # the top levels may also use the last ~1 dB of headroom below full scale
        ceiling = min(31500.0, ceiling * 10.0 ** (min(volume_db, 9.0) / 9.0 / 20.0))
    if boost_db <= 0:
        out = s.astype(np.float64)
    else:
        out = _boost(s, sr, boost_db, ceiling, hpf_hz, phase_rotation,
                     (MAX_REDUCTION_DB if max_reduction_db is None else max_reduction_db) + max(0.0, volume_db),
                     lookahead_ms, release_ms)
    if volume_db < 0:
        out = out * 10.0 ** (volume_db / 20.0)
    return np.clip(np.round(out), -32767, 32767).astype(np.int16)


def _boost(s, sr, boost_db, ceiling, hpf_hz, phase_rotation, cap, lookahead_ms, release_ms) -> np.ndarray:
    x = s.astype(np.float64)
    x = _highpass(x, sr, hpf_hz)
    if phase_rotation:
        x = _phase_rotate(x, sr)
    peak = float(np.abs(x).max())
    if peak > 1.0 and cap is not None and cap >= 0:
        allowed = 20.0 * math.log10(ceiling / peak) + cap
        boost_db = min(boost_db, max(0.0, allowed))
    x *= 10.0 ** (boost_db / 20.0)
    x *= _limiter_gain(x, sr, ceiling, lookahead_ms, release_ms)
    return np.clip(x, -ceiling, ceiling)


def read_wav(path: str) -> Tuple[np.ndarray, int, int]:
    with wave.open(path, "rb") as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError("only 16-bit PCM supported")
    data = np.frombuffer(raw, dtype="<i2")
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1).astype(np.int16)
        ch = 1
    return data, sr, ch


def write_wav(path: str, samples: np.ndarray, sr: int) -> None:
    tmp = path + ".part"
    with wave.open(tmp, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.asarray(samples, dtype="<i2").tobytes())
    os.replace(tmp, path)


def master_file(src: str, dst: str, boost_db: float,
                ceiling: float = DEFAULT_CEILING, hpf_hz: float = DEFAULT_HPF_HZ,
                volume_db: float = 0.0) -> None:
    data, sr, _ = read_wav(src)
    write_wav(dst, master_samples(data, sr, boost_db, ceiling, hpf_hz, volume_db=volume_db), sr)


# User volume (Fn + "+" / "-"), 10..100 in steps of 10. DEFAULT_LEVEL is the sound the
# device always had; every step is VOLUME_STEP_DB louder or softer. Never fully silent:
# a blind user must still hear the device to turn it back up.
DEFAULT_LEVEL = 70
MIN_LEVEL = 10
VOLUME_STEP_DB = 3.0


def level_to_db(level: int) -> float:
    level = max(MIN_LEVEL, min(100, int(level)))
    return (level - DEFAULT_LEVEL) / 10.0 * VOLUME_STEP_DB


def _default_cache_dir() -> str:
    """Where mastered copies are kept. In the home folder, so they survive a restart
    of the device (/tmp is emptied at every start, and is memory on newer systems)."""
    home = os.path.expanduser("~")
    if sys.platform != "win32" and os.path.isdir(home) and os.access(home, os.W_OK):
        return os.path.join(home, ".cache", "brailce_loud")
    return os.path.join(tempfile.gettempdir(), "brailce_loud")


class SpeakerMaster:
    """Process-wide loudness setting + on-disk cache of mastered WAVs."""

    boost_db: float = 0.0
    ceiling: float = DEFAULT_CEILING
    hpf_hz: float = DEFAULT_HPF_HZ
    cache_dir: Optional[str] = None
    volume_db: float = 0.0

    @classmethod
    def set_level(cls, level: int) -> None:
        """Set the user volume level (10..100). Mastered copies of other levels are removed."""
        new = level_to_db(level)
        if new == cls.volume_db:
            return
        cls.volume_db = new
        base = cls.cache_dir or _default_cache_dir()

        def _prune() -> None:
            import glob
            import shutil
            keep = cls._dir_for(cls.volume_db, base)
            for d in glob.glob(base + "_vol*"):
                if os.path.abspath(d) != os.path.abspath(keep):
                    shutil.rmtree(d, ignore_errors=True)
        try:
            import threading
            threading.Thread(target=_prune, name="volume-cache-prune", daemon=True).start()
        except Exception:
            pass

    @staticmethod
    def _dir_for(volume_db: float, base: str) -> str:
        return base if volume_db == 0 else f"{base}_vol{volume_db:+.0f}"

    @classmethod
    def configure(cls, boost_db: float = 0.0, ceiling: float = DEFAULT_CEILING,
                  hpf_hz: float = DEFAULT_HPF_HZ, cache_dir: Optional[str] = None) -> None:
        env = os.environ.get("BRAILCE_LOUDNESS_BOOST_DB")
        if env not in (None, ""):
            try:
                boost_db = float(env)
            except ValueError:
                pass
        cls.boost_db = max(0.0, min(15.0, float(boost_db)))
        cls.ceiling = max(8000.0, min(32000.0, float(ceiling)))
        cls.hpf_hz = max(0.0, float(hpf_hz))
        cls.cache_dir = cache_dir or _default_cache_dir()
        if cls.boost_db > 0:
            logger.info("Speaker loudness: +%.1f dB, ceiling %d, high-pass %d Hz.",
                        cls.boost_db, int(cls.ceiling), int(cls.hpf_hz))

    @classmethod
    def active(cls) -> bool:
        return cls.boost_db > 0

    @classmethod
    def mastered_path(cls, src: str, boost: bool = True) -> str:
        """Path of the mastered copy of src (created on first use). Falls back to src on error.
        boost=False (USB headphones / speaker): only the user volume is applied."""
        boost_db = cls.boost_db if boost else 0.0
        vol = cls.volume_db
        if boost_db <= 0 and vol == 0:
            return src
        try:
            st = os.stat(src)
            hpf = cls.hpf_hz if boost else 0.0
            key = f"v3|{os.path.abspath(src)}|{st.st_mtime_ns}|{st.st_size}|{boost_db}|{cls.ceiling}|{hpf}|{vol}"
            name = hashlib.sha1(key.encode("utf-8")).hexdigest()[:20] + ".wav"
            folder = cls._dir_for(vol, cls.cache_dir or _default_cache_dir())
            os.makedirs(folder, exist_ok=True)
            dst = os.path.join(folder, name)
            if not os.path.isfile(dst):
                master_file(src, dst, boost_db, cls.ceiling, hpf, volume_db=vol)
            return dst
        except Exception as exc:
            logger.debug("Loudness mastering failed for %s: %s", src, exc)
            return src

    @classmethod
    def warm_cache(cls, root: str) -> int:
        """Pre-master the keystroke recordings (letters, digits, signs) under root, in a
        background thread, so the first press of each key is not late.

        Only those: every other recording is mastered the first time it is played and
        then kept. Mastering the whole bank (9000+ files) at every start kept one
        processor core at 100% for many minutes - the device ran hot and slow, and the
        battery drained."""
        if not cls.active() or not os.path.isdir(root):
            return 0
        import time
        started = time.monotonic()
        n = 0
        for dirpath, _, files in os.walk(root):
            in_characters = os.path.basename(dirpath).lower() == "characters"
            for f in files:
                low = f.lower()
                if low.endswith(".wav") and (in_characters or low.startswith("char_")):
                    cls.mastered_path(os.path.join(dirpath, f))
                    n += 1
                    time.sleep(0.005)  # leave the processor to the keys and the voice
        logger.info("Loudness cache: %d keystroke recordings ready in %.1f s.", n, time.monotonic() - started)
        return n
