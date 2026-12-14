"""
Brailce Audio Device Coordinator
===============================

Coordinates exclusive access to the I2S DAC (MAX98357A) and ALSA sound card.
Ensures seamless, clean handoff between speech playback (Piper Neural TTS,
cached keystrokes) and tactile sound effects without ALSA device collisions,
DMA buffer underruns, or loud static noise.

Safe Playback Rules:
1. Always acquire exclusive device lock before opening the audio device.
2. Only one playback process runs at any time.
3. Playback uses the standard mode-introduction pipeline: aplay -q <file.wav>.
   Never stream raw bytes or piped WAV data to aplay via stdin.
4. No file is ever modified before playback — the ORIGINAL wav path is
   handed to aplay. No resampling, upsampling, gain staging, limiting, or
   temp WAV rewriting happens here.
5. Allow hardware DMA clock to settle after interrupting any active process.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from typing import Optional, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)


def _playback_cards() -> Tuple[Optional[str], Optional[str]]:
    """(I2S DAC card number, USB headphone/speaker card number) from /proc/asound."""
    cards_path = Path("/proc/asound/cards")
    if not cards_path.is_file():
        return None, None
    dac_card = None
    usb_card = None
    try:
        content = cards_path.read_text()
        for line in content.splitlines():
            line = line.strip()
            if line and line[0].isdigit() and "[" in line:
                num = line.split("[")[0].strip()
                name = line.split("[")[1].split("]")[0].strip()
                desc = line.split(":")[-1].strip() if ":" in line else ""
                card_dir = Path(f"/proc/asound/card{num}")
                # Verify card has playback subdevice (pcm*p), not capture-only microphone
                if any(p.is_dir() and p.name.endswith("p") for p in card_dir.glob("pcm*")):
                    full = (name + " " + desc).lower()
                    if "hdmi" in full:
                        continue
                    if any(k in full for k in ["dac", "hifiberry", "max98357", "snd_rpi", "pcm5102a"]):
                        dac_card = num
                    elif "usb" in full and not any(k in full for k in ["cam", "webcam"]):
                        usb_card = num
    except Exception:
        pass
    return dac_card, usb_card


def _find_usb_audio_device() -> Optional[str]:
    """USB headphones / USB speaker plugged in right now (plughw:<N>,0), or None.

    Off when speech.prefer_usb_audio is false (AudioDeviceCoordinator.prefer_usb)."""
    if not AudioDeviceCoordinator.prefer_usb:
        return None
    usb_card = _playback_cards()[1]
    return f"plughw:{usb_card},0" if usb_card is not None else None


def _find_bluetooth_audio_device() -> Optional[str]:
    """Bluetooth headphones connected right now (bluealsa:DEV=...,PROFILE=a2dp), or None."""
    try:
        from brailce.audio.bluetooth import BluetoothAudio
        return BluetoothAudio.playback_device()
    except Exception:
        return None


def _find_best_alsa_device() -> Optional[str]:
    """Best hardware playback device: plugged-in USB headphones/speaker first
    (when preferred), else the I2S DAC (MAX98357A), else any USB card."""
    usb = _find_usb_audio_device()
    if usb:
        return usb
    dac_card, usb_card = _playback_cards()
    chosen = dac_card or usb_card
    return f"plughw:{chosen},0" if chosen is not None else None


class AudioDeviceCoordinator:
    """
    Singleton audio coordinator that manages DAC access and active playback
    processes across Piper TTS, cached character WAVs, and sound effects.

    Playback and volume policy:
    - Non-Windows playback opens the ALSA *default* device first
      (``aplay -q <file.wav>``) - the system default route, exactly like the
      reference repo (BRAILCE-TYPING-AND-AI-ONLY), which configures no
      ~/.asoundrc / /etc/asound.conf; on nonzero exit, timeout, or launch
      failure it retries exactly once on the best hardware card
      (``plughw:<N>,0``).
    - The WAV file is played whole: its path is passed to aplay. With
      speech.loudness_boost_db > 0 it is a cached loudness-mastered COPY
      (brailce/speech/speaker_master.py: high-pass + gain + peak limiter);
      at 0 dB it is the original file. No resampling.
    - ``set_volume()`` is the single volume control: it drives the ALSA
      softvol control "Master" via best-effort ``amixer sset`` in a daemon
      thread. Nothing else touches volume.
    - Never stream raw bytes or piped WAV data to aplay via stdin.
    """

    # Plugged-in USB headphones / USB speaker take over from the built-in speaker
    # (config speech.prefer_usb_audio). They get the original sound, without the
    # loudness boost that is only meant for the small built-in speaker.
    prefer_usb: bool = True

    _lock = threading.RLock()
    # Guards only _active_process / _active_owner. The playback lock above is held by
    # the playing thread for the whole clip, so interrupt_active() must not need it:
    # it used to, and an "interrupt" then waited until the clip had finished.
    _state_lock = threading.Lock()
    _active_process: Optional[subprocess.Popen] = None
    _active_owner: Optional[str] = None

    _bt_last_warning: float = 0.0

    @classmethod
    def set_volume(cls, volume: int) -> None:
        """Best-effort system volume via ``amixer sset Master`` (a no-op unless
        the system card exposes a Master control; the reference repo sets no
        ALSA mixer - loudness is mastered in the WAV bank)."""
        try:
            pct = max(0, min(100, int(volume)))
        except (TypeError, ValueError):
            return
        try:  # the I2S amp has no mixer: the volume is applied to the sound itself
            from brailce.speech.speaker_master import SpeakerMaster
            SpeakerMaster.set_level(pct)
        except Exception:
            pass
        try:
            def _fire_amixer() -> None:
                try:
                    subprocess.run(["amixer", "sset", "Master", f"{pct}%", "unmute"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
                except Exception:
                    pass  # missing amixer/control must never break speech (thread absorbs it)

            threading.Thread(target=_fire_amixer, daemon=True).start()
        except Exception:
            pass  # decorative best-effort: never block the caller (keyboard input thread)

    @classmethod
    def get_lock(cls) -> threading.RLock:
        """Get the shared re-entrant audio device lock."""
        return cls._lock

    @classmethod
    def register_process(cls, proc: subprocess.Popen, owner: str) -> None:
        """Register the currently playing audio process."""
        with cls._state_lock:
            cls._active_process = proc
            cls._active_owner = owner

    @classmethod
    def unregister_process(cls, proc: Optional[subprocess.Popen] = None) -> None:
        """Unregister the active audio process upon completion."""
        with cls._state_lock:
            if proc is None or cls._active_process is proc:
                cls._active_process = None
                cls._active_owner = None

    @classmethod
    def interrupt_active(cls, target_owner: Optional[str] = None) -> None:
        """
        Immediately terminate the currently playing audio process (it is not played
        again on another output). Gives the hardware a moment to reset the I2S DMA
        buffer cleanly. Does not wait for the playback lock.
        """
        try:  # the Bluetooth stream has no process of its own for each sound
            from brailce.audio.bluetooth import BluetoothStream
            BluetoothStream.interrupt(target_owner)
        except Exception:
            pass
        with cls._state_lock:
            proc = cls._active_process
            if proc is None or (target_owner is not None and cls._active_owner != target_owner):
                return
            owner = cls._active_owner
            cls._active_process = None
            cls._active_owner = None
            try:
                proc._brailce_interrupted = True  # read by _run_aplay: no retry elsewhere
            except Exception:
                pass
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=0.2)
                except Exception:
                    proc.kill()
                    try:
                        proc.wait(timeout=0.1)
                    except Exception:
                        pass
        except Exception as exc:
            logger.debug("Error interrupting active audio process (%s): %s", owner, exc)
        finally:
            # Allow ALSA I2S DMA clock to settle before the next audio stream opens
            time.sleep(0.05)

    @classmethod
    def _run_aplay(cls, cmd: list, owner: str, timeout: float,
                   errors: Optional[list] = None) -> Optional[bool]:
        """Run one aplay invocation, registering the process. True on clean exit 0,
        False on failure, None when it was stopped by interrupt_active() (the caller
        must then not play the file on another output). With ``errors`` (a list) aplay's
        error text is appended to it."""
        proc = None
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE if errors is not None else subprocess.DEVNULL,
            )
            cls.register_process(proc, owner)
            if errors is not None:
                _out, err = proc.communicate(timeout=timeout)
                if err and proc.returncode != 0:
                    errors.append(err.decode("utf-8", "replace").strip()[-300:])
            else:
                proc.wait(timeout=timeout)
            if getattr(proc, "_brailce_interrupted", False) is True:
                return None
            if proc.returncode == 0:
                time.sleep(0.12)  # Allow ALSA hardware ring buffer to completely drain to DAC
                return True
            logger.debug("aplay exited %s for: %s", proc.returncode, cmd[-1])
            return False
        except subprocess.TimeoutExpired:
            if proc and proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
            if errors is not None:
                errors.append(f"no answer after {timeout:.0f} s")
            logger.debug("Playback timeout for: %s", cmd[-1])
            return False
        except Exception as exc:
            if proc is not None and getattr(proc, "_brailce_interrupted", False) is True:
                return None
            logger.debug("aplay failed for %s: %s", cmd[-1], exc)
            return False
        finally:
            cls.unregister_process(proc)

    # ---- Bluetooth helpers ----

    @classmethod
    def _bluetooth_failed(cls, device: str, errors: list) -> None:
        """Say in the log why the headset did not play (at most once a minute)."""
        now = time.monotonic()
        if now - cls._bt_last_warning < 60.0:
            return
        cls._bt_last_warning = now
        logger.warning("Bluetooth headset did not play (%s): %s - using the speaker. "
                       "Check with: sudo bash tools/bluetooth_check.sh",
                       device, "; ".join(e for e in errors if e) or "aplay failed")

    @classmethod
    def play_wav_file(
        cls,
        wav_path: str,
        owner: str = "audio",
        timeout: float = 15.0,
    ) -> bool:
        """
        Safely play a WAV file using the exact standard mode-introduction pipeline:
            aplay -q <wav_path>

        Acquires exclusive device lock, registers the process, waits for completion,
        and unregisters safely. The file is played whole and unmodified — the
        ORIGINAL path is passed to aplay. On failure of the ALSA default device
        (nonzero exit, timeout, or launch error) it retries exactly once on the
        best hardware card (plughw:<N>,0). Never streams raw bytes or uses stdin.
        """
        if not wav_path or not os.path.isfile(wav_path):
            logger.debug("Audio file does not exist: %r", wav_path)
            return False

        # Bluetooth headphones connected, or USB headphones / speaker plugged in: play
        # the original file there first (Bluetooth before USB).
        if sys.platform != "win32":
            # The output is chosen only when it is this sound's turn (the lock): a sound
            # that waited for another one must not go to the speaker because the
            # headset was not connected yet when it was asked for.
            with cls._lock:
                bt_dev = _find_bluetooth_audio_device()
                for ext_dev in (bt_dev, _find_usb_audio_device()):
                    if not ext_dev:
                        continue
                    from brailce.speech.speaker_master import SpeakerMaster
                    is_bt = ext_dev is bt_dev
                    one_off = os.path.abspath(wav_path).startswith(os.path.abspath(tempfile.gettempdir()))
                    ext_path = SpeakerMaster.mastered_path(wav_path, boost=False)
                    errors: list = []
                    try:
                        with cls._lock:
                            if is_bt:
                                # One stream that stays open (see BluetoothStream): earbuds
                                # lose short sounds when every clip opens its own link.
                                from brailce.audio.bluetooth import BluetoothStream
                                result = BluetoothStream.play(ext_dev, ext_path, owner, timeout)
                                if result is False:
                                    errors.append(BluetoothStream.last_error)
                            else:
                                result = cls._run_aplay(["aplay", "-D", ext_dev, "-q", ext_path], owner, timeout)
                        if result is None:
                            return False  # stopped on purpose: not again on the speaker
                        if result:
                            return True
                    finally:
                        if one_off and ext_path != wav_path:  # one-off live TTS file: no copy kept
                            try:
                                os.remove(ext_path)
                            except OSError:
                                pass
                    if is_bt:
                        cls._bluetooth_failed(ext_dev, errors or [])
                    logger.debug("Playback on %s failed; trying the next output.", ext_dev)

        # Optional loudness mastering (speech.loudness_boost_db > 0): play a mastered
        # COPY of the file, still passed whole to aplay. Off (0 dB) = original file.
        from brailce.speech.speaker_master import SpeakerMaster
        play_path = SpeakerMaster.mastered_path(wav_path)
        is_temp_copy = play_path != wav_path and os.path.abspath(wav_path).startswith(
            os.path.abspath(tempfile.gettempdir()))

        if sys.platform != "win32":
            try:
                with cls._lock:
                    result = cls._run_aplay(["aplay", "-q", play_path], owner, timeout)
                    if result is None:
                        return False  # stopped on purpose: no second try
                    if result:
                        return True
                    best_dev = _find_best_alsa_device()
                    if best_dev:
                        if cls._run_aplay(["aplay", "-D", best_dev, "-q", play_path], owner, timeout):
                            return True
                    return False
            finally:
                if is_temp_copy:  # one-off live TTS file: do not keep its mastered copy
                    try:
                        os.remove(play_path)
                    except OSError:
                        pass
        else:
            # Windows fallback
            try:
                import winsound
                winsound.PlaySound(play_path, winsound.SND_FILENAME)
                return True
            except Exception as exc:
                logger.debug("winsound playback failed: %s", exc)
                return False
