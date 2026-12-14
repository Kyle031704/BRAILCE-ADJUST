"""
Bluetooth headphones / earbuds / speaker for Brailce
====================================================

Brailce plays every sound with ``aplay``. Bluetooth audio therefore goes through
bluez-alsa (the ``bluealsa`` service), which gives a connected headset an ALSA
name ``aplay`` can open: ``bluealsa:DEV=XX:XX:XX:XX:XX:XX,PROFILE=a2dp``.
Install it once on the Pi with ``sudo bash tools/setup_bluetooth_audio.sh``.

- ``playback_device()``: the ALSA name of the headset connected right now, or
  None (then the USB audio device or the built-in speaker is used). It is read
  from ``bluealsa-aplay -L`` every few seconds by a background thread, so
  playing a sound never waits for it.
- ``connect()``: reconnect a headset that was paired before, or look for a new
  one that is in pairing mode, then pair, trust and connect it.
- ``disconnect()``: back to the speaker.

A paired headset reconnects by itself when it is switched on near the device.
"""

from __future__ import annotations

import glob
import logging
import re
import shutil
import subprocess
import threading
import time
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

_MAC_RE = re.compile(r"([0-9A-F]{2}(?::[0-9A-F]{2}){5})", re.I)
_PCM_RE = re.compile(r"^(bluealsa:[^\s]*DEV=([0-9A-F:]{17})[^\s]*PROFILE=a2dp[^\s]*)", re.I)
AUDIO_SINK_UUID = "0000110b"
# Names that are a headset even when the device has not told its services yet
_AUDIO_NAME_RE = re.compile(r"airpods|buds|headphone|headset|earphone|earbud|speaker|beats|jbl|sony|bose", re.I)
_KEEP_ALIVE_RE = re.compile(r"--(?:a2dp-)?keep-alive[= ](\d+(?:\.\d+)?)")


def _run(cmd: List[str], timeout: float = 10.0) -> str:
    """Run a command and return its output ("" on any failure)."""
    try:
        res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
        return (res.stdout or "") + (res.stderr or "")
    except Exception as exc:
        logger.debug("%s failed: %s", " ".join(cmd), exc)
        return ""


class BluetoothAudio:
    """Finds, connects and reports the Bluetooth audio device (see module docstring)."""

    POLL_SECONDS = 3.0
    SCAN_SECONDS = 15
    CONNECT_WAIT_S = 10.0

    _device: Optional[str] = None       # ALSA name of the connected headset
    _device_mac: Optional[str] = None
    _monitor: Optional[threading.Thread] = None
    _monitor_stop = threading.Event()
    _busy = threading.Lock()            # one connect / disconnect at a time
    _keep_alive: Optional[float] = None
    # Why the last connect() did not give sound: "" | "no_device" | "no_sound"
    # ("no_sound" = the headset is connected to the Pi but bluez-alsa has no sound
    # channel to it, e.g. the desktop sound server took the headset).
    last_problem: str = ""
    # Volume changed on the headset itself (its buttons / touch control): called with
    # the new volume in percent, so the app can show and say it.
    volume_listener = None
    VOLUME_POLL_SECONDS = 1.0
    _volume: Optional[int] = None

    # ---- availability ----

    @classmethod
    def available(cls) -> bool:
        """True when the Pi has what Bluetooth audio needs (bluetoothctl + bluez-alsa)."""
        return bool(shutil.which("bluetoothctl") and shutil.which("bluealsa-aplay"))

    @classmethod
    def keep_alive_seconds(cls) -> float:
        """How long bluez-alsa keeps the link to the headset open after a sound (0 =
        it closes at once), as set by tools/setup_bluetooth_audio.sh."""
        if cls._keep_alive is None:
            value = 0.0
            for path in glob.glob("/etc/systemd/system/blue*alsa*.service.d/*.conf"):
                try:
                    with open(path, encoding="utf-8") as f:
                        m = _KEEP_ALIVE_RE.search(f.read())
                    if m:
                        value = float(m.group(1))
                except (OSError, ValueError):
                    pass
            cls._keep_alive = value
        return cls._keep_alive

    # ---- playback device ----

    @classmethod
    def playback_device(cls) -> Optional[str]:
        return cls._device

    @classmethod
    def _read_pcm(cls) -> Tuple[Optional[str], Optional[str]]:
        """(ALSA name, MAC) of the first connected A2DP playback device, from bluez-alsa."""
        for line in _run(["bluealsa-aplay", "-L"], timeout=4.0).splitlines():
            m = _PCM_RE.match(line.strip())
            if m:
                mac = m.group(2).upper()
                return f"bluealsa:DEV={mac},PROFILE=a2dp", mac
        return None, None

    @classmethod
    def refresh(cls) -> Optional[str]:
        device, mac = cls._read_pcm()
        changed = device != cls._device
        if changed:
            logger.info("Bluetooth audio: %s", f"using {mac}" if device else "headset gone, using the speaker")
        cls._device, cls._device_mac = device, mac
        if changed and not device:
            BluetoothStream.close()
        if changed:
            cls._volume = None  # the next reading is the starting point, not a change
        if changed and device:
            cls._full_volume()
        return device

    @staticmethod
    def _read_volume() -> Optional[int]:
        """The headset's own volume in percent, as bluez-alsa knows it (None = unknown)."""
        out = _run(["amixer", "-D", "bluealsa", "scontents"], timeout=4.0)
        for block in re.split(r"(?m)^(?=Simple mixer control)", out):
            first = block.split("\n", 1)[0].lower()
            if "a2dp" not in first:
                continue
            m = re.search(r"Playback\s+\d+\s+\[(\d+)%\]", block)
            if m:
                return int(m.group(1))
        return None

    @classmethod
    def _check_volume(cls) -> None:
        """Tell the listener when the volume was changed on the headset."""
        volume = cls._read_volume()
        if volume is None:
            return
        previous, cls._volume = cls._volume, volume
        if previous is not None and volume != previous and cls.volume_listener:
            logger.info("Bluetooth headset volume: %d%%", volume)
            try:
                cls.volume_listener(volume)
            except Exception:
                logger.debug("Bluetooth volume listener failed.", exc_info=True)

    @staticmethod
    def _full_volume() -> None:
        """bluez-alsa has its own volume for each headset, and some headsets (AirPods)
        start it low or muted. Set it to full: Brailce's own volume (Space with + / -)
        is what makes the sound louder or softer."""
        for line in _run(["amixer", "-D", "bluealsa", "scontrols"], timeout=4.0).splitlines():
            m = re.search(r"'([^']+)'", line)
            if m and "a2dp" in m.group(1).lower():
                _run(["amixer", "-D", "bluealsa", "sset", m.group(1), "100%", "unmute"], timeout=4.0)

    @classmethod
    def start_monitor(cls) -> bool:
        """Watch for a headset connecting / disconnecting (no-op without bluez-alsa)."""
        if not cls.available():
            logger.info("Bluetooth audio not set up (run tools/setup_bluetooth_audio.sh).")
            return False
        if cls._monitor is not None and cls._monitor.is_alive():
            return True
        cls._monitor_stop.clear()

        def _loop() -> None:
            last_refresh = 0.0
            try:
                cls._auto_connect()
            except Exception:
                logger.debug("Bluetooth auto-connect failed.", exc_info=True)
            while not cls._monitor_stop.is_set():
                try:
                    if time.monotonic() - last_refresh >= cls.POLL_SECONDS:
                        last_refresh = time.monotonic()
                        cls.refresh()
                    if cls._device:
                        cls._check_volume()
                except Exception:
                    logger.debug("Bluetooth monitor error.", exc_info=True)
                cls._monitor_stop.wait(cls.VOLUME_POLL_SECONDS if cls._device else cls.POLL_SECONDS)

        cls._monitor = threading.Thread(target=_loop, name="brailce-bluetooth", daemon=True)
        cls._monitor.start()
        return True

    @classmethod
    def _auto_connect(cls) -> None:
        """Once at start-up: connect a headset that was paired before and is switched
        on (earbuds such as AirPods do not connect to the Pi by themselves)."""
        if cls.refresh() or not cls._busy.acquire(blocking=False):
            return
        try:
            for mac in cls._devices("Paired"):
                if not cls._is_audio(cls._info(mac)):
                    continue
                _run(["bluetoothctl", "connect", mac], timeout=15.0)
                if cls._wait_for_pcm(6.0):
                    logger.info("Bluetooth: %s connected at start-up.", mac)
                    return
        finally:
            cls._busy.release()

    @classmethod
    def stop_monitor(cls) -> None:
        cls._monitor_stop.set()

    # ---- bluetoothctl helpers ----

    @staticmethod
    def _devices(kind: str = "") -> List[str]:
        """MAC addresses from `bluetoothctl devices [Paired|Connected]`."""
        cmd = ["bluetoothctl", "devices"] + ([kind] if kind else [])
        out = _run(cmd, timeout=6.0)
        if kind == "Paired" and "Device" not in out:
            out = _run(["bluetoothctl", "paired-devices"], timeout=6.0)  # older bluez
        macs = []
        for line in out.splitlines():
            if line.strip().startswith("Device"):
                m = _MAC_RE.search(line)
                if m:
                    macs.append(m.group(1).upper())
        return macs

    @staticmethod
    def _info(mac: str) -> str:
        return _run(["bluetoothctl", "info", mac], timeout=6.0)

    @staticmethod
    def _is_audio(info: str) -> bool:
        low = info.lower()
        if AUDIO_SINK_UUID in low or "audio sink" in low or "icon: audio-" in low:
            return True
        # Class of device: major class 4 = audio / video (headset, headphones, speaker)
        m = re.search(r"class:\s*0x([0-9a-f]+)", low)
        if m and (int(m.group(1), 16) >> 8) & 0x1F == 4:
            return True
        # A new headset may not have told its services yet: go by its name
        m = re.search(r"^\s*(?:name|alias):\s*(.+)$", low, re.M)
        return bool(m and _AUDIO_NAME_RE.search(m.group(1)))

    @staticmethod
    def _is_connected(info: str) -> bool:
        return bool(re.search(r"^\s*Connected:\s*yes", info, re.M | re.I))

    @staticmethod
    def _rssi(info: str) -> int:
        m = re.search(r"RSSI:.*?(-\d+)", info)
        return int(m.group(1)) if m else -999

    @staticmethod
    def _name(info: str, mac: str) -> str:
        m = re.search(r"^\s*(?:Name|Alias):\s*(.+)$", info, re.M)
        return m.group(1).strip() if m else mac

    @classmethod
    def _wait_for_pcm(cls, timeout: float) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if cls.refresh():
                return True
            time.sleep(0.5)
        return False

    # ---- connect / disconnect ----

    @classmethod
    def _link(cls, mac: str, wait: float) -> bool:
        """Connect to a paired headset and wait for its sound channel. A headset that
        is connected but gives no sound channel is disconnected and tried once more."""
        for attempt in (1, 2):
            _run(["bluetoothctl", "connect", mac], timeout=15.0)
            if cls._wait_for_pcm(wait):
                return True
            if not cls._is_connected(cls._info(mac)):
                return False  # switched off / out of range
            cls.last_problem = "no_sound"
            logger.warning("Bluetooth: %s is connected but bluez-alsa has no sound channel "
                           "to it (try %d). Run: sudo bash tools/bluetooth_check.sh", mac, attempt)
            if attempt == 1:
                _run(["bluetoothctl", "disconnect", mac], timeout=10.0)
                time.sleep(2.0)
        return False

    @classmethod
    def connect(cls) -> Tuple[bool, str]:
        """Connect a headset: a paired one that is switched on, else a new one in
        pairing mode. Returns (connected, device name); ``last_problem`` says why not.
        Takes up to about a minute."""
        if not cls.available():
            return False, ""
        if not cls._busy.acquire(blocking=False):
            return bool(cls._device), ""
        try:
            cls.last_problem = ""
            _run(["rfkill", "unblock", "bluetooth"], timeout=4.0)
            _run(["bluetoothctl", "power", "on"], timeout=6.0)
            _run(["bluetoothctl", "pairable", "on"], timeout=6.0)
            if cls.refresh():
                return True, cls._name(cls._info(cls._device_mac or ""), cls._device_mac or "")

            # 1. A headset paired earlier
            for mac in cls._devices("Paired"):
                info = cls._info(mac)
                if not cls._is_audio(info):
                    continue
                if cls._link(mac, 6.0):
                    return True, cls._name(info, mac)

            # 2. A new headset in pairing mode: the nearest audio device found
            known = set(cls._devices("Paired"))
            _run(["bluetoothctl", "--timeout", str(cls.SCAN_SECONDS), "scan", "on"],
                 timeout=cls.SCAN_SECONDS + 8.0)
            found = []
            for mac in cls._devices():
                if mac in known:
                    continue
                info = cls._info(mac)
                if cls._is_audio(info):
                    found.append((cls._rssi(info), mac, cls._name(info, mac)))
            found.sort(reverse=True)
            logger.info("Bluetooth: new audio devices found: %s",
                        ", ".join(f"{name} ({mac})" for _r, mac, name in found) or "none")
            for _rssi, mac, name in found[:3]:
                logger.info("Bluetooth: pairing with %s (%s)", name, mac)
                out = _run(["bluetoothctl", "pair", mac], timeout=25.0)
                if "successful" not in out.lower() and "alreadyexists" not in out.lower():
                    logger.warning("Bluetooth: pairing with %s did not finish: %s", name, out.strip()[-200:])
                _run(["bluetoothctl", "trust", mac], timeout=6.0)
                if cls._link(mac, cls.CONNECT_WAIT_S):
                    return True, name
            if not cls.last_problem:
                cls.last_problem = "no_device"
            return False, ""
        finally:
            cls._busy.release()

    @classmethod
    def disconnect(cls) -> bool:
        """Disconnect the headset; sound returns to the USB device / built-in speaker."""
        if not cls.available():
            return False
        with cls._busy:
            macs = cls._devices("Connected") or ([cls._device_mac] if cls._device_mac else [])
            for mac in macs:
                if mac and cls._is_audio(cls._info(mac)):
                    _run(["bluetoothctl", "disconnect", mac], timeout=10.0)
            cls._device, cls._device_mac = None, None
            BluetoothStream.close()
            return True


def _load_pcm(wav_path: str, rate: int) -> Optional[bytes]:
    """The WAV as 16-bit stereo at ``rate`` (what the headset stream carries), or None."""
    import wave

    import numpy as np
    try:
        with wave.open(wav_path, "rb") as w:
            if w.getsampwidth() != 2:
                return None
            channels, src_rate = w.getnchannels(), w.getframerate()
            data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        if channels > 1:
            data = data[: data.size - data.size % channels].reshape(-1, channels)
            left, right = data[:, 0], data[:, 1]
        else:
            left = right = data
        if src_rate != rate and left.size:
            n = int(round(left.size * rate / src_rate))
            x = np.linspace(0.0, left.size - 1, n)
            idx = np.arange(left.size)
            new_left = np.interp(x, idx, left)
            new_right = new_left if right is left else np.interp(x, idx, right)
            left, right = new_left.astype(np.int16), new_right.astype(np.int16)
        out = np.empty(left.size * 2, dtype=np.int16)
        out[0::2], out[1::2] = left, right
        return out.tobytes()
    except Exception as exc:
        logger.debug("Could not read %s for Bluetooth: %s", wav_path, exc)
        return None


class _Job:
    def __init__(self, data: bytes, owner: str) -> None:
        self.data, self.owner, self.pos = data, owner, 0
        self.done = threading.Event()
        self.interrupted = False
        self.failed = False


class BluetoothStream:
    """
    One sound stream to the headset that stays open while it is in use.

    Playing each recording with its own ``aplay`` does not work on earbuds such as
    AirPods: the link is opened and closed around every sound, and the earbuds, which
    play about half a second late, throw away what they had not played yet when it
    closes. A short sound (one letter) is then never heard at all.

    Here one ``aplay`` reads raw sound from a pipe and stays open. A thread feeds it
    without a break: the recording being played, and silence in between, so the
    earbuds never switch off between letters. After IDLE_CLOSE_S without any sound the
    stream is closed to save the batteries; the next sound opens it again and waits
    START_SILENCE_S so its start is not lost.
    """

    RATE = 44100
    CHUNK_BYTES = 882 * 4            # 20 ms of 16-bit stereo
    START_SILENCE_S = 0.9
    IDLE_CLOSE_S = 600.0
    RETRY_AFTER_S = 5.0

    _lock = threading.Lock()
    _proc: Optional[subprocess.Popen] = None
    _device: Optional[str] = None
    _job: Optional[_Job] = None
    _started_at = 0.0
    _last_sound = 0.0
    _failed_at = 0.0
    last_error = ""

    @classmethod
    def _open(cls, device: str) -> bool:
        """Start aplay and the feeding thread (call with _lock held)."""
        try:
            proc = subprocess.Popen(
                ["aplay", "-q", "-D", device, "-t", "raw", "-f", "S16_LE", "-r", str(cls.RATE),
                 "-c", "2", "--buffer-time=150000", "-"],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, bufsize=0)
        except Exception as exc:
            cls.last_error = str(exc)
            cls._failed_at = time.monotonic()
            return False
        try:  # a small pipe: a sound starts, and stops, without a long delay
            import fcntl
            fcntl.fcntl(proc.stdin.fileno(), 1031, 16384)  # F_SETPIPE_SZ
        except Exception:
            pass
        cls._proc, cls._device = proc, device
        cls._started_at = cls._last_sound = time.monotonic()
        threading.Thread(target=cls._feed, args=(proc,), name="brailce-bt-stream", daemon=True).start()
        logger.info("Bluetooth stream to %s opened.", device)
        return True

    @classmethod
    def _feed(cls, proc: subprocess.Popen) -> None:
        silence = bytes(cls.CHUNK_BYTES)
        reason = "closed"
        while True:
            with cls._lock:
                if cls._proc is not proc:
                    break
                job = cls._job
                if job is not None:
                    data = job.data[job.pos: job.pos + cls.CHUNK_BYTES]
                    job.pos += cls.CHUNK_BYTES
                    cls._last_sound = time.monotonic()
                    if job.pos >= len(job.data):
                        cls._job = None
                        job.done.set()
                    if not data:
                        continue
                else:
                    data = silence
                    if time.monotonic() - cls._last_sound > cls.IDLE_CLOSE_S:
                        cls._proc = None
                        reason = "closed after a quiet time"
                        break
            try:
                proc.stdin.write(data)
            except Exception:
                reason = "stopped (headset gone?)"
                with cls._lock:
                    if cls._proc is proc:
                        cls._proc = None
                        cls._failed_at = time.monotonic()
                        job = cls._job
                        if job is not None:
                            cls._job = None
                            job.failed = True
                            job.done.set()
                break
        try:
            proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=1.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            err = (proc.stderr.read() or b"").decode("utf-8", "replace").strip()
            if err:
                cls.last_error = err[-300:]
        except Exception:
            pass
        logger.info("Bluetooth stream %s. %s", reason, cls.last_error if "gone" in reason else "")

    @classmethod
    def play(cls, device: str, wav_path: str, owner: str = "audio", timeout: float = 15.0) -> Optional[bool]:
        """Play the WAV on the headset and return when it has been sent: True = played,
        False = the headset did not take it (play it on the speaker), None = stopped by
        interrupt()."""
        data = _load_pcm(wav_path, cls.RATE)
        if not data:
            return False
        with cls._lock:
            if cls._proc is not None and (cls._device != device or cls._proc.poll() is not None):
                cls._proc = None  # other headset / aplay ended: the feeding thread stops
            if cls._proc is None:
                if time.monotonic() - cls._failed_at < cls.RETRY_AFTER_S:
                    return False
                if not cls._open(device):
                    return False
            wait = cls.START_SILENCE_S - (time.monotonic() - cls._started_at)
        if wait > 0:
            time.sleep(wait)  # the feeding thread sends silence meanwhile
        job = _Job(data, owner)
        with cls._lock:
            if cls._proc is None:
                return False
            cls._job = job
        if not job.done.wait(timeout + len(data) / (cls.RATE * 4.0)):
            with cls._lock:
                if cls._job is job:
                    cls._job = None
            cls.last_error = "the headset stopped taking sound"
            cls.close()
            return False
        if job.interrupted:
            return None
        return not job.failed

    @classmethod
    def interrupt(cls, owner: Optional[str] = None) -> bool:
        """Stop the sound being played (the stream stays open)."""
        with cls._lock:
            job = cls._job
            if job is None or (owner is not None and job.owner != owner):
                return False
            cls._job = None
            job.interrupted = True
            job.done.set()
            return True

    @classmethod
    def close(cls) -> None:
        with cls._lock:
            proc, cls._proc = cls._proc, None
            job, cls._job = cls._job, None
            if job is not None:
                job.failed = True
                job.done.set()
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass
