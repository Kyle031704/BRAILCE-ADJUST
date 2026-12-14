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
        if changed and device:
            cls._full_volume()
        return device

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
            while not cls._monitor_stop.is_set():
                try:
                    cls.refresh()
                except Exception:
                    logger.debug("Bluetooth monitor error.", exc_info=True)
                cls._monitor_stop.wait(cls.POLL_SECONDS)

        cls._monitor = threading.Thread(target=_loop, name="brailce-bluetooth", daemon=True)
        cls._monitor.start()
        return True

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
            return True
