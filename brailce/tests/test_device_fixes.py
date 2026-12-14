"""
Tests for the December device fixes: steady battery percentage, Fn combos and key
timing, Backspace / Clear without dots, repeat last word / sentence, camera pause,
volume bar, single-write camera preview, Bluetooth headphones routing.
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import pytest

import brailce.input.evdev_input as evdev_input
import brailce.speech.audio_device as audio_device
from brailce.audio.bluetooth import BluetoothAudio
from brailce.core.app import BrailceApp
from brailce.core.events import AppMode, EventType, InputEvent
from brailce.input.evdev_input import EvdevInputDevice
from brailce.modes.free_input import FreeInputMode
from brailce.power.rpi_power import PiPowerMonitor
from brailce.speech.audio_device import AudioDeviceCoordinator
from brailce.speech.service import SpeechService
from brailce.tests.test_evdev_input import FAKE_ECODES, FakeEvdev, EV_KEY


# ---------------------------------------------------------------------------
# Battery
# ---------------------------------------------------------------------------

def _swap(word: int) -> int:
    return ((word << 8) & 0xFF00) | ((word >> 8) & 0x00FF)


class FakeGauge:
    """MAX17048 on a fake I2C bus: percent / volts settable, reads can fail."""

    def __init__(self, pct: float = 45.0, volts: float = 3.8) -> None:
        self.pct, self.volts, self.fail = pct, volts, False

    def read_word_data(self, addr: int, reg: int) -> int:
        if self.fail:
            raise OSError("I2C read failed")
        if reg == 0x02:
            return _swap(int(self.volts * 1000.0 * 16.0 / 1.25))
        return _swap(int(self.pct * 256))

    def close(self) -> None:
        pass


@pytest.fixture
def ups(monkeypatch):
    monkeypatch.setattr(PiPowerMonitor, "_init_i2c", lambda self: None)
    mon = PiPowerMonitor()
    mon._bus = FakeGauge()
    mon._ups_type, mon._ups_addr = "max17048", 0x36
    clock = [1000.0]
    monkeypatch.setattr("brailce.power.rpi_power.time.monotonic", lambda: clock[0])
    return mon, mon._bus, clock


class TestBatteryReading:
    def test_failed_read_keeps_last_value_instead_of_100(self, ups) -> None:
        mon, gauge, clock = ups
        assert mon.get_status().percentage == 45
        gauge.fail = True
        clock[0] += 5
        status = mon.get_status()
        assert status.percentage == 45  # was: "Plugged (100%)"

    def test_many_failed_reads_report_no_data_not_100(self, ups) -> None:
        mon, gauge, clock = ups
        mon.get_status()
        gauge.fail = True
        for _ in range(mon.MAX_READ_FAILURES + 2):
            clock[0] += 5
            status = mon.get_status()
        assert status.percentage is None

    def test_sudden_jump_is_followed_slowly(self, ups) -> None:
        mon, gauge, clock = ups
        assert mon.get_status().percentage == 45
        gauge.pct = 100.0  # gauge jumps right after the charger is plugged in
        seen = []
        for _ in range(12):  # one minute of 5 s polls
            clock[0] += 5
            seen.append(mon.get_status().percentage)
        assert max(seen) <= 48
        assert seen == sorted(seen)

    def test_one_wild_reading_is_ignored(self, ups) -> None:
        mon, gauge, clock = ups
        for _ in range(5):
            clock[0] += 5
            mon.get_status()
        gauge.pct = 99.0
        clock[0] += 30
        assert mon.get_status().percentage == 45  # median of the last readings
        gauge.pct = 45.0
        clock[0] += 30
        assert mon.get_status().percentage == 45

    def test_garbage_i2c_value_counts_as_failed_read(self, ups) -> None:
        mon, gauge, clock = ups
        mon.get_status()
        gauge.pct = 255.0
        clock[0] += 60
        assert mon.get_status().percentage == 45


class HungGauge(FakeGauge):
    """A gauge that answers nothing (not even a probe) until the I2C bus is freed."""

    def __init__(self) -> None:
        super().__init__()
        self.fail = True

    def read_byte(self, addr: int) -> int:
        if self.fail or addr != 0x36:
            raise OSError(121, "Remote I/O error")
        return 0


@pytest.fixture
def pi_root(monkeypatch):
    """Pretend to run as root on a Pi with pinctrl; record the pin commands. Nine SCL
    pulses followed by the STOP free the fake gauge, as on the device."""
    import brailce.power.rpi_power as rpi_power

    gauge = HungGauge()
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(tuple(cmd[2:]))
        pulses = sum(1 for c in calls if c == ("3", "op", "dl"))
        if pulses >= 9 and ("2", "ip", "pu") in calls:
            gauge.fail = False
        return MagicMock(returncode=0)

    monkeypatch.setattr(rpi_power.shutil, "which", lambda name: "/usr/bin/pinctrl")
    monkeypatch.setattr(rpi_power.os, "geteuid", lambda: 0, raising=False)
    monkeypatch.setattr(rpi_power.subprocess, "run", fake_run)

    def open_bus(self):
        self._bus = gauge
        return True

    monkeypatch.setattr(PiPowerMonitor, "_open_bus", open_bus)
    clock = [1000.0]
    monkeypatch.setattr(rpi_power.time, "monotonic", lambda: clock[0])
    return gauge, calls, clock


class TestGaugeBusRecovery:
    def test_hung_gauge_at_start_is_freed_and_found(self, pi_root) -> None:
        gauge, calls, clock = pi_root
        mon = PiPowerMonitor()
        assert mon._ups_type == "max17048"
        assert calls.count(("3", "op", "dl")) == 9
        assert calls[-2:] == [("2", "a3", "pu"), ("3", "a3", "pu")]  # pins back to I2C
        assert mon.get_status().percentage == 45

    def test_gauge_that_hangs_while_running_comes_back(self, pi_root) -> None:
        gauge, calls, clock = pi_root
        gauge.fail = False
        mon = PiPowerMonitor()
        assert mon.get_status().percentage == 45 and calls == []
        gauge.fail = True  # hangs (e.g. after an under-voltage)
        for _ in range(mon.MAX_READ_FAILURES + 1):
            clock[0] += 5
            mon.get_status()
        assert calls, "bus recovery was not tried"
        clock[0] += 5
        assert mon.get_status().percentage == 45

    def test_recovery_is_rate_limited(self, pi_root) -> None:
        gauge, calls, clock = pi_root
        mon = PiPowerMonitor()
        gauge.fail = True
        calls.clear()
        mon._init_i2c()  # still hung, but recovery ran a moment ago
        assert calls == []
        clock[0] += mon.BUS_RECOVERY_INTERVAL_S
        mon._init_i2c()
        assert calls

    def test_no_recovery_without_root(self, pi_root, monkeypatch) -> None:
        import brailce.power.rpi_power as rpi_power
        gauge, calls, clock = pi_root
        monkeypatch.setattr(rpi_power.os, "geteuid", lambda: 1000, raising=False)
        mon = PiPowerMonitor()
        assert mon._ups_type is None and calls == []


# ---------------------------------------------------------------------------
# Keypad: Fn combos and real key-press times
# ---------------------------------------------------------------------------

def _key(code, value=1, at=None):
    ev = types.SimpleNamespace(type=EV_KEY, code=code, value=value)
    if at is not None:
        ev.timestamp = lambda: at
    return ev


@pytest.fixture
def dev(monkeypatch):
    monkeypatch.setattr(evdev_input, "try_import_evdev", lambda: FakeEvdev())
    d = EvdevInputDevice()
    d._running = True
    d.received = []
    d.register_callback(lambda e: d.received.append(e.event_type))
    return d


class TestFnCombos:
    @pytest.mark.parametrize("key,expected", [
        ("KEY_KPPLUS", EventType.VOLUME_UP), ("KEY_EQUAL", EventType.VOLUME_UP),
        ("KEY_KPMINUS", EventType.VOLUME_DOWN), ("KEY_MINUS", EventType.VOLUME_DOWN),
        ("KEY_ENTER", EventType.REPEAT_PRESSED),
    ])
    def test_fn_held(self, dev, key, expected) -> None:
        dev._process_evdev_event(_key(FAKE_ECODES.KEY_FN, at=10.0))
        dev._process_evdev_event(_key(getattr(FAKE_ECODES, key), at=10.5))
        assert dev.received == [expected]

    def test_fn_released_keys_are_normal_again(self, dev) -> None:
        dev._process_evdev_event(_key(FAKE_ECODES.KEY_FN, at=10.0))
        dev._process_evdev_event(_key(FAKE_ECODES.KEY_FN, value=0, at=10.2))
        dev._process_evdev_event(_key(FAKE_ECODES.KEY_ENTER, at=10.5))
        assert dev.received == [EventType.ENTER_PRESSED]

    def test_lost_fn_release_expires(self, dev) -> None:
        dev._process_evdev_event(_key(FAKE_ECODES.KEY_FN, at=10.0))  # key-up never arrives
        dev._process_evdev_event(_key(FAKE_ECODES.KEY_ENTER, at=40.0))
        assert dev.received == [EventType.ENTER_PRESSED]

    def test_fn_key_from_config(self, monkeypatch) -> None:
        monkeypatch.setattr(evdev_input, "try_import_evdev", lambda: FakeEvdev())
        d = EvdevInputDevice(fn_keys="KEY_RIGHTALT", key_map={"KEY_F3": "repeat"})
        d._running = True
        got = []
        d.register_callback(lambda e: got.append(e.event_type))
        d._process_evdev_event(_key(FAKE_ECODES.KEY_RIGHTALT, at=5.0))
        d._process_evdev_event(_key(FAKE_ECODES.KEY_KPPLUS, at=5.3))
        d._process_evdev_event(_key(FAKE_ECODES.KEY_RIGHTALT, value=0, at=5.4))
        d._process_evdev_event(_key(FAKE_ECODES.KEY_F3, at=6.0))
        assert got == [EventType.VOLUME_UP, EventType.REPEAT_PRESSED]


class TestKeyTiming:
    def test_space_enter_combo_uses_press_times_not_processing_times(self, dev, monkeypatch) -> None:
        """Enter pressed 0.2 s after Space is a mode change even when the app only gets
        to it a second later (it was busy drawing / speaking the Space)."""
        clock = [100.0]
        monkeypatch.setattr(evdev_input.time, "time", lambda: clock[0])
        dev._process_evdev_event(_key(FAKE_ECODES.KEY_SPACE, at=100.0))
        clock[0] = 101.2
        dev._process_evdev_event(_key(FAKE_ECODES.KEY_ENTER, at=100.2))
        assert dev.received == [EventType.SPACE_PRESSED, EventType.MODE_PRESSED]

    def test_late_enter_is_a_normal_enter(self, dev) -> None:
        dev._process_evdev_event(_key(FAKE_ECODES.KEY_SPACE, at=100.0))
        dev._process_evdev_event(_key(FAKE_ECODES.KEY_ENTER, at=100.9))
        assert dev.received == [EventType.SPACE_PRESSED, EventType.ENTER_PRESSED]

    def test_bounce_is_judged_by_press_time(self, dev, monkeypatch) -> None:
        clock = [50.0]
        monkeypatch.setattr(evdev_input.time, "time", lambda: clock[0])
        dev._process_evdev_event(_key(FAKE_ECODES.KEY_H, at=50.00))
        clock[0] = 50.6  # read late, but pressed 30 ms after the first: still bounce
        dev._process_evdev_event(_key(FAKE_ECODES.KEY_H, at=50.03))
        assert dev.received == [EventType.CHARACTER_PRESSED]


# ---------------------------------------------------------------------------
# Free Input: Backspace / Clear without dots, repeat, Bluetooth commands
# ---------------------------------------------------------------------------

@pytest.fixture
def app():
    app = MagicMock(spec=BrailceApp)
    app.state = MagicMock()
    app.state.ai_processing = False
    app.state.number_mode = False
    app.state.language = "en"
    app.state.text_buffer = ""
    app.display = MagicMock()
    app.speech = MagicMock(spec=SpeechService)
    app.encoder = MagicMock()
    app.config = MagicMock()
    app.config.get.return_value = True
    app.bluetooth_command = MagicMock()
    return app


class TestFreeInputFixes:
    def test_backspace_clears_the_braille_dots(self, app) -> None:
        app.state.backspace.return_value = "A"
        FreeInputMode(app).handle_event(InputEvent(EventType.BACKSPACE_PRESSED))
        app.display.show_character.assert_called_with("Backspace")
        assert app.display.show_braille.call_args[0][:2] == (" ", "No dots")

    def test_clear_clears_the_braille_dots(self, app) -> None:
        FreeInputMode(app).handle_event(InputEvent(EventType.CLEAR_PRESSED))
        assert app.display.show_braille.call_args[0][:2] == (" ", "No dots")

    def test_repeat_says_the_last_sentence_again(self, app) -> None:
        mode = FreeInputMode(app)
        app.state.text_buffer = "GOOD MORNING"
        mode.handle_event(InputEvent(EventType.ENTER_PRESSED))
        app.speech.speak_sentence.reset_mock()
        app.state.text_buffer = ""
        mode.handle_event(InputEvent(EventType.REPEAT_PRESSED))
        app.speech.speak_sentence.assert_called_once_with("GOOD MORNING", interrupt=False)

    def test_repeat_says_the_last_word_again(self, app) -> None:
        mode = FreeInputMode(app)
        app.state.text_buffer = "CAT"
        mode.handle_event(InputEvent(EventType.SPACE_PRESSED))
        app.speech.speak_word_clean.reset_mock()
        mode.handle_event(InputEvent(EventType.REPEAT_PRESSED))
        app.speech.speak_word_clean.assert_called_once_with("CAT")

    def test_enter_with_nothing_typed_repeats(self, app) -> None:
        mode = FreeInputMode(app)
        app.state.text_buffer = "DOG"
        mode.handle_event(InputEvent(EventType.ENTER_PRESSED))
        app.speech.speak_word_clean.reset_mock()
        app.state.text_buffer = ""
        mode.handle_event(InputEvent(EventType.ENTER_PRESSED))
        app.speech.speak_word_clean.assert_called_once_with("DOG")

    def test_repeat_with_nothing_spoken_yet(self, app) -> None:
        FreeInputMode(app).handle_event(InputEvent(EventType.REPEAT_PRESSED))
        app.speech.speak_text.assert_called_once()
        app.speech.speak_word_clean.assert_not_called()

    @pytest.mark.parametrize("typed,connect", [("BT", True), ("BTOFF", False)])
    def test_bt_commands(self, app, typed, connect) -> None:
        app.state.text_buffer = typed
        FreeInputMode(app).handle_event(InputEvent(EventType.ENTER_PRESSED))
        app.bluetooth_command.assert_called_once_with(connect=connect)
        app.speech.speak_word_clean.assert_not_called()


# ---------------------------------------------------------------------------
# Camera pause
# ---------------------------------------------------------------------------

class TestCameraPause:
    def test_paused_reader_does_not_read_frames(self, monkeypatch) -> None:
        import time as _time
        import numpy as np
        from brailce.vision import camera as cam_mod

        monkeypatch.setattr(cam_mod.UsbWebcamDevice, "_init_camera", lambda self: False)
        cam = cam_mod.UsbWebcamDevice()

        class Cap:
            reads = 0
            grabs = 0

            def isOpened(self):
                return True

            def read(self):
                Cap.reads += 1
                _time.sleep(0.005)
                return True, np.zeros((4, 4, 3), np.uint8)

            def grab(self):
                Cap.grabs += 1
                return True

            def release(self):
                pass

        cam._cap = Cap()
        cam._is_active = True
        cam.set_paused(True)
        cam._start_reader_thread()
        try:
            _time.sleep(0.25)
            assert Cap.reads == 0
            cam.set_paused(False)
            _time.sleep(0.25)
            assert Cap.reads > 0 and Cap.grabs == 4  # stale frames thrown away first
            assert cam.capture_image() is not None
        finally:
            cam.close()


# ---------------------------------------------------------------------------
# LCD: volume bar and single-write camera preview
# ---------------------------------------------------------------------------

class FakePanel:
    """Stands in for the luma ILI9488 device: records what is sent."""

    def __init__(self, image) -> None:
        self.framebuffer = types.SimpleNamespace(prev_image=image.copy())
        self.commands, self.data_sizes, self.full_updates = [], [], 0

    def command(self, cmd, *args) -> None:
        self.commands.append((cmd,) + args)

    def data(self, data) -> None:
        self.data_sizes.append(len(data))

    def display(self, image) -> None:
        self.full_updates += 1
        self.framebuffer.prev_image = image.copy()


@pytest.fixture
def lcd():
    pytest.importorskip("PIL")
    from brailce.display.ili9488_display import ILI9488Display
    d = ILI9488Display()
    d._device = None
    d.initialize()
    d._device = None  # never touch real hardware in tests
    d._fb_file = None
    d.show_mode(AppMode.FREE_INPUT)
    return d


class TestLcd:
    def test_volume_bar_draws_filled_and_empty_steps(self, lcd) -> None:
        from brailce.display.ili9488_display import MODE_THEME, Palette
        lcd.show_volume(70, "Volume")
        accent = MODE_THEME[AppMode.FREE_INPUT][1]
        row = [lcd._image.getpixel((x, lcd._footer_y + 15)) for x in range(200, 440)]
        assert accent in row and Palette.SURFACE_HI in row
        assert lcd._last_status_msg == "Volume 70%"

    def test_preview_sends_only_the_picture_after_the_first_frame(self, lcd) -> None:
        np = pytest.importorskip("numpy")
        lcd.show_mode(AppMode.SCANNER)
        panel = FakePanel(lcd._image)
        lcd._device = panel
        frame = np.full((720, 1280, 3), 90, np.uint8)
        lcd.show_camera_preview(frame, status="Ready")
        assert panel.full_updates == 1 and panel.data_sizes == []
        lcd.show_camera_preview(frame, status="Ready")
        lcd.show_camera_preview(frame, status="Ready")
        assert panel.full_updates == 1
        picture = [n for n in panel.data_sizes if n > 1000]
        assert len(picture) == 2 and all(n < 480 * 320 * 3 for n in picture)
        lcd.show_camera_preview(frame, status="Move closer")  # status bar changed
        assert panel.full_updates == 2

    def test_other_screen_update_forces_full_preview_update(self, lcd) -> None:
        np = pytest.importorskip("numpy")
        lcd.show_mode(AppMode.SCANNER)
        panel = FakePanel(lcd._image)
        lcd._device = panel
        frame = np.full((720, 1280, 3), 90, np.uint8)
        lcd.show_camera_preview(frame, status="Ready")
        lcd.show_battery(55, False)  # header redrawn by the battery poller
        before = panel.full_updates
        lcd.show_camera_preview(frame, status="Ready")
        assert panel.full_updates == before + 1


# ---------------------------------------------------------------------------
# Bluetooth headphones
# ---------------------------------------------------------------------------

class TestBluetooth:
    def test_connected_headset_is_read_from_bluealsa(self, monkeypatch) -> None:
        import brailce.audio.bluetooth as bt
        listing = ("bluealsa:DEV=AA:BB:CC:11:22:33,PROFILE=a2dp,SRV=org.bluealsa\n"
                   "    My Earbuds, trusted audio-headset, playback\n")
        monkeypatch.setattr(bt, "_run", lambda cmd, timeout=10.0: listing)
        assert BluetoothAudio.refresh() == "bluealsa:DEV=AA:BB:CC:11:22:33,PROFILE=a2dp"
        monkeypatch.setattr(bt, "_run", lambda cmd, timeout=10.0: "")
        assert BluetoothAudio.refresh() is None

    def test_sound_goes_to_bluetooth_before_usb_and_speaker(self, monkeypatch, tmp_path) -> None:
        wav = tmp_path / "a.wav"
        wav.write_bytes(b"RIFF0000WAVE")
        made = []
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(AudioDeviceCoordinator, "_run_aplay",
                            classmethod(lambda cls, cmd, owner, timeout, errors=None: made.append(cmd) or True))
        import brailce.audio.bluetooth as bt
        monkeypatch.setattr(bt.BluetoothStream, "play", classmethod(
            lambda cls, dev, path, owner="a", timeout=15.0: made.append(["aplay", "-D", dev]) or True))
        monkeypatch.setattr(audio_device, "_playback_cards", lambda: ("1", "2"))
        monkeypatch.setattr(BluetoothAudio, "_device", "bluealsa:DEV=AA:BB:CC:11:22:33,PROFILE=a2dp")
        assert AudioDeviceCoordinator.play_wav_file(str(wav))
        assert made[0][:3] == ["aplay", "-D", "bluealsa:DEV=AA:BB:CC:11:22:33,PROFILE=a2dp"]

    def test_bluetooth_failure_falls_back(self, monkeypatch, tmp_path) -> None:
        wav = tmp_path / "a.wav"
        wav.write_bytes(b"RIFF0000WAVE")
        made = []

        def fake(cls, cmd, owner, timeout, errors=None):
            made.append(cmd)
            return "bluealsa" not in " ".join(cmd)

        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(AudioDeviceCoordinator, "_run_aplay", classmethod(fake))
        import brailce.audio.bluetooth as bt
        monkeypatch.setattr(bt.BluetoothStream, "play", classmethod(
            lambda cls, dev, path, owner="a", timeout=15.0: (made.append(["bluealsa"]), False)[1]))
        monkeypatch.setattr(audio_device, "_playback_cards", lambda: ("1", None))
        monkeypatch.setattr(BluetoothAudio, "_device", "bluealsa:DEV=AA:BB:CC:11:22:33,PROFILE=a2dp")
        assert AudioDeviceCoordinator.play_wav_file(str(wav))
        assert len(made) == 2 and made[1][:2] == ["aplay", "-q"]


# ---------------------------------------------------------------------------
# Backspace answers at once; a stopped sound is not played again; Bluetooth lead-in
# ---------------------------------------------------------------------------

class _FakeProc:
    """An aplay that 'plays' until it is terminated."""

    def __init__(self) -> None:
        import threading
        self._done = threading.Event()
        self.returncode = None
        self.started = threading.Event()

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.started.set()
        if not self._done.wait(timeout if timeout is not None else 5):
            raise audio_device.subprocess.TimeoutExpired("aplay", timeout)
        return self.returncode

    def terminate(self):
        self.returncode = -15
        self._done.set()

    kill = terminate


class TestInterruptAndBluetooth:
    def test_backspace_feedback_stops_what_is_being_said(self) -> None:
        from brailce.tests.test_speech_service import MockEngine
        engine = MockEngine("Piper (Mock)")
        service = SpeechService(character_engine=engine, text_engine=engine)
        service.speak_deleted("A")
        assert engine.stopped

    def test_interrupt_does_not_wait_and_is_not_replayed(self, monkeypatch, tmp_path) -> None:
        import threading
        import time
        wav = tmp_path / "a.wav"
        wav.write_bytes(b"RIFF")
        procs = []

        def popen(cmd, **kwargs):
            procs.append((cmd, _FakeProc()))
            return procs[-1][1]

        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(audio_device.subprocess, "Popen", popen)
        monkeypatch.setattr(audio_device, "_find_bluetooth_audio_device", lambda: None)
        monkeypatch.setattr(audio_device, "_find_usb_audio_device", lambda: None)
        result = []
        player = threading.Thread(
            target=lambda: result.append(AudioDeviceCoordinator.play_wav_file(str(wav), owner="t", timeout=5)))
        player.start()
        for _ in range(100):
            if procs and procs[0][1].started.is_set():
                break
            time.sleep(0.01)
        start = time.monotonic()
        AudioDeviceCoordinator.interrupt_active()
        assert time.monotonic() - start < 1.0  # did not wait for the clip to end
        player.join(2)
        assert result == [False]
        assert len(procs) == 1  # not started again on another output

    def test_stream_plays_clips_and_silence_through_one_aplay(self, monkeypatch, tmp_path) -> None:
        import threading
        import wave
        import brailce.audio.bluetooth as bt
        src = tmp_path / "s.wav"
        with wave.open(str(src), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(22050)
            w.writeframes(b"\x10\x20" * 2205)  # 0.1 s

        class Pipe:
            def __init__(self):
                self.data = bytearray()
            def write(self, b):
                self.data += b
                threading.Event().wait(0.001)
            def fileno(self):
                raise OSError
            def close(self):
                pass
            def read(self):
                return b""

        class Proc:
            def __init__(self):
                self.stdin, self.stderr = Pipe(), Pipe()
            def poll(self):
                return None
            def wait(self, timeout=None):
                return 0
            def terminate(self):
                pass

        opened = []
        monkeypatch.setattr(bt.subprocess, "Popen", lambda *a, **k: opened.append(Proc()) or opened[-1])
        monkeypatch.setattr(bt.BluetoothStream, "START_SILENCE_S", 0.05)
        try:
            assert bt.BluetoothStream.play("bluealsa:X", str(src), "t", 5) is True
            assert bt.BluetoothStream.play("bluealsa:X", str(src), "t", 5) is True
        finally:
            bt.BluetoothStream.close()
        assert len(opened) == 1  # one stream for both sounds
        sent = bytes(opened[0].stdin.data)
        assert sent.startswith(bytes(882 * 4))  # silence first
        # 22050 Hz mono became 44100 Hz stereo: twice the frames, 4 bytes each
        assert sent.count(b"\x10\x20\x10\x20") >= 2 * 4000

    def test_stream_interrupt_returns_none(self, monkeypatch) -> None:
        import threading
        import brailce.audio.bluetooth as bt
        job = bt._Job(b"\0" * 100, "filipino")
        monkeypatch.setattr(bt.BluetoothStream, "_job", job)
        assert bt.BluetoothStream.interrupt("piper") is False
        assert bt.BluetoothStream.interrupt("filipino") is True
        assert job.interrupted and job.done.is_set()

    @pytest.mark.parametrize("info,expected", [
        ("Device AA\n\tName: X\n\tUUID: Audio Sink (0000110b-0000-1000-8000-00805f9b34fb)", True),
        ("Device AA\n\tName: Thing\n\tClass: 0x00240418\n", True),      # headphones
        ("Device AA\n\tName: AirPods Pro\n", True),                     # no services told yet
        ("Device AA\n\tName: Keyboard K380\n\tClass: 0x00000540\n\tIcon: input-keyboard", False),
        ("Device AA\n\tName: Phone\n\tClass: 0x005a020c\n\tIcon: phone", False),
    ])
    def test_which_devices_are_headsets(self, info, expected) -> None:
        assert BluetoothAudio._is_audio(info) is expected

    def test_connected_without_sound_channel_is_reported(self, monkeypatch) -> None:
        import brailce.audio.bluetooth as bt
        calls = []
        monkeypatch.setattr(bt, "_run", lambda cmd, timeout=10.0: calls.append(cmd) or "")
        monkeypatch.setattr(bt.time, "sleep", lambda s: None)
        monkeypatch.setattr(BluetoothAudio, "_wait_for_pcm", classmethod(lambda cls, t: False))
        monkeypatch.setattr(BluetoothAudio, "_info", staticmethod(lambda mac: "Connected: yes"))
        monkeypatch.setattr(BluetoothAudio, "last_problem", "")
        assert BluetoothAudio._link("AA:BB:CC:DD:EE:FF", 1.0) is False
        assert BluetoothAudio.last_problem == "no_sound"
        assert ["bluetoothctl", "disconnect", "AA:BB:CC:DD:EE:FF"] in calls  # tried once more

    def test_volume_changed_on_the_headset_is_reported(self, monkeypatch) -> None:
        import brailce.audio.bluetooth as bt
        text = ("Simple mixer control 'AirPods Pro A2DP',0\n  Capabilities: pvolume pswitch\n"
                "  Front Left: Playback {v} [{p}%] [on]\n  Front Right: Playback {v} [{p}%] [on]\n")
        level = {"p": 100}
        monkeypatch.setattr(bt, "_run", lambda cmd, timeout=10.0: text.format(v=127, p=level["p"]))
        heard = []
        monkeypatch.setattr(BluetoothAudio, "volume_listener", heard.append)
        monkeypatch.setattr(BluetoothAudio, "_volume", None)
        BluetoothAudio._check_volume()      # first reading: the starting point
        BluetoothAudio._check_volume()      # unchanged
        assert heard == []
        level["p"] = 60
        BluetoothAudio._check_volume()
        assert heard == [60]
