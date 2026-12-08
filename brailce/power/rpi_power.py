"""
Brailce Raspberry Pi Power & Battery Monitor
===============================================

Monitors battery percentage and charging status for Raspberry Pi.
Supports:
- Waveshare UPS HAT / UPS HAT (B) via I2C (INA219 at 0x41, 0x42, 0x40)
- MAX17048 fuel gauge (0x36)
- Linux standard sysfs (/sys/class/power_supply)
- Fallback: 100% (Plugged directly into USB-C power supply)
"""

from __future__ import annotations

import logging
import os
import shutil
import statistics
import subprocess
import threading
import time
from collections import deque
from typing import Deque, Optional

from brailce.power.base import PowerMonitor, PowerStatus

logger = logging.getLogger(__name__)


class PiPowerMonitor(PowerMonitor):
    """
    Hardware battery & power monitor for Raspberry Pi.
    Detects UPS HAT if present; otherwise assumes plugged into 5V power supply (100%).
    """

    # One failed I2C read must not change the number on screen: the last good reading is
    # kept, and only after this many failed reads in a row is "no data" reported.
    MAX_READ_FAILURES = 6
    # Fuel-gauge readings jump (most of all right after the charger is plugged in or
    # removed). The shown percentage is the median of the last few readings and moves at
    # most one point per SLEW_SECONDS_PER_POINT; a real battery charges and drains far
    # slower than that.
    MEDIAN_WINDOW = 5
    SLEW_SECONDS_PER_POINT = 20.0
    # The fuel gauge can hang in the middle of an I2C transfer (seen on the device after
    # an under-voltage): it then answers nothing, not even i2cdetect, and since it runs
    # on the battery a reboot does not reset it. Nine clock pulses and a STOP on the
    # header pins finish the stuck transfer (this brought 0x36 back on the device).
    # Tried at most once per BUS_RECOVERY_INTERVAL_S, only as root with pinctrl.
    BUS_RECOVERY_INTERVAL_S = 60.0
    I2C_SDA_GPIO = 2
    I2C_SCL_GPIO = 3

    def __init__(self) -> None:
        self._bus = None
        self._ups_type: Optional[str] = None
        self._ups_addr: int = 0x41
        self._raw_window: Deque[int] = deque(maxlen=self.MEDIAN_WINDOW)
        self._shown_pct: Optional[int] = None
        self._shown_time: float = 0.0
        self._last_good: Optional[PowerStatus] = None
        self._read_failures: int = 0
        self._last_bus_recovery: Optional[float] = None
        self._recovery_lock = threading.Lock()
        self._init_i2c()

    def _smooth(self, raw_pct: int, now: Optional[float] = None) -> int:
        """Steady percentage for the screen and the announcements (see MEDIAN_WINDOW)."""
        now = time.monotonic() if now is None else now
        self._raw_window.append(int(raw_pct))
        target = int(round(statistics.median(self._raw_window)))
        if self._shown_pct is None:
            self._shown_pct, self._shown_time = target, now
            return target
        steps = int((now - self._shown_time) / self.SLEW_SECONDS_PER_POINT)
        if target == self._shown_pct:
            self._shown_time = now
        elif steps >= 1:
            diff = target - self._shown_pct
            self._shown_pct += max(-steps, min(steps, diff))
            self._shown_time = now
        return self._shown_pct

    def _good(self, status: PowerStatus) -> PowerStatus:
        self._last_good = status
        self._read_failures = 0
        return status

    def _read_failed(self, what: str, exc: Exception) -> PowerStatus:
        """A failed read keeps the last good reading (never a made-up 100%)."""
        self._read_failures += 1
        logger.debug("%s read error (%d in a row): %s", what, self._read_failures, exc)
        if self._last_good is not None and self._read_failures <= self.MAX_READ_FAILURES:
            return self._last_good
        if self._read_failures == self.MAX_READ_FAILURES + 1:
            logger.warning("UPS battery gauge stopped answering (%s).", what)
        if self._read_failures > self.MAX_READ_FAILURES and self._recover_bus():
            self._init_i2c()  # the next poll reads the gauge again if it is back
        return PowerStatus(percentage=None, is_charging=None, is_plugged_in=None,
                           status_text="UPS not answering")

    def _recover_bus(self) -> bool:
        """Free a gauge that hangs the I2C bus: 9 SCL pulses, then STOP, then the pins go
        back to I2C. Returns True when it was tried (rate-limited, root + pinctrl only)."""
        pinctrl = shutil.which("pinctrl")
        geteuid = getattr(os, "geteuid", None)
        if pinctrl is None or geteuid is None or geteuid() != 0:
            return False
        if not self._recovery_lock.acquire(blocking=False):
            return False  # the screen and the battery poller both read the gauge
        try:
            now = time.monotonic()
            if self._last_bus_recovery is not None and                     now - self._last_bus_recovery < self.BUS_RECOVERY_INTERVAL_S:
                return False
            self._last_bus_recovery = now
            self._free_bus(pinctrl)
            return True
        finally:
            self._recovery_lock.release()

    def _free_bus(self, pinctrl: str) -> None:
        if self._bus is not None:
            try:
                self._bus.close()
            except Exception:
                pass
            self._bus = None
        sda, scl = str(self.I2C_SDA_GPIO), str(self.I2C_SCL_GPIO)

        def pin(*args: str) -> None:
            subprocess.run([pinctrl, "set", *args], capture_output=True, timeout=2, check=False)

        logger.warning("UPS battery gauge not answering: freeing the I2C bus (9 clock pulses + STOP).")
        try:
            for _ in range(9):
                pin(scl, "op", "dl")  # pull SCL low
                pin(scl, "ip", "pu")  # let it go high (never driven high: open drain)
            pin(sda, "op", "dl")      # STOP: SDA low -> high while SCL is high
            pin(scl, "ip", "pu")
            pin(sda, "ip", "pu")
        except Exception as exc:
            logger.debug("I2C bus recovery failed: %s", exc)
        finally:
            try:
                pin(sda, "a3", "pu")  # back to SDA1 / SCL1
                pin(scl, "a3", "pu")
            except Exception as exc:
                logger.warning("Could not give GPIO%s/%s back to I2C: %s", sda, scl, exc)

    def _scan_i2c(self) -> bool:
        """Look for a UPS gauge on the open bus. True when one answered."""
        # Try INA219 addresses (0x41 Waveshare default, 0x42, 0x40, 0x43)
        for addr in [0x41, 0x42, 0x40, 0x43]:
            try:
                self._bus.read_byte(addr)
                self._ups_addr = addr
                self._ups_type = "ina219"
                logger.info("Detected UPS HAT (INA219) on I2C address 0x%02X", addr)
                return True
            except Exception:
                pass

        # Try MAX17048 (0x36)
        try:
            self._bus.read_byte(0x36)
            self._ups_addr = 0x36
            self._ups_type = "max17048"
            logger.info("Detected UPS HAT (MAX17048) on I2C address 0x36")
            return True
        except Exception:
            return False

    def _open_bus(self) -> bool:
        if self._bus is not None:  # re-probe: release the previous handle first
            try:
                self._bus.close()
            except Exception:
                pass
            self._bus = None
        try:
            import smbus2
            self._bus = smbus2.SMBus(1)
            return True
        except Exception as exc:
            logger.debug("I2C power scan failed (smbus2 or I2C unavailable): %s", exc)
            return False

    def _init_i2c(self) -> None:
        """Attempt to detect I2C battery management chips (INA219, MAX17048)."""
        if not self._open_bus():
            return
        if self._scan_i2c():
            return
        # Nothing answered: the gauge may be hanging the bus. Free it and look once more.
        if self._recover_bus() and self._open_bus() and self._scan_i2c():
            logger.info("UPS battery gauge is back after freeing the I2C bus.")

    @property
    def driver_name(self) -> str:
        if self._ups_type:
            return f"Raspberry Pi UPS HAT ({self._ups_type.upper()})"
        return "Raspberry Pi USB-C Power (Plugged)"

    def get_status(self) -> PowerStatus:
        """Read current battery/power status."""
        # 1. Read from INA219 UPS HAT
        if self._ups_type == "ina219" and self._bus:
            try:
                raw = self._bus.read_word_data(self._ups_addr, 0x02)
                raw = ((raw << 8) & 0xFF00) | ((raw >> 8) & 0x00FF)
                volts = (raw >> 3) * 0.004
                # Standard dual 18650 in series (8.4V max, 6.4V min) or single cell (4.2V / 3.2V)
                if volts > 5.5:
                    pct = max(0, min(100, int((volts - 6.4) / (8.4 - 6.4) * 100)))
                    charging = volts > 8.2
                else:
                    pct = max(0, min(100, int((volts - 3.2) / (4.2 - 3.2) * 100)))
                    charging = volts > 4.15
                pct = self._smooth(pct)
                return self._good(PowerStatus(
                    percentage=pct,
                    is_charging=charging,
                    is_plugged_in=charging or pct >= 95,
                    status_text=f"UPS: {pct}% ({volts:.2f}V)",
                ))
            except Exception as e:
                return self._read_failed("INA219", e)

        # 1b. Read from MAX17040 / MAX17048 fuel gauge (Geekworm X1203 UPS at 0x36)
        if self._ups_type == "max17048" and self._bus:
            try:
                v_raw = self._bus.read_word_data(self._ups_addr, 0x02)
                v_swap = ((v_raw << 8) & 0xFF00) | ((v_raw >> 8) & 0x00FF)
                volts = v_swap * 1.25 / 1000.0 / 16.0

                soc_raw = self._bus.read_word_data(self._ups_addr, 0x04)
                soc_swap = ((soc_raw << 8) & 0xFF00) | ((soc_raw >> 8) & 0x00FF)
                raw_pct = soc_swap / 256.0
                if not (0.0 <= raw_pct <= 130.0) or not (2.0 <= volts <= 5.0):
                    # 0xFFFF-style garbage from a disturbed I2C transfer, not a reading
                    raise ValueError(f"implausible gauge reading: {raw_pct:.1f}% {volts:.2f}V")
                pct = self._smooth(max(0, min(100, int(round(raw_pct)))))

                # Geekworm X1203 Power Loss Detection (PLD) on GPIO 6 (1=AC present, 0=battery)
                plugged = False
                try:
                    import lgpio
                    for chip in (0, 4):
                        try:
                            h = lgpio.gpiochip_open(chip)
                            try:
                                val = lgpio.gpio_read(h, 6)
                                plugged = bool(val == 1)
                                break
                            finally:
                                lgpio.gpiochip_close(h)
                        except Exception:
                            continue
                except Exception:
                    pass

                charging = plugged and pct < 99
                return self._good(PowerStatus(
                    percentage=pct,
                    is_charging=charging,
                    is_plugged_in=plugged,
                    status_text=f"UPS X1203: {pct}% ({volts:.2f}V)",
                ))
            except Exception as e:
                return self._read_failed("MAX17040/17048", e)

        # 2. Read from Linux power_supply sysfs if present
        import os
        try:
            if os.path.exists("/sys/class/power_supply"):
                supplies = os.listdir("/sys/class/power_supply")
                for sup in supplies:
                    cap_file = f"/sys/class/power_supply/{sup}/capacity"
                    stat_file = f"/sys/class/power_supply/{sup}/status"
                    if os.path.exists(cap_file):
                        with open(cap_file, "r") as f:
                            cap = int(f.read().strip())
                        charging = False
                        if os.path.exists(stat_file):
                            with open(stat_file, "r") as f:
                                charging = "charging" in f.read().lower()
                        return PowerStatus(
                            percentage=cap,
                            is_charging=charging,
                            is_plugged_in=True,
                            status_text=f"Battery: {cap}%",
                        )
        except Exception:
            pass

        # 3. Default: Connected directly to AC/USB-C Power Supply
        return PowerStatus(
            percentage=100,
            is_charging=False,
            is_plugged_in=True,
            status_text="Plugged (100%)",
        )
