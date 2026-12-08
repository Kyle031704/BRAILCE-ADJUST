"""
Brailce Auto Power Monitor
=============================

Automatic power driver selection:
    - "sysfs" real battery driver when a real capacity source exists
      (any /sys/class/power_supply/*/capacity), else
    - the existing simulated behavior (SimulatedPowerMonitor).

NOTE: if the device's battery HAT does not expose /sys/class/power_supply
(many I2C-only UPS HATs, e.g. INA219-based boards, do not), auto falls
back to simulated and a HAT-specific driver may be needed.
"""

from __future__ import annotations

import time
from typing import Optional

from brailce.power.base import PowerMonitor, PowerStatus
from brailce.power.rpi_power import PiPowerMonitor
from brailce.power.simulated import SimulatedPowerMonitor
from brailce.power.sysfs import SysfsPowerMonitor


class AutoPowerMonitor(PowerMonitor):
    """
    Chooses sysfs when a real capacity source exists, then an I2C UPS HAT
    (such as Geekworm X1203 MAX17040 at 0x36 or INA219), otherwise the
    existing simulated monitor.
    """

    REPROBE_SECONDS = 15.0

    def __init__(self, base_path: Optional[str] = None) -> None:
        self._sysfs = SysfsPowerMonitor(base_path)
        self._rpi = PiPowerMonitor()
        self._simulated = SimulatedPowerMonitor()
        self._active: Optional[str] = None
        self._last_probe = time.monotonic()

    @property
    def driver_name(self) -> str:
        active = self._active or "probing"
        return f"Auto Power Monitor ({active})"

    def _resolve(self) -> PowerMonitor:
        if getattr(self._rpi, "_ups_type", None) is not None:
            # The UPS HAT is the device's battery. It goes first: other things can show up
            # in sysfs with a "capacity" of their own (a wireless keyboard, a headset).
            self._active = self._rpi._ups_type
            return self._rpi
        if self._sysfs.has_capacity_source():
            self._active = "sysfs"
            return self._sysfs
        if getattr(self._rpi, "_ups_type", None) is None:
            # The UPS HAT was not answering (loose contact, battery reseated, slow
            # start-up): look for it again now and then, so the percentage comes back
            # without restarting Brailce.
            now = time.monotonic()
            if now - self._last_probe >= self.REPROBE_SECONDS:
                self._last_probe = now
                try:
                    self._rpi._init_i2c()
                except Exception:
                    pass
        if getattr(self._rpi, "_ups_type", None) is not None:
            self._active = self._rpi._ups_type
            return self._rpi
        self._active = "simulated"
        return self._simulated

    def get_status(self) -> PowerStatus:
        return self._resolve().get_status()
