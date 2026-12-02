#!/bin/bash
# ========================================================
# Brailce: automatic restart when the device hangs (run once on the Pi)
#
#   sudo bash tools/setup_watchdog.sh
#
# 1. brailce.service: systemd restarts Brailce if it stops sending its "I am alive"
#    signal for 30 s (a fully frozen program). The app itself already restarts after
#    10 s when a key press gets stuck (brailce/core/watchdog.py).
# 2. Raspberry Pi hardware watchdog: if the whole Pi freezes (e.g. overheating), the
#    Pi reboots by itself after 15 s and Brailce starts again.
#
# Undo: sudo rm /etc/systemd/system/brailce.service.d/watchdog.conf \
#            /etc/systemd/system.conf.d/brailce-hw-watchdog.conf && sudo systemctl daemon-reload
# ========================================================
set -e

if [ "$(id -u)" -ne 0 ]; then
    echo "Patakbuhin gamit ang sudo: sudo bash tools/setup_watchdog.sh"
    exit 1
fi

mkdir -p /etc/systemd/system/brailce.service.d
cat > /etc/systemd/system/brailce.service.d/watchdog.conf <<'CONF'
[Service]
WatchdogSec=30
NotifyAccess=main
Restart=always
RestartSec=3
CONF

mkdir -p /etc/systemd/system.conf.d
cat > /etc/systemd/system.conf.d/brailce-hw-watchdog.conf <<'CONF'
[Manager]
RuntimeWatchdogSec=15
RebootWatchdogSec=2min
CONF

systemctl daemon-reload
systemctl daemon-reexec
systemctl restart brailce.service

echo ""
echo "Watchdog on:"
systemctl show brailce.service -p WatchdogUSec -p Restart
systemctl show -p RuntimeWatchdogUSec
echo ""
echo "Last hang report (if any): ~/.brailce_last_hang  (root: /root/.brailce_last_hang)"
echo "CPU temperature now: $(vcgencmd measure_temp 2>/dev/null || cat /sys/class/thermal/thermal_zone0/temp)"
