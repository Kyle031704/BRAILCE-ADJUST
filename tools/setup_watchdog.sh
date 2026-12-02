#!/bin/bash
# ========================================================
# Brailce: automatic restart when the device hangs (run once on the Pi)
#
#   sudo bash tools/setup_watchdog.sh
#
# 1. brailce.service: when the Brailce program freezes (no screen, no sound, keys do
#    nothing) it stops sending its "I am alive" signal; after 10 s systemd restarts it.
#    The app also restarts itself when a key press gets stuck for 10 s.
# 2. Raspberry Pi hardware watchdog: when the whole Pi freezes (e.g. overheating or
#    low battery voltage), the Pi reboots by itself after 10 s and Brailce starts again.
# Temperature and power state go to /root/.brailce_health.log every minute, to find
# out afterwards what caused a freeze.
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
WatchdogSec=10
NotifyAccess=main
Restart=always
RestartSec=3
CONF

mkdir -p /etc/systemd/system.conf.d
cat > /etc/systemd/system.conf.d/brailce-hw-watchdog.conf <<'CONF'
[Manager]
RuntimeWatchdogSec=10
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
echo "Last hang report (if any): sudo cat /root/.brailce_last_hang"
echo "Temperature / power log:   sudo tail -20 /root/.brailce_health.log"
echo "CPU temperature now: $(vcgencmd measure_temp 2>/dev/null || cat /sys/class/thermal/thermal_zone0/temp)"
