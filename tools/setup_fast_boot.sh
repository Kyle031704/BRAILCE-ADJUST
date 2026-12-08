#!/bin/bash
# ========================================================
# Brailce: faster start-up (run once on the Pi)
#
#   sudo bash tools/setup_fast_boot.sh
#
# 1. brailce.service no longer waits for the network or for Ollama before it starts
#    (the AI answers still work: Ollama is only needed once a question is asked).
# 2. Turns off start-up jobs the device does not need: waiting for a network
#    connection, the daily package-update timers, the modem manager.
# Nothing is removed from the system.
#
# Undo: sudo systemctl enable NetworkManager-wait-online.service apt-daily.timer \
#            apt-daily-upgrade.timer man-db.timer ModemManager.service
#       bash tools/setup_autostart.sh
# ========================================================
set -e

if [ "$(id -u)" -ne 0 ]; then
    echo "Patakbuhin gamit ang sudo: sudo bash tools/setup_fast_boot.sh"
    exit 1
fi

echo "== Start-up time before =="
systemd-analyze 2>/dev/null || true

UNIT=/etc/systemd/system/brailce.service
if [ -f "$UNIT" ]; then
    cp "$UNIT" "${UNIT}.bak"
    # Start as soon as the disks and the sound card are there
    sed -i -E 's/^After=network\.target.*$/After=local-fs.target sound.target/' "$UNIT"
    sed -i -E '/^After=ollama\.service$/d' "$UNIT"
    echo "brailce.service: no longer waits for the network / Ollama (backup: ${UNIT}.bak)"
else
    echo "brailce.service not found - run: bash tools/setup_autostart.sh"
fi

for unit in NetworkManager-wait-online.service systemd-networkd-wait-online.service \
            apt-daily.timer apt-daily-upgrade.timer man-db.timer ModemManager.service; do
    if systemctl list-unit-files "$unit" 2>/dev/null | grep -q "$unit"; then
        systemctl disable --now "$unit" >/dev/null 2>&1 || true
        echo "off: $unit"
    fi
done

systemctl daemon-reload

echo ""
echo "Done. Restart the device (sudo reboot), then check:"
echo "  systemd-analyze                     # total start-up time"
echo "  systemd-analyze blame | head -15    # slowest start-up jobs"
echo "  sudo journalctl -b -u brailce.service | grep -E 'ready in|Camera ready'"
