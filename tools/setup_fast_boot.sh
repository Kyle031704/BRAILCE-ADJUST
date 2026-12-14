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
# 3. Turns off other start-up jobs that are not used (cloud-init, the key daemon) and
#    the splash screen / start-up text.
# Nothing is removed from the system. It can be run again safely.
#
# Undo: sudo systemctl enable NetworkManager-wait-online.service apt-daily.timer \
#            apt-daily-upgrade.timer man-db.timer ModemManager.service
#       sudo cp /boot/firmware/cmdline.txt.brailce-bak /boot/firmware/cmdline.txt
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

# 3. Other start-up jobs the device does not need (each only if it is installed)
for unit in cloud-init.service cloud-init-local.service cloud-config.service cloud-final.service \
            cloud-init-main.service cloud-init-network.service \
            e2scrub_reap.service \
            rpi-eeprom-update.service triggerhappy.service triggerhappy.socket \
            nfs-blkmap.service rpcbind.service rpcbind.socket; do
    if systemctl list-unit-files "$unit" 2>/dev/null | grep -q "$unit"; then
        systemctl disable --now "$unit" >/dev/null 2>&1 || true
        echo "off: $unit"
    fi
done
[ -d /etc/cloud ] && touch /etc/cloud/cloud-init.disabled

# 4. Boot settings: no rainbow screen, no 1-second wait, no start-up text or logo
CONFIG_TXT=/boot/firmware/config.txt
[ -f "$CONFIG_TXT" ] || CONFIG_TXT=/boot/config.txt
if [ -f "$CONFIG_TXT" ]; then
    sed -i '/^# >>> brailce fast boot/,/^# <<< brailce fast boot/d' "$CONFIG_TXT"
    cat >> "$CONFIG_TXT" <<'CONF'
# >>> brailce fast boot
[all]
disable_splash=1
boot_delay=0
# <<< brailce fast boot
CONF
    echo "config.txt: no splash screen, no boot delay"
fi
CMDLINE=/boot/firmware/cmdline.txt
[ -f "$CMDLINE" ] || CMDLINE=/boot/cmdline.txt
if [ -f "$CMDLINE" ]; then
    [ -f "${CMDLINE}.brailce-bak" ] || cp "$CMDLINE" "${CMDLINE}.brailce-bak"
    # cmdline.txt is ONE line: take the logo / splash words out, add "quiet" once
    LINE="$(head -n 1 "$CMDLINE" | sed -E 's/(^| )(splash|plymouth\.ignore-serial-consoles|quiet|loglevel=[0-9]+|logo\.nologo)( |$)/ /g; s/(^| )(splash|plymouth\.ignore-serial-consoles|quiet|loglevel=[0-9]+|logo\.nologo)( |$)/ /g; s/  +/ /g; s/ +$//')"
    if [ -n "$LINE" ]; then
        echo "$LINE quiet loglevel=3 logo.nologo" > "$CMDLINE"
        echo "cmdline.txt: quiet start-up (backup: ${CMDLINE}.brailce-bak)"
    fi
fi
systemctl disable --now plymouth-start.service >/dev/null 2>&1 || true

systemctl daemon-reload

echo ""
echo "The desktop is the slowest part of the start-up. To start without it (also saves"
echo "battery):  sudo bash tools/setup_power_save.sh"
echo ""
echo "Done. Restart the device (sudo reboot), then check:"
echo "  systemd-analyze                     # total start-up time"
echo "  systemd-analyze blame | head -15    # slowest start-up jobs"
echo "  sudo journalctl -b -u brailce.service | grep -E 'ready in|Camera ready'"
