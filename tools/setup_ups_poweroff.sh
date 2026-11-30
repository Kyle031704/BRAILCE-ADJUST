#!/usr/bin/env bash
# Geekworm UPS X1203: make the UPS turn OFF completely after a safe shutdown
# (Backspace + Enter / Ctrl+P -> systemctl poweroff).
# Sets POWER_OFF_ON_HALT=1 in the Pi 5 bootloader EEPROM so the Pi fully
# powers down on halt; the X1203 then sees no load and switches off.
#
#   bash tools/setup_ups_poweroff.sh      (then: sudo reboot)
set -euo pipefail

if ! command -v rpi-eeprom-config >/dev/null 2>&1; then
    echo "rpi-eeprom-config not found (install: sudo apt install rpi-eeprom)"; exit 1
fi

cur="$(mktemp)"; new="$(mktemp)"
trap 'rm -f "$cur" "$new"' EXIT
sudo rpi-eeprom-config > "$cur"

if grep -q '^POWER_OFF_ON_HALT=1' "$cur"; then
    echo "OK: POWER_OFF_ON_HALT=1 is already set. Nothing to change."
    exit 0
fi

grep -v '^POWER_OFF_ON_HALT=' "$cur" > "$new" || true
echo "POWER_OFF_ON_HALT=1" >> "$new"
echo "New bootloader config:"; cat "$new"
sudo rpi-eeprom-config --apply "$new"
echo
echo "DONE. Run: sudo reboot   (the setting takes effect after one reboot)"
