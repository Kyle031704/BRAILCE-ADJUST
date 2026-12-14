#!/bin/bash
# ========================================================
# Brailce: longer battery life and a faster start (run once on the Pi)
#
#   sudo bash tools/setup_power_save.sh
#
# Brailce draws its own screen and plays its own sound, so it does not need the
# Raspberry Pi desktop. This script:
# 1. starts the Pi without the desktop (less work for the processor and memory, a
#    shorter start-up, and the desktop sound server can no longer take a Bluetooth
#    headset). PuTTY / SSH keeps working;
# 2. turns off background services the device does not use (printing, modem);
# 3. lets the Wi-Fi chip sleep between uses.
# Nothing is removed from the system.
#
# Undo: sudo bash tools/setup_power_save.sh --undo
# ========================================================
set -e

if [ "$(id -u)" -ne 0 ]; then
    echo "Patakbuhin gamit ang sudo: sudo bash tools/setup_power_save.sh"
    exit 1
fi

SERVICES="cups.service cups-browsed.service cups.socket cups.path ModemManager.service"
NM_CONF=/etc/NetworkManager/conf.d/brailce-wifi-powersave.conf
STATE=/etc/brailce-power-save.state

if [ "$1" = "--undo" ]; then
    if [ -f "$STATE" ]; then
        systemctl set-default "$(cat "$STATE")" >/dev/null 2>&1 || true
        rm -f "$STATE"
    fi
    for unit in $SERVICES; do
        if systemctl list-unit-files "$unit" 2>/dev/null | grep -q "$unit"; then
            systemctl enable "$unit" >/dev/null 2>&1 || true
        fi
    done
    rm -f "$NM_CONF"
    echo "Power saving removed. Starts with: $(systemctl get-default). Restart: sudo reboot"
    exit 0
fi

echo "== Before =="
echo "Starts with: $(systemctl get-default)"
vcgencmd measure_temp 2>/dev/null || true
vcgencmd pmic_read_adc 2>/dev/null | grep -E 'VDD_CORE_[AV]|EXT5V_V' || true

# 1. No desktop
CURRENT="$(systemctl get-default)"
if [ "$CURRENT" != "multi-user.target" ]; then
    [ -f "$STATE" ] || echo "$CURRENT" > "$STATE"
    systemctl set-default multi-user.target >/dev/null
    echo "Desktop: off at start-up (was $CURRENT)."
else
    echo "Desktop: already off."
fi

# 2. Unused services
for unit in $SERVICES; do
    if systemctl list-unit-files "$unit" 2>/dev/null | grep -q "$unit"; then
        systemctl disable --now "$unit" >/dev/null 2>&1 || true
        echo "off: $unit"
    fi
done

# 3. Wi-Fi power saving (3 = on)
if [ -d /etc/NetworkManager/conf.d ]; then
    cat > "$NM_CONF" <<'CONF'
[connection]
wifi.powersave = 3
CONF
    echo "Wi-Fi: power saving on."
fi
iw dev wlan0 set power_save on 2>/dev/null || true

echo ""
echo "Done. Restart the device:  sudo reboot"
echo "Afterwards, to see what the Pi is using:"
echo "  vcgencmd pmic_read_adc | grep -E 'VDD_CORE|EXT5V'"
echo "  top -b -n 1 | head -15"
