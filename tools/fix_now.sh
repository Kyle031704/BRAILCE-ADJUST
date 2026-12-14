#!/bin/bash
# ========================================================
# Brailce: apply the December fixes in one go (run on the Pi, no internet needed)
#
#   sudo bash tools/fix_now.sh            (the device restarts at the end)
#   sudo bash tools/fix_now.sh --no-reboot
#
# 1. Bluetooth: bluez-alsa without keep-alive (with it AirPods stay silent when the
#    sound channel is opened again).
# 2. Automatic restart: Brailce is restarted when it freezes, and the whole Pi
#    restarts by itself when it freezes (hardware watchdog).
# 3. Start-up: brailce.service does not wait for the network or Ollama; start-up
#    jobs that are not used are off.
# 4. Writes a start-up report to ~/brailce_boot_report.txt.
# ========================================================

if [ "$(id -u)" -ne 0 ]; then
    echo "Patakbuhin gamit ang sudo: sudo bash tools/fix_now.sh"
    exit 1
fi
HOME_DIR="$(getent passwd "${SUDO_USER:-root}" | cut -d: -f6)"
REPORT="${HOME_DIR:-/root}/brailce_boot_report.txt"

echo "== 1. Bluetooth =="
SVC=""
for name in bluealsa bluealsad bluez-alsa; do
    if systemctl list-unit-files "${name}.service" 2>/dev/null | grep -q "${name}.service"; then SVC="$name"; break; fi
done
BIN="$(command -v bluealsad || command -v bluealsa || true)"
if [ -n "$SVC" ] && [ -n "$BIN" ]; then
    mkdir -p "/etc/systemd/system/${SVC}.service.d"
    cat > "/etc/systemd/system/${SVC}.service.d/brailce.conf" <<CONF
[Service]
ExecStart=
ExecStart=${BIN} -S -p a2dp-source
CONF
    echo "bluez-alsa: keep-alive off."
else
    echo "bluez-alsa is not installed (run tools/setup_bluetooth_audio.sh with internet)."
fi

echo "== 2. Automatic restart =="
mkdir -p /etc/systemd/system/brailce.service.d /etc/systemd/system.conf.d
cat > /etc/systemd/system/brailce.service.d/watchdog.conf <<'CONF'
[Service]
WatchdogSec=10
NotifyAccess=main
Restart=always
RestartSec=3
CONF
cat > /etc/systemd/system.conf.d/brailce-hw-watchdog.conf <<'CONF'
[Manager]
RuntimeWatchdogSec=10
RebootWatchdogSec=2min
CONF
echo "Brailce and the whole Pi restart by themselves after a freeze."

echo "== 3. Start-up =="
UNIT=/etc/systemd/system/brailce.service
if [ -f "$UNIT" ]; then
    sed -i -E 's/^After=network\.target.*$/After=local-fs.target sound.target/' "$UNIT"
    sed -i -E '/^After=ollama\.service$/d' "$UNIT"
fi
for unit in NetworkManager-wait-online.service systemd-networkd-wait-online.service \
            apt-daily.timer apt-daily-upgrade.timer man-db.timer ModemManager.service \
            cups.service cups-browsed.service cups.socket cups.path \
            cloud-init.service cloud-init-local.service cloud-config.service cloud-final.service \
            cloud-init-main.service cloud-init-network.service \
            e2scrub_reap.service rpi-eeprom-update.service triggerhappy.service triggerhappy.socket; do
    if systemctl list-unit-files "$unit" 2>/dev/null | grep -q "$unit"; then
        systemctl disable "$unit" >/dev/null 2>&1 && echo "off: $unit"
    fi
done
[ -d /etc/cloud ] && touch /etc/cloud/cloud-init.disabled
if [ "$(systemctl get-default)" != "multi-user.target" ]; then
    [ -f /etc/brailce-power-save.state ] || systemctl get-default > /etc/brailce-power-save.state
    systemctl set-default multi-user.target >/dev/null
    echo "Desktop: off at start-up."
fi
systemctl daemon-reload

echo "== 4. Start-up report =="
{
    date
    echo "--- systemd-analyze"; systemd-analyze 2>&1
    echo "--- slowest jobs"; systemd-analyze blame 2>&1 | head -25
    echo "--- chain to Brailce"; systemd-analyze critical-chain brailce.service 2>&1 | head -20
    echo "--- Brailce start"; journalctl -b -u brailce.service --no-pager 2>/dev/null | grep -E "Started|setup starting|ready in|Camera ready|Hang watchdog on|Loudness cache" | head -12
    echo "--- temperature / power"; vcgencmd measure_temp 2>&1; vcgencmd get_throttled 2>&1
} > "$REPORT" 2>&1
chown "${SUDO_USER:-root}" "$REPORT" 2>/dev/null
echo "Saved: $REPORT"

echo ""
if [ "$1" = "--no-reboot" ]; then
    echo "Done. Restart the device: sudo reboot"
else
    echo "Done. The device restarts in 5 seconds..."
    sleep 5
    systemctl reboot
fi
