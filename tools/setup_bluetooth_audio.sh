#!/bin/bash
# ========================================================
# Brailce: Bluetooth headphones / earbuds / speaker (run once on the Pi, needs internet)
#
#   sudo bash tools/setup_bluetooth_audio.sh
#
# Installs bluez-alsa, which lets Brailce (it plays sound with "aplay") send its voice
# to a Bluetooth headset. Afterwards, on the device:
#   - type  BT  then Enter in Free Input Mode: the headset that is in pairing mode is
#     paired and connected (a headset paired before reconnects by itself when it is
#     switched on);
#   - type  BTOFF  then Enter: back to the speaker.
# When no headset is connected the sound comes from the USB audio device or the speaker
# as before.
#
# Undo: sudo apt-get remove bluez-alsa-utils
# ========================================================
set -e

if [ "$(id -u)" -ne 0 ]; then
    echo "Patakbuhin gamit ang sudo: sudo bash tools/setup_bluetooth_audio.sh"
    exit 1
fi

echo "== Installing Bluetooth audio (bluez-alsa) =="
apt-get update
apt-get install -y bluez rfkill || apt-get install -y bluez
apt-get install -y bluez-alsa-utils || apt-get install -y bluealsa

rfkill unblock bluetooth || true
systemctl enable --now bluetooth

# The daemon is "bluealsa" (Bookworm) or "bluealsad" (newer releases)
SVC=""
for name in bluealsa bluealsad bluez-alsa; do
    if systemctl list-unit-files "${name}.service" 2>/dev/null | grep -q "${name}.service"; then
        SVC="$name"
        break
    fi
done
if [ -z "$SVC" ]; then
    echo "ERROR: the bluealsa service was not installed. Send this whole output."
    exit 1
fi
BIN="$(command -v bluealsad || command -v bluealsa || true)"

# Keep the Bluetooth link open between sounds. Brailce plays many short recordings
# (one per letter); without this the headset re-opens the link for each one and the
# start of every letter is cut off.
DROPIN_DIR="/etc/systemd/system/${SVC}.service.d"
DROPIN="${DROPIN_DIR}/brailce.conf"
rm -f "$DROPIN"
if [ -n "$BIN" ] && "$BIN" --help 2>&1 | grep -q -- "--keep-alive"; then
    mkdir -p "$DROPIN_DIR"
    cat > "$DROPIN" <<CONF
[Service]
ExecStart=
ExecStart=${BIN} -S -p a2dp-source --keep-alive=20
CONF
fi
systemctl daemon-reload
systemctl enable "$SVC"
systemctl restart "$SVC"
sleep 2
if ! systemctl is-active --quiet "$SVC"; then
    echo "The keep-alive setting was not accepted; using the default settings."
    rm -f "$DROPIN"
    systemctl daemon-reload
    systemctl restart "$SVC"
    sleep 2
fi

bluetoothctl power on || true

echo ""
echo "== Result =="
systemctl is-active "$SVC" && echo "Bluetooth audio service: OK ($SVC)"
bluetoothctl show | grep -E "Powered|Name" || true
if pgrep -x wireplumber >/dev/null 2>&1 || pgrep -x pulseaudio >/dev/null 2>&1; then
    echo ""
    echo "NOTE: the desktop sound server (PipeWire / PulseAudio) is also running and can"
    echo "take the headset for itself. If the headset connects but Brailce still plays on"
    echo "the speaker, set the Pi to start without the desktop:"
    echo "  sudo raspi-config  ->  System Options  ->  Boot / Auto Login  ->  Console"
fi
echo ""
echo "Now restart Brailce:  sudo systemctl restart brailce.service"
echo "Then put the headset in pairing mode, type BT and press Enter in Free Input Mode."
