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
# It also (each with a backup / easy undo):
#   - stops the desktop sound server (PipeWire / WirePlumber) from taking the headset
#     for itself. That is the usual reason for "the headset says connected but there
#     is no sound": the headset can only be used by one of the two;
#   - sets the Pi's Bluetooth to classic mode (ControllerMode = bredr), which AirPods
#     and some other earbuds need to pair and connect properly.
#
# Check afterwards / when there is no sound:  sudo bash tools/bluetooth_check.sh
#
# Undo: sudo apt-get remove bluez-alsa-utils
#       sudo rm -f /etc/wireplumber/bluetooth.lua.d/51-brailce-no-bluetooth.lua \
#                  /etc/wireplumber/wireplumber.conf.d/51-brailce-no-bluetooth.conf
#       sudo cp /etc/bluetooth/main.conf.brailce-bak /etc/bluetooth/main.conf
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

# Only the "send sound to a headset" role, and NO keep-alive: with keep-alive AirPods
# stay silent when the sound channel is opened again (found on the device). Brailce
# keeps one sound stream open by itself instead.
DROPIN_DIR="/etc/systemd/system/${SVC}.service.d"
DROPIN="${DROPIN_DIR}/brailce.conf"
rm -f "$DROPIN"
if [ -n "$BIN" ]; then
    mkdir -p "$DROPIN_DIR"
    cat > "$DROPIN" <<CONF
[Service]
ExecStart=
ExecStart=${BIN} -S -p a2dp-source
CONF
fi
systemctl daemon-reload
systemctl enable "$SVC"
systemctl restart "$SVC"
sleep 2
if ! systemctl is-active --quiet "$SVC"; then
    echo "The Brailce settings were not accepted; using the default settings."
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
if pgrep -x pulseaudio >/dev/null 2>&1; then
    echo ""
    echo "NOTE: PulseAudio is running and can take the headset for itself. If the headset"
    echo "connects but there is no sound, set the Pi to start without the desktop:"
    echo "  sudo bash tools/setup_power_save.sh"
fi
echo ""
echo "If a headset that was paired before still does not connect, remove it and pair again:"
echo "  bluetoothctl devices Paired          # shows  Device XX:XX:XX:XX:XX:XX name"
echo "  bluetoothctl remove XX:XX:XX:XX:XX:XX"
echo ""
echo "Now restart the device:  sudo reboot"
echo "Then put the headset in pairing mode, type BT and press Enter in Free Input Mode."
echo "No sound?  sudo bash tools/bluetooth_check.sh   and send the whole output."
