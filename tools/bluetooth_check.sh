#!/bin/bash
# ========================================================
# Brailce: Bluetooth headset check (run on the Pi, headset switched on and connected)
#
#   sudo bash tools/bluetooth_check.sh
#
# Shows everything Bluetooth sound depends on and plays a 3-second test tone straight
# to the headset. Changes nothing. When the headset gives no sound, send the whole
# output.
# ========================================================

if [ "$(id -u)" -ne 0 ]; then
    echo "Patakbuhin gamit ang sudo: sudo bash tools/bluetooth_check.sh"
    exit 1
fi

echo "== 1. Programs =="
for prog in bluetoothctl bluealsa-aplay aplay amixer; do
    if command -v "$prog" >/dev/null 2>&1; then echo "ok       $prog"; else echo "MISSING  $prog   <-- run: sudo bash tools/setup_bluetooth_audio.sh"; fi
done
dpkg -l 2>/dev/null | grep -E 'bluez-alsa|bluealsa|^ii  bluez ' | awk '{print "         " $2 " " $3}'

echo ""
echo "== 2. Services =="
for svc in bluetooth bluealsa bluealsad brailce; do
    if systemctl list-unit-files "${svc}.service" 2>/dev/null | grep -q "${svc}.service"; then
        echo "$svc: $(systemctl is-active "$svc")"
    fi
done
pgrep -a bluealsa 2>/dev/null | sed 's/^/  running: /'
echo "Starts with: $(systemctl get-default 2>/dev/null)   (graphical.target = desktop)"
for other in wireplumber pipewire pulseaudio; do
    pgrep -x "$other" >/dev/null 2>&1 && echo "Desktop sound server running: $other"
done
ls /etc/wireplumber/bluetooth.lua.d/51-brailce-no-bluetooth.lua >/dev/null 2>&1 \
    && echo "Desktop sound server is told to leave Bluetooth alone: yes" \
    || echo "Desktop sound server is told to leave Bluetooth alone: NO  <-- run setup_bluetooth_audio.sh again"
echo "Bluetooth mode: $(grep -E '^ControllerMode' /etc/bluetooth/main.conf 2>/dev/null || echo 'default (dual)')"

echo ""
echo "== 3. Bluetooth adapter =="
rfkill list bluetooth 2>/dev/null
bluetoothctl show 2>/dev/null | grep -E 'Controller|Powered|Pairable|Discovering'

echo ""
echo "== 4. Headsets the Pi knows =="
MACS="$( (bluetoothctl devices Paired 2>/dev/null; bluetoothctl paired-devices 2>/dev/null) | awk '/^Device/ {print $2}' | sort -u)"
if [ -z "$MACS" ]; then
    echo "None paired yet. Put the headset in pairing mode, type BT + Enter in Free Input Mode."
fi
for mac in $MACS; do
    bluetoothctl info "$mac" 2>/dev/null | grep -E 'Device|Name|Class|Icon|Paired|Trusted|Connected|Audio Sink|Handsfree|Advanced Audio'
    echo "--"
done

echo ""
echo "== 5. Sound channels to a headset (bluez-alsa) =="
LIST="$(bluealsa-aplay -L 2>&1)"
echo "${LIST:-(none)}"
PCMS="$(echo "$LIST" | grep -oiE '^bluealsa:[^ ]*DEV=([0-9A-F:]{17})[^ ]*PROFILE=a2dp' | grep -oiE '([0-9A-F]{2}:){5}[0-9A-F]{2}' | sort -u)"
echo ""
echo "Headset volume in bluez-alsa:"
amixer -D bluealsa scontents 2>&1 | grep -E "Simple mixer|Playback.*\[" | sed 's/^/  /'

echo ""
echo "== 6. Test tone =="
if [ -z "$PCMS" ]; then
    echo "NO SOUND CHANNEL: the headset is not connected for music (A2DP) through bluez-alsa."
    echo "  - Is it switched on, in your ears, and shown as 'Connected: yes' above?"
    echo "  - If it is connected but nothing is listed in part 5, something else has the"
    echo "    headset. Run: sudo bash tools/setup_bluetooth_audio.sh   then   sudo reboot"
    echo "  - AirPods: remove them (bluetoothctl remove <address>) and pair again with BT + Enter."
else
    TONE=/tmp/brailce_bt_tone.wav
    python3 - "$TONE" <<'PY'
import math, struct, sys, wave
rate = 44100
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(rate)
    frames = bytearray()
    for i in range(rate * 4):
        v = 0 if i < rate else int(9000 * math.sin(2 * math.pi * 660 * i / rate))  # 1 s silence, 3 s tone
        frames += struct.pack("<hh", v, v)
    w.writeframes(bytes(frames))
PY
    # Brailce keeps the headset's sound channel open, so it is stopped for the tone
    WAS_RUNNING=0
    if systemctl is-active --quiet brailce; then
        WAS_RUNNING=1
        echo "(Brailce is stopped for the test and started again afterwards.)"
        systemctl stop brailce
        sleep 2
    fi
    for mac in $PCMS; do
        echo "Playing a 3-second tone to $mac ..."
        if aplay -D "bluealsa:DEV=${mac},PROFILE=a2dp" "$TONE"; then
            echo "  aplay: finished without error. Did you HEAR the tone in the headset?"
            echo "    yes -> Bluetooth sound works; update Brailce (git pull) and restart it."
            echo "    no  -> the volume in part 5 or the headset itself; send this output."
        else
            echo "  aplay: FAILED (the error is above). Send this output."
        fi
    done
    rm -f "$TONE"
    [ "$WAS_RUNNING" = 1 ] && systemctl start brailce
fi

echo ""
echo "== 7. What Brailce logged about Bluetooth (this start) =="
journalctl -b -u brailce.service --no-pager 2>/dev/null | grep -i bluetooth | tail -15
echo ""
echo "== 8. bluez-alsa / bluetooth messages =="
journalctl -b --no-pager 2>/dev/null | grep -iE 'bluealsa|bluetoothd' | tail -15
