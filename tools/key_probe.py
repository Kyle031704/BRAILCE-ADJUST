#!/usr/bin/env python3
"""
Show what every key of the keypad sends to the Pi.

Used to find out what the Fn key (and Fn together with "+", "-", Enter) really sends,
so it can be set in brailce/config/config.json:

    "input": { "fn_key": "KEY_...", "key_map": { "KEY_...": "repeat" } }

Brailce must be stopped first, because it takes the keypad for itself:

    sudo systemctl stop brailce.service
    sudo ~/venv/bin/python3 tools/key_probe.py
    sudo systemctl start brailce.service

Press the keys one at a time, then Fn alone, then Fn + "+", Fn + "-", Fn + Enter.
It stops by itself after 60 seconds (or Ctrl+C). A key that prints nothing sends
nothing to the Pi (it only changes what the other keys send).
"""

from __future__ import annotations

import select
import sys
import time


def main() -> int:
    try:
        import evdev
    except ImportError:
        print("python-evdev is missing: run this with the Brailce venv python (~/venv/bin/python3).")
        return 1

    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
    devices = []
    for path in evdev.list_devices():
        try:
            dev = evdev.InputDevice(path)
        except OSError as exc:
            print(f"cannot open {path}: {exc} (run with sudo)")
            continue
        if evdev.ecodes.EV_KEY in dev.capabilities():
            devices.append(dev)
            print(f"listening: {dev.path}  {dev.name}")
    if not devices:
        print("No keyboard device found.")
        return 1

    print(f"\nPress keys now ({seconds:.0f} s)...\n")
    by_fd = {d.fd: d for d in devices}
    end = time.monotonic() + seconds
    count = 0
    try:
        while time.monotonic() < end:
            readable, _, _ = select.select(list(by_fd), [], [], 0.5)
            for fd in readable:
                for event in by_fd[fd].read():
                    if event.type != evdev.ecodes.EV_KEY:
                        continue
                    name = evdev.ecodes.KEY.get(event.code) or evdev.ecodes.BTN.get(event.code) or "?"
                    if isinstance(name, (list, tuple)):
                        name = "/".join(name)
                    state = {1: "DOWN", 0: "up"}.get(event.value, "held (auto-repeat)")
                    print(f"{event.timestamp():.3f}  {name:<16} code {event.code:<4} {state}")
                    count += 1
    except KeyboardInterrupt:
        pass
    print(f"\n{count} key events.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
