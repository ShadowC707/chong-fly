#!/usr/bin/env python3
"""
edge/embedded/esp32_rc_test/gpw70_udp_sender.py
===============================================
Reads Bloody GPW70 gamepad on Arch Linux (/dev/input/js0) and streams
22-byte binary RC packets over Wi-Fi UDP to ESP32-S3 (192.168.4.1:4210) at 50 Hz.

Safety features:
  - Dedicated ARM button (default button 7 / START; configurable via --arm-btn).
    ARM is refused unless Throttle < 1050 us.
  - Laptop KILL key (SPACE, 'k', or ESC): immediately latches KILL, forces
    Throttle=1000 and AUX1(ARM)=1000, sends KILL flag to ESP32. Press 'r'
    with throttle at minimum to clear KILL.
  - Zero external Python dependencies (uses Linux /dev/input/js* directly).

Usage:
  1. Connect laptop Wi-Fi to SoftAP SSID configured in secrets.h (default "chong-fly-rc").
  2. Test gamepad axes first with --inspect (does not transmit).
  3. Run: python3 edge/embedded/esp32_rc_test/gpw70_udp_sender.py
"""

from __future__ import annotations

import argparse
import os
import select
import socket
import struct
import sys
import termios
import time
import tty

MAGIC = 0xCF50
TELEM_MAGIC = 0xCF51
TELEM_FMT = "<HHhHhhhBB"
TELEM_SIZE = struct.calcsize(TELEM_FMT)  # 16 bytes
FLAG_KILL = 0x01
JS_EVENT_FMT = "IhBB"  # time (u32), value (i16), type (u8), number (u8)
JS_EVENT_SIZE = struct.calcsize(JS_EVENT_FMT)
JS_EVENT_BUTTON = 0x01
JS_EVENT_AXIS = 0x02

# LiHV 3S battery thresholds (per cell)
VCELL_MAX_DETECT = 4.40  # LiHV 4.35 V + 0.05 V headroom for auto cell-count
VCELL_WARN = 3.60        # Terminal warning
VCELL_NO_ARM = 3.50      # Block ARM below this voltage
VCELL_LAND_NOW = 3.30    # Loud in-flight warning ("СІДАЙ ЗАРАЗ"), NEVER auto-disarm


def axis_to_us(raw: int, deadband: float = 0.04, invert: bool = False) -> int:
    norm = max(-1.0, min(1.0, raw / 32767.0))
    if invert:
        norm = -norm
    if abs(norm) < deadband:
        norm = 0.0
    return int(round(1500 + norm * 500))


def throttle_axis_to_us(raw: int, invert: bool = True) -> int:
    # Spring-centered gamepad left stick Y:
    # center/released (0) or down (+32767) -> 1000 us (MIN throttle, safe to ARM!)
    # up (-32767) -> 2000 us (MAX throttle)
    norm = max(-1.0, min(1.0, raw / 32767.0))
    if invert:
        norm = -norm
    if norm < 0.04:
        return 1000
    val = int(round(1000 + norm * 1000))
    return max(1000, min(2000, val))


def pack_udp(seq: int, ch: list[int], flags: int) -> bytes:
    body = struct.pack("<HH8HB", MAGIC, seq & 0xFFFF, *ch, flags)
    crc = 0
    for b in body:
        crc ^= b
    return body + bytes([crc])


def unpack_telem(data: bytes) -> dict[str, float | int | bool] | None:
    if len(data) != TELEM_SIZE:
        return None
    crc = 0
    for b in data[:-1]:
        crc ^= b
    if crc != data[-1]:
        return None
    magic, vbat_cv, amps_ca, mah, roll_d, pitch_d, yaw_d, flags, _ = struct.unpack(TELEM_FMT, data)
    if magic != TELEM_MAGIC:
        return None
    return {
        "vbat": vbat_cv / 100.0,
        "amps": amps_ca / 100.0,
        "mah": mah,
        "roll": roll_d / 10.0,
        "pitch": pitch_d / 10.0,
        "yaw": yaw_d,
        "analog_ok": bool(flags & 0x01),
        "att_ok": bool(flags & 0x02),
        "msp_fresh": bool(flags & 0x04),
    }


def detect_cells(vbat: float, forced_cells: int) -> int:
    if forced_cells > 0:
        return forced_cells
    if vbat < 2.0:
        return 0
    return max(1, min(6, int(vbat / VCELL_MAX_DETECT) + 1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Bloody GPW70 -> Wi-Fi UDP 50 Hz RC Sender")
    parser.add_argument("--js", default="/dev/input/js0", help="Joystick device (default: /dev/input/js0)")
    parser.add_argument("--ip", default="192.168.4.1", help="ESP32-S3 AP IP (default: 192.168.4.1)")
    parser.add_argument("--port", type=int, default=4210, help="UDP port (default: 4210)")
    parser.add_argument("--cells", type=int, default=0, help="Battery cell count (0 = auto LiHV 4.40V/cell, e.g. 3 for 3S)")
    parser.add_argument("--arm-btn", type=int, default=-1, help="Optional gamepad button index for ARM toggle (-1 = use RT axis)")
    parser.add_argument("--arm-axis", type=int, default=4, help="Gamepad trigger axis for ARM toggle (Bloody GPW70 RT = 4)")
    parser.add_argument("--mode-btn", type=int, default=6, help="Gamepad button index for AUX2 ANGLE mode (default: 6)")
    parser.add_argument("--axis-roll", type=int, default=2, help="Right stick X axis (Bloody GPW70 = 2)")
    parser.add_argument("--axis-pitch", type=int, default=3, help="Right stick Y axis (Bloody GPW70 = 3)")
    parser.add_argument("--axis-thr", type=int, default=1, help="Left stick Y axis (Bloody GPW70 = 1)")
    parser.add_argument("--axis-yaw", type=int, default=0, help="Left stick X axis (Bloody GPW70 = 0)")
    parser.add_argument("--inspect", action="store_true", help="Print raw gamepad axes/buttons without sending UDP")
    args = parser.parse_args()

    if not os.path.exists(args.js):
        print(f"[ERR] Gamepad not found at {args.js}. Check `ls /dev/input/js*`.", file=sys.stderr)
        sys.exit(1)

    js_fd = os.open(args.js, os.O_RDONLY | os.O_NONBLOCK)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setblocking(False)

    axes: dict[int, int] = {}
    buttons: dict[int, int] = {}
    armed = False
    arm_axis_was_high = False
    angle_mode = True
    kill_latched = False
    link_ok = True
    last_link_err = ""
    seq = 0

    # Live telemetry state from ESP32 (MSP_ANALOG)
    telem_vbat = 0.0
    telem_cells = 0
    telem_vcell = 0.0
    telem_last_rx = 0.0
    telem_analog_ok = False
    last_warn_bell = 0.0
    last_crit_bell = 0.0
    arm_block_msg = ""
    arm_block_until = 0.0

    def try_toggle_arm() -> None:
        nonlocal armed, arm_block_msg, arm_block_until
        thr_now = throttle_axis_to_us(axes.get(args.axis_thr, 0))
        if not armed:
            if kill_latched or not link_ok or thr_now >= 1050:
                return
            telem_fresh = (time.monotonic() - telem_last_rx) < 2.0
            if telem_fresh and telem_analog_ok and telem_cells > 0 and telem_vcell < VCELL_NO_ARM:
                arm_block_msg = (
                    f"ARM BLOCKED: {telem_vbat:.2f}V ({telem_vcell:.2f}V/c < {VCELL_NO_ARM:.2f}V)!"
                )
                arm_block_until = time.monotonic() + 3.0
                sys.stdout.write(f"\a\n[BLOCK] {arm_block_msg}\n")
                sys.stdout.flush()
                return
            armed = True
        else:
            armed = False

    stdin_fd = sys.stdin.fileno()
    old_tty = termios.tcgetattr(stdin_fd)
    tty.setcbreak(stdin_fd)

    print("=== Bloody GPW70 -> ESP32-S3 UDP RC (50 Hz) + LiHV Battery Guard ===")
    print("Keys: [SPACE / k / ESC] = KILL | [r] = reset KILL (throttle min) | [q] = quit")
    print(f"ARM = RT (axis #{args.arm_axis}, requires Throttle < 1050 & vcell >= {VCELL_NO_ARM:.2f}V) | Target = {args.ip}:{args.port}")
    print(f"Battery alerts: <{VCELL_WARN:.2f}V/c WARN | <{VCELL_NO_ARM:.2f}V/c NO-ARM | <{VCELL_LAND_NOW:.2f}V/c LAND NOW (no auto-disarm)\n")

    try:
        next_tick = time.monotonic()
        last_print = 0.0
        while True:
            now = time.monotonic()

            # 0. Drain incoming UDP telemetry packets from ESP32
            while True:
                try:
                    raw, _addr = sock.recvfrom(64)
                except (BlockingIOError, OSError):
                    break
                parsed = unpack_telem(raw)
                if parsed is not None:
                    telem_last_rx = now
                    telem_analog_ok = bool(parsed["analog_ok"]) and bool(parsed["msp_fresh"])
                    telem_vbat = float(parsed["vbat"])
                    telem_cells = detect_cells(telem_vbat, args.cells)
                    telem_vcell = (telem_vbat / telem_cells) if telem_cells > 0 else 0.0

            # 1. Drain gamepad events
            while True:
                try:
                    ev = os.read(js_fd, JS_EVENT_SIZE)
                    if len(ev) < JS_EVENT_SIZE:
                        break
                    _, val, ev_type, num = struct.unpack(JS_EVENT_FMT, ev)
                    base_type = ev_type & ~0x80
                    if base_type == JS_EVENT_AXIS:
                        axes[num] = val
                        if num == args.arm_axis:
                            is_high = val > 16000
                            if is_high and not arm_axis_was_high:
                                try_toggle_arm()
                            arm_axis_was_high = is_high
                    elif base_type == JS_EVENT_BUTTON:
                        prev = buttons.get(num, 0)
                        buttons[num] = val
                        if val == 1 and prev == 0:
                            if args.arm_btn >= 0 and num == args.arm_btn:
                                try_toggle_arm()
                            elif num == args.mode_btn:
                                angle_mode = not angle_mode
                except BlockingIOError:
                    break

            # 2. Check laptop keyboard (KILL / reset / quit)
            rlist, _, _ = select.select([sys.stdin], [], [], 0)
            if rlist:
                ch_in = sys.stdin.read(1)
                if ch_in in (" ", "k", "K", "\x1b"):
                    kill_latched = True
                    armed = False
                elif ch_in in ("r", "R"):
                    thr_now = throttle_axis_to_us(axes.get(args.axis_thr, 32767))
                    if thr_now < 1050:
                        kill_latched = False
                elif ch_in in ("q", "Q"):
                    kill_latched = True
                    armed = False
                    # Send final KILL/DISARM burst before exit (never crash if network is down)
                    for _ in range(5):
                        pkt = pack_udp(seq, [1500, 1500, 1000, 1500, 1000, 1000, 1000, 1000], FLAG_KILL)
                        try:
                            sock.sendto(pkt, (args.ip, args.port))
                        except OSError:
                            pass
                        seq += 1
                        time.sleep(0.02)
                    break

            # 3. Compute AETR1234 channels (NEVER auto-disarm on low battery!)
            if kill_latched:
                roll, pitch, thr, yaw = 1500, 1500, 1000, 1500
                aux1 = 1000
                flags = FLAG_KILL
            else:
                roll = axis_to_us(axes.get(args.axis_roll, 0))
                pitch = axis_to_us(axes.get(args.axis_pitch, 0), invert=True)
                thr = throttle_axis_to_us(axes.get(args.axis_thr, 32767))
                yaw = axis_to_us(axes.get(args.axis_yaw, 0))
                aux1 = 1900 if armed else 1000
                flags = 0
            aux2 = 1500 if angle_mode else 1000
            channels = [roll, pitch, thr, yaw, aux1, aux2, 1000, 1000]

            if not args.inspect:
                pkt = pack_udp(seq, channels, flags)
                try:
                    sock.sendto(pkt, (args.ip, args.port))
                    if not link_ok:
                        # Link recovered: stay DISARMED until throttle is at min and user presses ARM again
                        armed = False
                    link_ok = True
                    last_link_err = ""
                    seq += 1
                except OSError as exc:
                    link_ok = False
                    armed = False
                    last_link_err = exc.strerror or str(exc)

            # 4. Terminal status & LiHV battery warnings
            now = time.monotonic()
            if now - last_print >= 0.15:
                last_print = now
                if args.inspect:
                    print(f"\rAXES={axes} | BTNS={buttons}   ", end="", flush=True)
                else:
                    if not link_ok:
                        st = "\033[1;31mNO LINK\033[0m"
                        if kill_latched:
                            st += "|KILL"
                    elif kill_latched:
                        st = "KILL!!!"
                    elif armed:
                        st = "ARMED  "
                    else:
                        st = "DISARM "
                    telem_fresh = (now - telem_last_rx) < 2.0
                    bat_alert = ""
                    if not telem_fresh:
                        bat_str = "VBAT=N/A"
                    elif not telem_analog_ok or telem_cells == 0:
                        bat_str = f"VBAT={telem_vbat:4.2f}V(USB)"
                    else:
                        bat_str = f"VBAT={telem_vbat:5.2f}V({telem_vcell:4.2f}V/c,{telem_cells}S)"
                        if armed and telem_vcell < VCELL_LAND_NOW:
                            bat_alert = " \033[1;31m!!! СІДАЙ ЗАРАЗ / LAND NOW !!!\033[0m"
                            if now - last_crit_bell >= 1.0:
                                last_crit_bell = now
                                sys.stdout.write("\a")
                        elif telem_vcell < VCELL_NO_ARM:
                            bat_alert = " \033[1;31m[NO-ARM <3.50V/c]\033[0m"
                            if now - last_warn_bell >= 3.0:
                                last_warn_bell = now
                                sys.stdout.write("\a")
                        elif telem_vcell < VCELL_WARN:
                            bat_alert = " \033[1;33m[LOW BAT <3.60V/c]\033[0m"
                            if now - last_warn_bell >= 5.0:
                                last_warn_bell = now
                                sys.stdout.write("\a")

                    extra = f" | {arm_block_msg}" if now < arm_block_until else ""
                    print(
                        f"\r[{st}] A={roll:4d} E={pitch:4d} T={thr:4d} R={yaw:4d} | "
                        f"{bat_str}{bat_alert}{extra}   ",
                        end="",
                        flush=True,
                    )

            next_tick += 0.02  # 50 Hz
            sleep_s = next_tick - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)
            else:
                next_tick = time.monotonic()
    finally:
        termios.tcsetattr(stdin_fd, termios.TCSADRAIN, old_tty)
        os.close(js_fd)
        sock.close()
        print("\nStopped safely (DISARM/KILL sent).")


if __name__ == "__main__":
    main()
