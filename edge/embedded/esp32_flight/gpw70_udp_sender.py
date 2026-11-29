#!/usr/bin/env python3
"""
edge/embedded/esp32_flight/gpw70_udp_sender.py
==============================================
Bloody GPW70 Gamepad -> Wi-Fi UDP 50 Hz M0-M5 Flight Controller Sender & HUD
for `edge/embedded/esp32_flight` (192.168.4.1:4210).

Features:
  - `--inspect` mode: prints raw gamepad axes & pressed button indices so you can
    choose/customize button bindings before flight.
  - Flight Modes (displayed in UPPERCASE in status bar + transition reason):
      M0 SENSORS   : Motors locked, ARM impossible, sensor stream only (bench/hand check)
      M1 HOVER     : AltitudeHold (0.5m +-0.3m via throttle stick), tilt <=8 deg, flow P/D, yaw <=45 deg/s
      M2 CALM      : AltitudeHold, tilt <=15 deg, yaw <=90 deg/s, stick expo
      M3 NORMAL    : Manual throttle (slew <=300 us/s + expo), tilt <=25 deg, yaw <=170 deg/s
      M4 UNLIMITED : Full 25 deg ANGLE & full rates, no slew (requires holding LB + pressing M4 key/button!)
      M5 AUTO      : Neural R/P/Y stub + AltitudeHold (disabled unless --enable-auto)
  - Live `hover_pwm` calibration:
      * Displays live ESP32 `HOVER_EST` (`|vz| < 0.10 m/s` in M3).
      * Press `[h]` on laptop keyboard (when disarmed or in M3) to latch `hover_est_pwm`
        (or pass `--hover-pwm <us>`) and unlock M1/M2!
  - Altimeter Failure Alert:
      * Displays loud red `!!! ALT FAIL — MANUAL !!!` + terminal bell on M1/M2 fallback.
  - LiHV 3S Battery Guard (`<3.60V/c` WARN, `<3.50V/c` NO-ARM, `<3.30V/c` LAND NOW without auto-disarm).
  - Network resilience: catches `OSError`, shows red `[NO LINK]`, stays DISARMED on reconnect.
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

FLIGHT_RC_MAGIC = 0xCF54
FLIGHT_RC_FMT = "<HHI8HBBLhB"  # wait: L on 64-bit linux? Use exact standard sizes: <HHI8HBBHhB!
# Exact packed layout matching FlightRcUdpPacket (31 bytes):
# magic(H=2) + seq(H=2) + client_ts_us(I=4) + ch(8H=16) + req_mode(B=1) + flags(B=1) +
# hover_cal_pwm(H=2) + target_alt_mm(h=2) + crc8(B=1) = 31 bytes!
FLIGHT_RC_STRUCT = struct.Struct("<HHI8HBBHhB")
assert FLIGHT_RC_STRUCT.size == 31

FLIGHT_TELEM_MAGIC = 0xCF52
FLIGHT_TELEM_STRUCT = struct.Struct("<HIIIHHBBBH3Hh5H3h6h4H5H4H4I4HHhHHhhH4hBH64HH")
assert FLIGHT_TELEM_STRUCT.size == 264

RC_FLAG_KILL = 0x01
RC_FLAG_M4_COMBO = 0x02
RC_FLAG_SET_HOVER = 0x04
RC_FLAG_ALT_GAIN_1X = 0x08
RC_FLAG_ENABLE_AUTO = 0x10

STATUS_ARMED = 1 << 0
STATUS_KILL = 1 << 1
STATUS_LINK_OK = 1 << 2
STATUS_ALT_VALID = 1 << 3
STATUS_FLOW_VALID = 1 << 4
STATUS_TOF_VALID = 1 << 5
STATUS_MSP_FRESH = 1 << 6
STATUS_HOVER_CAL = 1 << 7
STATUS_ALT_FAIL_HOLD = 1 << 8
STATUS_ALT_FAIL_MANUAL = 1 << 9
STATUS_TOF_400K = 1 << 10

MODE_NAMES = {
    0: "M0:SENSORS",
    1: "M1:HOVER",
    2: "M2:CALM",
    3: "M3:NORMAL",
    4: "M4:UNLIMITED",
    5: "M5:AUTO",
}

REASON_NAMES = {
    0: "BOOT",
    1: "USER",
    2: "DENY:CENTER_STICKS",
    3: "DENY:NO_HOVER_CAL",
    4: "DENY:M4_COMBO",
    5: "DENY:AUTO_OFF",
    6: "ALT_FAIL_HOLD_1S",
    7: "ALT_FAIL->M3",
    8: "STICK_OVR->M2",
    9: "TILT>60_DISARM",
    10: "LINK_LOSS",
    11: "KILL",
    12: "AUTO_LEASE_EXP",
}

JS_EVENT_FMT = "IhBB"
JS_EVENT_SIZE = struct.calcsize(JS_EVENT_FMT)
JS_EVENT_BUTTON = 0x01
JS_EVENT_AXIS = 0x02

VCELL_MAX_DETECT = 4.40
VCELL_WARN = 3.60
VCELL_NO_ARM = 3.50
VCELL_LAND_NOW = 3.30


def crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
    return crc


def axis_to_us(raw: int, deadband: float = 0.04, invert: bool = False) -> int:
    norm = max(-1.0, min(1.0, raw / 32767.0))
    if invert:
        norm = -norm
    if abs(norm) < deadband:
        norm = 0.0
    return int(round(1500 + norm * 500))


def throttle_axis_to_us(raw: int, invert: bool = True) -> int:
    norm = max(-1.0, min(1.0, raw / 32767.0))
    if invert:
        norm = -norm
    if norm < 0.04:
        return 1000
    return max(1000, min(2000, int(round(1000 + norm * 1000))))


def throttle_axis_to_target_mm(raw: int, invert: bool = True) -> int:
    """Maps spring-centered stick Y (-32767..+32767) to 500mm +- 300mm [200..800mm]."""
    norm = max(-1.0, min(1.0, raw / 32767.0))
    if invert:
        norm = -norm
    if abs(norm) < 0.08:
        norm = 0.0
    return max(200, min(800, int(round(500 + norm * 300))))


def pack_flight_rc(
    seq: int,
    client_ts_us: int,
    ch: list[int],
    req_mode: int,
    flags: int,
    hover_cal_pwm: int,
    target_alt_mm: int,
) -> bytes:
    body = struct.pack(
        "<HHI8HBBHh",
        FLIGHT_RC_MAGIC,
        seq & 0xFFFF,
        client_ts_us & 0xFFFFFFFF,
        *ch,
        req_mode & 0xFF,
        flags & 0xFF,
        hover_cal_pwm & 0xFFFF,
        target_alt_mm,
    )
    crc = 0
    for b in body:
        crc ^= b
    return body + bytes([crc])


def unpack_flight_telem(data: bytes) -> dict | None:
    if len(data) != FLIGHT_TELEM_STRUCT.size:
        return None
    fields = FLIGHT_TELEM_STRUCT.unpack(data)
    if fields[0] != FLIGHT_TELEM_MAGIC:
        return None
    if crc16_ccitt(data[:-2]) != fields[-1]:
        return None
    return {
        "seq": fields[1],
        "esp_ts_us": fields[2],
        "echo_client_ts_us": fields[3],
        "crsf_period_us": fields[4],
        "msp_crc_errors": fields[5],
        "active_mode": fields[6],
        "prev_mode": fields[7],
        "mode_reason": fields[8],
        "status_flags": fields[9],
        "hover_cal_pwm": fields[10],
        "hover_est_pwm": fields[11],
        "hover_est_samples": fields[12],
        "target_height_mm": fields[13],
        "vbat": fields[49] / 100.0,
        "amps": fields[50] / 100.0,
        "mah": fields[51],
        "alt_height_m": fields[53] / 1000.0,
        "alt_vz_mps": fields[54] / 1000.0,
        "flow_squal": fields[60],
    }


def detect_cells(vbat: float, forced_cells: int) -> int:
    if forced_cells > 0:
        return forced_cells
    if vbat < 2.0:
        return 0
    return max(1, min(6, int(vbat / VCELL_MAX_DETECT) + 1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Chong-Fly M0-M5 Gamepad UDP Sender (`esp32_flight`)")
    parser.add_argument("--js", default="/dev/input/js0", help="Joystick device (default: /dev/input/js0)")
    parser.add_argument("--ip", default="192.168.4.1", help="ESP32-S3 IP (default: 192.168.4.1)")
    parser.add_argument("--port", type=int, default=4210, help="UDP port (default: 4210)")
    parser.add_argument("--cells", type=int, default=0, help="Cell count (0 = auto LiHV 4.40V/cell)")
    parser.add_argument("--hover-pwm", type=int, default=0, help="Pre-calibrated hover PWM (1120..1750; 0 = uncalibrated)")
    parser.add_argument("--alt-gain-1x", action="store_true", help="Use full 1.0x AltitudeHold gains (default: safe 0.5x)")
    parser.add_argument("--enable-auto", action="store_true", help="Allow entering M5 AUTO stub")

    # Axes & button bindings (Bloody GPW70 Xbox layout verified via --inspect:
    # A=0, B=1, X=3, Y=4, LB=9, Back=10, Start=11, RT=axis 4 [-32767 rest], LT=axis 5)
    parser.add_argument("--kill-btn", type=int, default=10, help="Gamepad KILL button, same as SPACE (GPW70 Back = 10)")
    parser.add_argument("--arm-axis", type=int, default=4, help="RT trigger axis for ARM toggle (GPW70 RT = 4)")
    parser.add_argument("--arm-btn", type=int, default=-1, help="Optional button for ARM toggle (-1 = disabled)")
    parser.add_argument("--btn-m0", type=int, default=11, help="Gamepad button for M0 SENSORS (GPW70 Start = 11)")
    parser.add_argument("--btn-m1", type=int, default=0, help="Gamepad button for M1 HOVER (GPW70 A = 0)")
    parser.add_argument("--btn-m2", type=int, default=1, help="Gamepad button for M2 CALM (GPW70 B = 1)")
    parser.add_argument("--btn-m3", type=int, default=3, help="Gamepad button for M3 NORMAL (GPW70 X = 3)")
    parser.add_argument("--btn-m4", type=int, default=4, help="Gamepad button for M4 UNLIMITED (requires holding --btn-combo; GPW70 Y = 4)")
    parser.add_argument("--btn-combo", type=int, default=9, help="Modifier button held for M4 UNLIMITED unlock (GPW70 LB = 9)")

    parser.add_argument("--axis-roll", type=int, default=2)
    parser.add_argument("--axis-pitch", type=int, default=3)
    parser.add_argument("--axis-thr", type=int, default=1)
    parser.add_argument("--axis-yaw", type=int, default=0)
    parser.add_argument("--inspect", action="store_true", help="Inspect gamepad buttons/axes without transmitting UDP")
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
    kill_latched = False
    link_ok = True
    seq = 0

    req_mode = 0  # Boot in M0 SENSORS
    m4_combo_latched = False
    hover_cal_pwm = args.hover_pwm if (1120 <= args.hover_pwm <= 1750) else 0
    send_hover_cal_frames = 10 if hover_cal_pwm > 0 else 0

    telem: dict | None = None
    telem_last_rx = 0.0
    last_warn_bell = 0.0
    last_crit_bell = 0.0
    notice_msg = ""
    notice_until = 0.0

    def flash_notice(msg: str, sec: float = 3.0, bell: bool = True) -> None:
        nonlocal notice_msg, notice_until
        notice_msg = msg
        notice_until = time.monotonic() + sec
        if bell:
            sys.stdout.write("\a")
            sys.stdout.flush()

    def request_mode_change(new_mode: int, via_combo: bool = False) -> None:
        nonlocal req_mode, m4_combo_latched, armed
        if new_mode == 0 and armed:
            flash_notice("DISARM first before M0:SENSORS!")
            return
        if new_mode == 4:
            if not via_combo:
                flash_notice("M4:UNLIMITED requires holding COMBO button (or Shift+4)!")
                return
            m4_combo_latched = True
            flash_notice("WARNING: M4 UNLIMITED REQUESTED (no ESP slew/tilt clamp)!")
        else:
            m4_combo_latched = False
        req_mode = new_mode

    def try_toggle_arm() -> None:
        nonlocal armed
        thr_now = throttle_axis_to_us(axes.get(args.axis_thr, 32767))
        if not armed:
            if req_mode == 0:
                flash_notice("ARM BLOCKED in M0:SENSORS (select M3 or M1/M2)!")
                return
            if kill_latched or not link_ok or thr_now >= 1050:
                return
            telem_fresh = (time.monotonic() - telem_last_rx) < 2.0
            if telem_fresh and telem is not None:
                vbat = float(telem["vbat"])
                cells = detect_cells(vbat, args.cells)
                vcell = (vbat / cells) if cells > 0 else 0.0
                if cells > 0 and vcell < VCELL_NO_ARM:
                    flash_notice(f"ARM BLOCKED: {vbat:.2f}V ({vcell:.2f}V/c < {VCELL_NO_ARM:.2f}V)!")
                    return
                if req_mode in (1, 2) and not (int(telem["status_flags"]) & STATUS_HOVER_CAL):
                    flash_notice("ARM BLOCKED: hover_pwm not calibrated! Fly M3 & press [h].")
                    return
            armed = True
        else:
            armed = False

    stdin_fd = sys.stdin.fileno()
    old_tty = termios.tcgetattr(stdin_fd)
    tty.setcbreak(stdin_fd)

    print("=== Chong-Fly M0-M5 Flight Sender (`esp32_flight`, 50 Hz) ===")
    print("Laptop keys : [SPACE/k/ESC]=KILL | [r]=reset KILL | [0..5]=mode ('$'=M4 combo) | [h]=latch HOVER_EST | [q]=quit")
    print(
        f"Gamepad btns: KILL={args.kill_btn}(Back/Select) | M0={args.btn_m0}(Start) M1={args.btn_m1} "
        f"M2={args.btn_m2} M3={args.btn_m3} M4={args.btn_combo}+{args.btn_m4} | ARM=RT(ax#{args.arm_axis})\n"
    )

    t0_mono = time.monotonic()
    try:
        next_tick = time.monotonic()
        last_print = 0.0
        while True:
            now = time.monotonic()

            # 0. Drain incoming 266-byte FlightTelemUdpPacket (0xCF52)
            while True:
                try:
                    raw, _ = sock.recvfrom(512)
                except (BlockingIOError, OSError):
                    break
                parsed = unpack_flight_telem(raw)
                if parsed is not None:
                    telem = parsed
                    telem_last_rx = now
                    # Sync local req_mode if ESP forced fallback (e.g. ALT FAIL -> M3 or STICK OVR -> M2)
                    esp_reason = int(parsed["mode_reason"])
                    if esp_reason in (7, 8, 12):
                        req_mode = int(parsed["active_mode"])

            # 1. Drain gamepad events
            last_pressed_btns = []
            while True:
                try:
                    ev = os.read(js_fd, JS_EVENT_SIZE)
                    if len(ev) < JS_EVENT_SIZE:
                        break
                    _, val, ev_type, num = struct.unpack(JS_EVENT_FMT, ev)
                    base_type = ev_type & ~0x80
                    if base_type == JS_EVENT_AXIS:
                        axes[num] = val
                        if not args.inspect and num == args.arm_axis:
                            is_high = val > 16000
                            if is_high and not arm_axis_was_high:
                                try_toggle_arm()
                            arm_axis_was_high = is_high
                    elif base_type == JS_EVENT_BUTTON:
                        prev = buttons.get(num, 0)
                        buttons[num] = val
                        if val == 1 and prev == 0:
                            last_pressed_btns.append(num)
                            if not args.inspect:
                                if num == args.kill_btn:
                                    kill_latched = True
                                    armed = False
                                    flash_notice("GAMEPAD KILL LATCHED! (press [r] at min thr to reset)")
                                elif args.arm_btn >= 0 and num == args.arm_btn:
                                    try_toggle_arm()
                                elif num == args.btn_m0:
                                    request_mode_change(0)
                                elif num == args.btn_m1:
                                    request_mode_change(1)
                                elif num == args.btn_m2:
                                    request_mode_change(2)
                                elif num == args.btn_m3:
                                    request_mode_change(3)
                                elif num == args.btn_m4:
                                    combo_held = buttons.get(args.btn_combo, 0) == 1
                                    request_mode_change(4, via_combo=combo_held)
                except BlockingIOError:
                    break

            # 2. Laptop keyboard controls
            rlist, _, _ = select.select([sys.stdin], [], [], 0)
            if rlist:
                ch_in = sys.stdin.read(1)
                if ch_in in (" ", "k", "K", "\x1b"):
                    kill_latched = True
                    armed = False
                elif ch_in in ("r", "R"):
                    if throttle_axis_to_us(axes.get(args.axis_thr, 32767)) < 1050:
                        kill_latched = False
                elif ch_in in ("0", "1", "2", "3", "5"):
                    request_mode_change(int(ch_in))
                elif ch_in == "$":  # Shift+4 combo on keyboard for M4 UNLIMITED
                    request_mode_change(4, via_combo=True)
                elif ch_in == "4":
                    request_mode_change(4, via_combo=False)
                elif ch_in in ("h", "H"):
                    if telem is not None and int(telem["hover_est_pwm"]) >= 1120:
                        hover_cal_pwm = int(telem["hover_est_pwm"])
                        send_hover_cal_frames = 10
                        flash_notice(f"Latched HOVER_PWM = {hover_cal_pwm} us!", bell=False)
                    else:
                        flash_notice("No valid HOVER_EST yet (hover in M3 with |vz|<0.1 m/s)!")
                elif ch_in in ("q", "Q"):
                    kill_latched = True
                    armed = False
                    client_us = (time.monotonic_ns() // 1000) & 0xFFFFFFFF
                    for _ in range(5):
                        pkt = pack_flight_rc(
                            seq, client_us, [1500, 1500, 1000, 1500, 1000, 1900, 1000, 1000],
                            req_mode, RC_FLAG_KILL, 0, 500
                        )
                        try:
                            sock.sendto(pkt, (args.ip, args.port))
                        except OSError:
                            pass
                        seq += 1
                        time.sleep(0.02)
                    break

            # 3. Pack & transmit 31-byte FlightRcUdpPacket (0xCF54)
            raw_thr_axis = axes.get(args.axis_thr, 32767)
            if kill_latched:
                roll, pitch, thr, yaw = 1500, 1500, 1000, 1500
                aux1 = 1000
                flags = RC_FLAG_KILL
            else:
                roll = axis_to_us(axes.get(args.axis_roll, 0))
                pitch = axis_to_us(axes.get(args.axis_pitch, 0), invert=True)
                thr = throttle_axis_to_us(raw_thr_axis)
                yaw = axis_to_us(axes.get(args.axis_yaw, 0))
                aux1 = 1900 if armed else 1000
                flags = 0
                if m4_combo_latched and req_mode == 4:
                    flags |= RC_FLAG_M4_COMBO
                if args.alt_gain_1x:
                    flags |= RC_FLAG_ALT_GAIN_1X
                if args.enable_auto:
                    flags |= RC_FLAG_ENABLE_AUTO
                if send_hover_cal_frames > 0 and hover_cal_pwm > 0:
                    flags |= RC_FLAG_SET_HOVER
                    send_hover_cal_frames -= 1

            target_mm = throttle_axis_to_target_mm(raw_thr_axis)
            channels = [roll, pitch, thr, yaw, aux1, 1900, 1000, 1000]
            client_ts_us = (time.monotonic_ns() // 1000) & 0xFFFFFFFF

            if not args.inspect:
                pkt = pack_flight_rc(seq, client_ts_us, channels, req_mode, flags, hover_cal_pwm, target_mm)
                try:
                    sock.sendto(pkt, (args.ip, args.port))
                    if not link_ok:
                        armed = False
                    link_ok = True
                    seq += 1
                except OSError:
                    link_ok = False
                    armed = False

            # 4. Render live HUD at ~7 Hz
            if args.inspect and last_pressed_btns:
                tags = [f"{b}{' (KILL_BTN)' if b == args.kill_btn else ''}" for b in last_pressed_btns]
                print(f"\n[INSPECT] Pressed button(s): {', '.join(tags)}")

            if now - last_print >= 0.14:
                last_print = now
                if args.inspect:
                    active_b = [k for k, v in sorted(buttons.items()) if v == 1]
                    print(f"\r[INSPECT] AXES={axes} | HELD_BTNS={active_b}       ", end="", flush=True)
                else:
                    if not link_ok:
                        st = "\033[1;31mNO LINK\033[0m" + ("|KILL" if kill_latched else "")
                    elif kill_latched:
                        st = "\033[1;31mKILL!!!\033[0m"
                    elif armed:
                        st = "\033[1;32mARMED  \033[0m"
                    else:
                        st = "DISARM "

                    telem_fresh = (now - telem_last_rx) < 1.5 and (telem is not None)
                    if telem_fresh and telem is not None:
                        esp_m = MODE_NAMES.get(int(telem["active_mode"]), f"M{telem['active_mode']}")
                        rsn = REASON_NAMES.get(int(telem["mode_reason"]), str(telem["mode_reason"]))
                        sflags = int(telem["status_flags"])
                        vbat = float(telem["vbat"])
                        cells = detect_cells(vbat, args.cells)
                        vcell = (vbat / cells) if cells > 0 else 0.0
                        bat_s = f"{vbat:5.2f}V({vcell:4.2f}V/c)" if cells > 0 else f"{vbat:4.2f}V"
                        alt_s = f"z={telem['alt_height_m']:4.2f}m"
                        hest = int(telem["hover_est_pwm"])
                        hcal = int(telem["hover_cal_pwm"])
                        h_s = f"hCal={hcal or '-'} hEst={hest or '-'}"

                        alerts = ""
                        if sflags & (STATUS_ALT_FAIL_HOLD | STATUS_ALT_FAIL_MANUAL):
                            alerts += " \033[1;31m!!! ALT FAIL — MANUAL !!!\033[0m"
                            if now - last_crit_bell >= 0.8:
                                last_crit_bell = now
                                sys.stdout.write("\a")
                        if cells > 0:
                            if armed and vcell < VCELL_LAND_NOW:
                                alerts += " \033[1;31m!!! СІДАЙ ЗАРАЗ !!!\033[0m"
                                if now - last_crit_bell >= 1.0:
                                    last_crit_bell = now
                                    sys.stdout.write("\a")
                            elif vcell < VCELL_NO_ARM:
                                alerts += " \033[1;31m[NO-ARM <3.5V]\033[0m"
                            elif vcell < VCELL_WARN:
                                alerts += " \033[1;33m[LOW BAT]\033[0m"
                                if now - last_warn_bell >= 5.0:
                                    last_warn_bell = now
                                    sys.stdout.write("\a")
                        mode_hud = f"{esp_m}({rsn})"
                    else:
                        mode_hud = f"REQ:{MODE_NAMES.get(req_mode, '?')}(WAIT_TELEM)"
                        bat_s = "VBAT=N/A"
                        alt_s = "z=N/A"
                        h_s = f"hCal={hover_cal_pwm or '-'}"
                        alerts = ""

                    note = f" | \033[1;33m{notice_msg}\033[0m" if now < notice_until else ""
                    print(
                        f"\r[{st}] {mode_hud:<26} | T={thr:4d} R={roll:4d} P={pitch:4d} Y={yaw:4d} | "
                        f"{alt_s} {h_s} | {bat_s}{alerts}{note}    ",
                        end="",
                        flush=True,
                    )

            next_tick += 0.02  # 50 Hz
            sleep_s = next_tick - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)
            else:
                next_tick = time.monotonic()
    except KeyboardInterrupt:
        if not args.inspect:
            client_us = (time.monotonic_ns() // 1000) & 0xFFFFFFFF
            for _ in range(3):
                pkt = pack_flight_rc(
                    seq, client_us, [1500, 1500, 1000, 1500, 1000, 1900, 1000, 1000],
                    req_mode, RC_FLAG_KILL, 0, 500
                )
                try:
                    sock.sendto(pkt, (args.ip, args.port))
                except OSError:
                    pass
                seq += 1
    finally:
        termios.tcsetattr(stdin_fd, termios.TCSADRAIN, old_tty)
        os.close(js_fd)
        sock.close()
        if args.inspect:
            print("\nInspect stopped.")
        else:
            print("\nStopped safely (DISARM/KILL sent).")


if __name__ == "__main__":
    main()
