#!/usr/bin/env python3
"""
tools/bench/throttle_check.py
=============================
Read-only Betaflight throttle/RX limit inspector + CRSF packing verifier +
10 Hz live MSP telemetry monitor (MSP_RC, MSP_MOTOR, MSP_MOTOR_TELEMETRY, vbat, current).

NEVER modifies Betaflight configuration (strictly read-only CLI + MSP).
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import os
import re
import select
import struct
import sys
import termios
import time
import tty
from pathlib import Path

try:
    import serial
except ImportError:
    print(
        "[ERR] pyserial is not installed in this Python environment.\n"
        "      Run with: ~/.platformio/penv/bin/python tools/bench/throttle_check.py ...",
        file=sys.stderr,
    )
    sys.exit(1)

MSP_MOTOR = 104
MSP_RC = 105
MSP_ANALOG = 110
MSP_BATTERY_STATE = 130
MSP_MOTOR_TELEMETRY = 139
MSP_STATUS_EX = 150

REPO_ROOT = Path(__file__).resolve().parents[2]
SENDER_PATH = REPO_ROOT / "edge/embedded/esp32_rc_test/gpw70_udp_sender.py"
ESP32_MAIN_PATH = REPO_ROOT / "edge/embedded/esp32_rc_test/src/main.cpp"


def find_betaflight_port(override: str | None = None) -> str | None:
    if override:
        return override if os.path.exists(override) else None
    matches = sorted(glob.glob("/dev/serial/by-id/*Betaflight*"))
    return matches[0] if matches else None


def cli_cmd(ser: serial.Serial, cmd: str, wait: float = 0.35) -> str:
    ser.reset_input_buffer()
    ser.write((cmd + "\r\n").encode())
    time.sleep(wait)
    out = b""
    t0 = time.monotonic()
    while time.monotonic() - t0 < 1.5:
        n = ser.in_waiting
        if n:
            out += ser.read(n)
            t0 = time.monotonic()
            time.sleep(0.05)
        else:
            if out:
                break
            time.sleep(0.04)
    lines = [ln.rstrip() for ln in out.decode(errors="ignore").splitlines()]
    # Strip echoed command and trailing '#' prompt
    cleaned = [ln for ln in lines if ln.strip() and ln.strip() != cmd and ln.strip() != "#"]
    return "\n".join(cleaned)


def inspect_betaflight_config(port: str) -> None:
    print("=== 1. BETAFLIGHT THROTTLE / RX / LIMIT CONFIG (READ-ONLY) ===")
    queries = [
        ("Throttle limit type", "get throttle_limit_type"),
        ("Throttle limit %", "get throttle_limit_percent"),
        ("Motor output limit", "get motor_output_limit"),
        ("Motor idle", "get motor_idle"),
        ("Min/Max check", "get min_check"),
        ("Max check", "get max_check"),
        ("RX min usec", "get rx_min_usec"),
        ("RX max usec", "get rx_max_usec"),
        ("Throttle mid", "get thr_mid"),
        ("Throttle expo", "get thr_expo"),
        ("Thrust linear", "get thrust_linear"),
        ("Vbat sag comp", "get vbat_sag_compensation"),
        ("Anti-gravity / Airmode", "get airmode_start_throttle_percent"),
        ("Runaway takeoff", "get runaway_takeoff_prevention"),
        ("RX ranges", "rxrange"),
        ("AUX / ARM ranges", "aux"),
    ]
    with serial.Serial(port, 115200, timeout=0.2) as ser:
        ser.reset_input_buffer()
        ser.write(b"#")
        time.sleep(0.5)
        banner = ser.read(ser.in_waiting or 4096).decode(errors="ignore")
        if "#" not in banner and "CLI" not in banner:
            print("[ERR] Could not enter Betaflight CLI (is the quad ARMED?).", file=sys.stderr)
            return

        for label, cmd in queries:
            res = cli_cmd(ser, cmd, 0.28)
            if cmd in ("rxrange", "aux"):
                # Show only active/non-default or all rxrange / active aux lines
                active = [
                    ln for ln in res.splitlines()
                    if (cmd == "rxrange") or (" 900 900 " not in ln)
                ]
                body = "\n  ".join(active) if active else "(none)"
                print(f"\n[{label}] ({cmd}):\n  {body}")
            else:
                first_lines = [ln for ln in res.splitlines() if not ln.startswith("Allowed")]
                print(f"  {label:<24}: {' | '.join(first_lines)}")

        # Exit CLI cleanly without saving
        ser.write(b"exit\r\n")
        time.sleep(0.4)

    print("\nWaiting for AIO USB re-enumeration after CLI exit...")
    time.sleep(3.0)
    for _ in range(20):
        if os.path.exists(port):
            break
        time.sleep(0.25)
    time.sleep(0.4)
    print("AIO back in MSP mode.\n")


def us_to_crsf_cpp(us: int) -> int:
    """Exact mirror of us_to_crsf() in edge/embedded/esp32_rc_test/src/main.cpp."""
    clamped = max(1000, min(2000, int(us)))
    ticks = int(((clamped - 1500) * 8) / 5) + 992
    return max(172, min(1811, ticks))


def crsf_ticks_to_bf_us(ticks: int) -> float:
    """Betaflight CRSF channel decode: (ticks - 992) * 5 / 8 + 1500 (172->987.5, 1811->2011.9)."""
    return (ticks - 992) * 5.0 / 8.0 + 1500.0


def inspect_sender_and_crsf() -> None:
    print("=== 2. GPW70 SENDER & CRSF PACKING CHECK ===")
    if not SENDER_PATH.exists():
        print(f"  [WARN] Sender not found: {SENDER_PATH}")
        return

    spec = importlib.util.spec_from_file_location("gpw70_udp_sender", SENDER_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    test_points = [
        ("Stick DOWN  (+32767)", 32767),
        ("Stick CENTER (    0)", 0),
        ("Stick 25% UP (-8192)", -8192),
        ("Stick 50% UP (-16384)", -16384),
        ("Stick FULL UP (-32767)", -32767),
    ]
    print(f"  Sender file : {SENDER_PATH.relative_to(REPO_ROOT)}")
    for label, raw in test_points:
        us = mod.throttle_axis_to_us(raw)
        ticks = us_to_crsf_cpp(us)
        bf_us = crsf_ticks_to_bf_us(ticks)
        print(f"    {label} -> UDP {us:4d} us -> CRSF {ticks:4d} ticks -> BF {bf_us:6.1f} us")

    full_us = mod.throttle_axis_to_us(-32767)
    ok_max = (full_us == 2000)
    print(f"  Max stick check : {'OK (2000 us -> 1792 ticks -> 2000.0 us in BF)' if ok_max else f'WARN ({full_us} us != 2000)'}")

    if ESP32_MAIN_PATH.exists():
        src = ESP32_MAIN_PATH.read_text(encoding="utf-8")
        m_formula = re.search(r"const int32_t ticks = .*?;", src)
        m_clamp = re.search(r"if \(ticks < (\d+)\) return \1;\s*if \(ticks > (\d+)\) return \2;", src)
        print(f"  ESP32 main.cpp  : {m_formula.group(0) if m_formula else 'formula not matched'}")
        if m_clamp:
            lo, hi = int(m_clamp.group(1)), int(m_clamp.group(2))
            print(
                f"  CRSF clamp      : {lo}..{hi} ticks "
                f"({crsf_ticks_to_bf_us(lo):.1f}..{crsf_ticks_to_bf_us(hi):.1f} us in BF)"
            )
    print()


def msp_req(ser: serial.Serial, cmd: int, timeout_s: float = 0.2) -> bytes | None:
    frame = b"$M<" + bytes([0, cmd, cmd])
    ser.reset_input_buffer()
    ser.write(frame)
    ser.flush()
    t0 = time.monotonic()
    buf = b""
    while time.monotonic() - t0 < timeout_s:
        chunk = ser.read(ser.in_waiting or 1)
        if chunk:
            buf += chunk
            idx = buf.find(b"$M>")
            if idx != -1 and len(buf) >= idx + 5:
                sz = buf[idx + 3]
                c = buf[idx + 4]
                if len(buf) >= idx + 6 + sz:
                    pl = buf[idx + 5 : idx + 5 + sz]
                    rx_cs = buf[idx + 5 + sz]
                    calc = sz ^ c
                    for b in pl:
                        calc ^= b
                    if calc == rx_cs and c == cmd:
                        return pl
                    buf = buf[idx + 3 :]
    return None


def run_live_monitor(port: str, hz: float) -> None:
    period = 1.0 / max(1.0, hz)
    print(f"=== 3. LIVE MSP THROTTLE & MOTOR MONITOR ({hz:.0f} Hz) ===")
    print("Press 'q' or Ctrl+C to stop and print summary.\n")

    max_thr = 0
    max_mot = [0, 0, 0, 0]
    max_rpm = [0, 0, 0, 0]
    min_vbat = 999.0
    min_vcell = 999.0
    max_amps = 0.0
    samples = 0

    stdin_fd = sys.stdin.fileno() if sys.stdin.isatty() else None
    old_tty = termios.tcgetattr(stdin_fd) if stdin_fd is not None else None
    if stdin_fd is not None:
        tty.setcbreak(stdin_fd)

    try:
        with serial.Serial(port, 115200, timeout=0.05) as ser:
            next_t = time.monotonic()
            while True:
                if stdin_fd is not None:
                    rlist, _, _ = select.select([sys.stdin], [], [], 0)
                    if rlist:
                        ch = sys.stdin.read(1)
                        if ch in ("q", "Q", "\x1b"):
                            break

                rc_pl = msp_req(ser, MSP_RC)
                mot_pl = msp_req(ser, MSP_MOTOR)
                mt_pl = msp_req(ser, MSP_MOTOR_TELEMETRY)
                bs_pl = msp_req(ser, MSP_BATTERY_STATE)
                an_pl = msp_req(ser, MSP_ANALOG)

                roll = pitch = yaw = thr = aux1 = 0
                if rc_pl and len(rc_pl) >= 10:
                    ch = struct.unpack_from("<5H", rc_pl, 0)
                    # Betaflight MSP_RC is always internal order: Roll, Pitch, Yaw, Throttle, AUX1..
                    roll, pitch, yaw, thr, aux1 = ch[0], ch[1], ch[2], ch[3], ch[4]

                mots = list(struct.unpack_from("<4H", mot_pl, 0)) if (mot_pl and len(mot_pl) >= 8) else [0, 0, 0, 0]
                rpms = [0, 0, 0, 0]
                if mt_pl and len(mt_pl) >= 1 + 4 * 13:
                    for i in range(4):
                        rpms[i] = struct.unpack_from("<I", mt_pl, 1 + i * 13)[0]

                vbat = 0.0
                cells = 0
                amps = 0.0
                if bs_pl and len(bs_pl) >= 9:
                    cells = bs_pl[0]
                    amps = struct.unpack_from("<H", bs_pl, 6)[0] / 100.0
                    vbat = (struct.unpack_from("<H", bs_pl, 9)[0] / 100.0) if len(bs_pl) >= 11 else (bs_pl[3] / 10.0)
                if vbat <= 0.0 and an_pl and len(an_pl) >= 7:
                    amps = struct.unpack_from("<h", an_pl, 5)[0] / 100.0
                    vbat = (struct.unpack_from("<H", an_pl, 7)[0] / 100.0) if len(an_pl) >= 9 else (an_pl[0] / 10.0)
                if vbat >= 2.0 and (cells == 0 or (vbat / cells) > 5.0):
                    cells = max(1, int(vbat / 4.40) + 1)
                vcell = (vbat / cells) if cells > 0 else 0.0

                samples += 1
                if thr > max_thr:
                    max_thr = thr
                for i in range(4):
                    if mots[i] > max_mot[i]:
                        max_mot[i] = mots[i]
                    if rpms[i] > max_rpm[i]:
                        max_rpm[i] = rpms[i]
                if vbat >= 2.0:
                    if vbat < min_vbat:
                        min_vbat = vbat
                    if vcell > 0 and vcell < min_vcell:
                        min_vcell = vcell
                if amps > max_amps:
                    max_amps = amps

                print(
                    f"\rR={roll:4d} P={pitch:4d} Y={yaw:4d} T={thr:4d} ARM={aux1:4d} | "
                    f"MOT=[{mots[0]:4d},{mots[1]:4d},{mots[2]:4d},{mots[3]:4d}] | "
                    f"RPM=[{rpms[0]:5d},{rpms[1]:5d},{rpms[2]:5d},{rpms[3]:5d}] | "
                    f"V={vbat:5.2f}V({vcell:4.2f}V/c) I={amps:5.2f}A  ",
                    end="",
                    flush=True,
                )

                next_t += period
                dt = next_t - time.monotonic()
                if dt > 0:
                    time.sleep(dt)
                else:
                    next_t = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        if old_tty is not None and stdin_fd is not None:
            termios.tcsetattr(stdin_fd, termios.TCSADRAIN, old_tty)

    print("\n\n=== LIVE MONITOR SUMMARY ===")
    print(f"Samples          : {samples}")
    print(f"Max Throttle(RC) : {max_thr} us")
    print(f"Max Motor Output : {max(max_mot)} us  (M1={max_mot[0]}, M2={max_mot[1]}, M3={max_mot[2]}, M4={max_mot[3]})")
    print(f"Max RPM          : {max(max_rpm)} RPM (M1={max_rpm[0]}, M2={max_rpm[1]}, M3={max_rpm[2]}, M4={max_rpm[3]})")
    if min_vbat < 999.0:
        print(f"Min Vbat (load)  : {min_vbat:.2f} V ({min_vcell:.2f} V/cell)")
    else:
        print("Min Vbat (load)  : N/A (no battery)")
    print(f"Max Current      : {max_amps:.2f} A")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="throttle_check.py",
        description=(
            "Read-only Betaflight throttle/RX limit diagnostic + GPW70/CRSF packing check + "
            "10 Hz live MSP throttle/motor/RPM/vbat/current monitor."
        ),
    )
    parser.add_argument("--port", default=None, help="Explicit serial port (default: auto /dev/serial/by-id/*Betaflight*)")
    parser.add_argument("--hz", type=float, default=10.0, help="Live monitor rate in Hz (default: 10.0)")
    parser.add_argument("--config-only", action="store_true", help="Only read Betaflight config & check CRSF packing, then exit")
    parser.add_argument("--live-only", action="store_true", help="Skip CLI config read and start 10 Hz live MSP monitor immediately")
    args = parser.parse_args()

    port = find_betaflight_port(args.port)

    if not args.live_only:
        if port:
            inspect_betaflight_config(port)
        else:
            print("=== 1. BETAFLIGHT THROTTLE / RX / LIMIT CONFIG (READ-ONLY) ===")
            print("  [WARN] Betaflight AIO not connected at /dev/serial/by-id/*Betaflight*.\n")
        inspect_sender_and_crsf()

    if not args.config_only:
        if not port:
            print("[ERR] Betaflight AIO not found at /dev/serial/by-id/*Betaflight*.", file=sys.stderr)
            sys.exit(2)
        run_live_monitor(port, args.hz)


if __name__ == "__main__":
    main()
