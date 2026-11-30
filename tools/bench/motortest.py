#!/usr/bin/env python3
"""
tools/bench/motortest.py
========================
Safe Betaflight MSP USB motor bench-testing CLI utility (Quad X, Props Out).

Features:
  - Auto-discovers Betaflight AIO at /dev/serial/by-id/*Betaflight*
  - Strict safety limits:
      * --props mode: default throttle 1150, hard max 1250, step time <= 3.0 s
      * without --props: default throttle 1100, hard max 1300
      * Pre-flight vbat check: 3.50..4.40 V/cell required
      * Live vbat sag cutoff: < 3.40 V/cell immediately stops all motors
      * Interactive confirmation: must type "yes, props secured"
      * Multi-layer failsafe stop (MSP_SET_MOTOR = 1000):
        atexit + SIGINT/SIGTERM/SIGHUP + non-blocking SPACE/q key + watchdog thread
  - Modes: single, sweep, ramp, compare
  - Logs CSV + JSON to logs/motortest_<timestamp>.{csv,json}
  - Supports --baseline <file> comparison and --dry-run planning
"""

from __future__ import annotations

import argparse
import atexit
import csv
import glob
import json
import os
import select
import signal
import struct
import sys
import termios
import threading
import time
import tty
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import serial  # type: ignore[import-untyped]
except ImportError:
    serial = None


class _PosixRawSerial:
    """Minimal pyserial-compatible POSIX raw serial port fallback (zero external deps)."""

    def __init__(self, port: str, baud: int = 115200, timeout: float = 0.05, write_timeout: float = 0.2) -> None:
        import fcntl
        self._fcntl = fcntl
        self.port = port
        self.timeout = timeout
        self._fd: int | None = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        tty.setraw(self._fd)
        attrs = termios.tcgetattr(self._fd)
        bconst = getattr(termios, f"B{baud}", termios.B115200)
        attrs[4] = bconst
        attrs[5] = bconst
        attrs[6][termios.VMIN] = 0
        attrs[6][termios.VTIME] = 0
        termios.tcsetattr(self._fd, termios.TCSANOW, attrs)
        termios.tcflush(self._fd, termios.TCIOFLUSH)

    @property
    def is_open(self) -> bool:
        return self._fd is not None

    @property
    def in_waiting(self) -> int:
        if self._fd is None:
            return 0
        buf = struct.pack("I", 0)
        res = self._fcntl.ioctl(self._fd, termios.FIONREAD, buf)
        return struct.unpack("I", res)[0]

    def reset_input_buffer(self) -> None:
        if self._fd is not None:
            termios.tcflush(self._fd, termios.TCIFLUSH)

    def write(self, data: bytes) -> int:
        if self._fd is None:
            raise RuntimeError("Serial closed")
        return os.write(self._fd, data)

    def flush(self) -> None:
        pass

    def read(self, size: int = 1) -> bytes:
        if self._fd is None:
            return b""
        r, _, _ = select.select([self._fd], [], [], self.timeout)
        if not r:
            return b""
        try:
            return os.read(self._fd, max(1, size))
        except BlockingIOError:
            return b""

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None


# ── Constants ────────────────────────────────────────────────────────────────
MSP_ADVANCED_CONFIG = 90
MSP_STATUS_EX = 150
MSP_MOTOR = 104
MSP_ANALOG = 110
MSP_BATTERY_STATE = 130
MSP_MOTOR_CONFIG = 131
MSP_MOTOR_TELEMETRY = 139
MSP_SET_MOTOR = 214

MOTOR_META: dict[int, tuple[str, str]] = {
    1: ("RR", "CCW"),
    2: ("FR", "CW"),
    3: ("RL", "CW"),
    4: ("FL", "CCW"),
}

AIRFLOW_ORDER: list[int] = [4, 2, 3, 1]  # FL, FR, RL, RR
AIRFLOW_DESC_UA: dict[int, str] = {
    4: "ПЕРЕДНІЙ ЛІВИЙ (FL, M4) — має крутитися ПРОТИ ГОДИННИКОВОЇ (CCW) зверху, потік ВНИЗ",
    2: "ПЕРЕДНІЙ ПРАВИЙ (FR, M2) — має крутитися ЗА ГОДИННИКОВОЮ (CW) зверху, потік ВНИЗ",
    3: "ЗАДНІЙ ЛІВИЙ (RL, M3) — має крутитися ЗА ГОДИННИКОВОЮ (CW) зверху, потік ВНИЗ",
    1: "ЗАДНІЙ ПРАВИЙ (RR, M1) — має крутитися ПРОТИ ГОДИННИКОВОЇ (CCW) зверху, потік ВНИЗ",
}

# Standard Betaflight 4.5 / 2025.x armingDisableFlags bit names
ARMING_DISABLE_FLAGS: list[str] = [
    "NO_GYRO",              # 0
    "FAILSAFE",             # 1
    "RX_FAILSAFE",          # 2
    "BAD_RX_RECOVERY",      # 3
    "BOXFAILSAFE",          # 4
    "RUNAWAY_TAKEOFF",      # 5
    "CRASH_DETECTED",       # 6
    "THROTTLE",             # 7
    "ANGLE",                # 8
    "BOOT_GRACE_TIME",      # 9
    "NOPREARM",             # 10
    "LOAD",                 # 11
    "CALIBRATING",          # 12
    "CLI",                  # 13
    "CMS_MENU",             # 14
    "BST",                  # 15
    "MSP",                  # 16
    "PARALYZE",             # 17
    "GPS",                  # 18
    "RESC",                 # 19
    "RPMFILTER",            # 20
    "REBOOT_REQUIRED",      # 21
    "DSHOT_BITBANG",        # 22
    "ACC_CALIBRATION",      # 23
    "MOTOR_PROTOCOL",       # 24
    "ARM_SWITCH",           # 25
]

MIN_START_VCELL = 3.50
MAX_START_VCELL = 4.40
MIN_RUN_VCELL = 3.40
MOTOR_POLES_EXPECTED = 12


@dataclass
class MotorResult:
    motor: int
    position: str
    direction: str
    throttle: int
    duration_s: float
    samples: int
    rpm_avg: float
    rpm_min: int
    rpm_max: int
    dshot_err_avg_pct: float
    dshot_err_max_pct: float
    vbat_start_v: float
    vbat_min_v: float
    vbat_sag_v: float
    amps_avg_a: float
    amps_max_a: float
    erpm_avg: float = 0.0
    erpm_min: int = 0
    erpm_max: int = 0
    erpm_std: float = 0.0
    stutter_samples: int = 0
    dev_vs_mean_pct: float | None = None
    flag_outlier: bool = False
    aborted_reason: str = ""


class MspClient:
    """Thread-safe MSP v1 client with emergency stop support."""

    def __init__(self, port: str, baud: int = 115200) -> None:
        self.port = port
        self.baud = baud
        self._lock = threading.Lock()
        self._ser: Any | None = None

    def open(self) -> None:
        if serial is not None:
            self._ser = serial.Serial(self.port, self.baud, timeout=0.02, write_timeout=0.2)
        else:
            self._ser = _PosixRawSerial(self.port, self.baud, timeout=0.02, write_timeout=0.2)
        time.sleep(0.05)

    def close(self) -> None:
        with self._lock:
            if self._ser is not None:
                try:
                    self._ser.close()
                except Exception:
                    pass
                self._ser = None

    def request(self, cmd: int, payload: bytes = b"", timeout_s: float = 0.25) -> bytes | None:
        with self._lock:
            if self._ser is None or not self._ser.is_open:
                raise RuntimeError("Serial port is closed")
            size = len(payload)
            cs = size ^ cmd
            for b in payload:
                cs ^= b
            frame = b"$M<" + bytes([size, cmd]) + payload + bytes([cs])
            self._ser.reset_input_buffer()
            self._ser.write(frame)
            self._ser.flush()

            t0 = time.monotonic()
            buf = b""
            while time.monotonic() - t0 < timeout_s:
                n = self._ser.in_waiting
                chunk = self._ser.read(n or 1)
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

    def set_motors(self, values: list[int]) -> None:
        vals = [max(1000, min(2000, int(v))) for v in values[:8]]
        while len(vals) < 8:
            vals.append(1000)
        self.request(MSP_SET_MOTOR, struct.pack("<8H", *vals), timeout_s=0.15)

    def stop_all_motors(self, repeats: int = 3) -> None:
        for _ in range(repeats):
            try:
                self.set_motors([1000] * 8)
            except Exception:
                break
            time.sleep(0.03)

    def read_status_ex(self) -> tuple[int, int]:
        """Returns (mode_flags, arming_disable_flags)."""
        pl = self.request(MSP_STATUS_EX)
        if not pl or len(pl) < 16:
            return 0, 0xFFFFFFFF
        mode_flags = struct.unpack_from("<I", pl, 6)[0]
        extra = pl[15]
        off = 16 + extra
        arm_flags = struct.unpack_from("<I", pl, off + 1)[0] if len(pl) >= off + 5 else 0
        return mode_flags, arm_flags

    def read_battery(self) -> tuple[float, int, float, int]:
        """Returns (vbat_v, cells, amps_a, mah_drawn)."""
        vbat = 0.0
        cells = 0
        amps = 0.0
        mah = 0

        bs = self.request(MSP_BATTERY_STATE)
        if bs and len(bs) >= 9:
            cells = bs[0]
            vbat_legacy = bs[3] / 10.0
            mah = struct.unpack_from("<H", bs, 4)[0]
            amps = struct.unpack_from("<H", bs, 6)[0] / 100.0
            if len(bs) >= 11:
                vbat = struct.unpack_from("<H", bs, 9)[0] / 100.0
            else:
                vbat = vbat_legacy

        if vbat <= 0.0:
            an = self.request(MSP_ANALOG)
            if an and len(an) >= 7:
                mah = struct.unpack_from("<H", an, 1)[0]
                amps = struct.unpack_from("<h", an, 5)[0] / 100.0
                if len(an) >= 9:
                    vbat = struct.unpack_from("<H", an, 7)[0] / 100.0
                else:
                    vbat = an[0] / 10.0

        if vbat >= 2.0 and (cells == 0 or (vbat / cells) > 5.0):
            cells = max(1, int(vbat / MAX_START_VCELL) + 1)

        return vbat, cells, amps, mah

    def read_motor_telemetry(self) -> list[tuple[int, float]] | None:
        """Returns list of (rpm, invalid_percent) for motors 1..4."""
        pl = self.request(MSP_MOTOR_TELEMETRY)
        if not pl or len(pl) < 1 + 4 * 13:
            return None
        res: list[tuple[int, float]] = []
        for i in range(4):
            off = 1 + i * 13
            rpm, inv, _temp, _v, _curr, _cons = struct.unpack_from("<IHBHHH", pl, off)
            res.append((rpm, inv / 100.0))
        return res

    def read_fc_motor_config(self) -> dict[str, Any]:
        """Read-only query of MSP_MOTOR_CONFIG (131) + MSP_ADVANCED_CONFIG (90)."""
        mc = self.request(MSP_MOTOR_CONFIG)
        ac = self.request(MSP_ADVANCED_CONFIG)
        if not mc or len(mc) < 9:
            raise RuntimeError("Failed to read MSP_MOTOR_CONFIG (131)")
        min_thr, max_thr, min_cmd = struct.unpack_from("<HHH", mc, 0)
        motor_count = int(mc[6])
        motor_poles = int(mc[7])
        dshot_bidir = bool(mc[8])

        motor_idle = 550
        motor_pwm_proto = 0
        if ac and len(ac) >= 8:
            _gd, _pd, _unsync, motor_pwm_proto, _rate, motor_idle = struct.unpack_from("<BBBBHH", ac, 0)

        idle_pwm_us = int(round(1000.0 + motor_idle / 10.0))
        return {
            "motor_idle": int(motor_idle),
            "idle_pwm_us": idle_pwm_us,
            "motor_poles": motor_poles,
            "dshot_bidir": dshot_bidir,
            "motor_count": motor_count,
            "motor_pwm_protocol": int(motor_pwm_proto),
            "min_command": int(min_cmd),
            "max_throttle": int(max_thr),
        }

    def poll_telemetry_and_analog(
        self, include_analog: bool = True, timeout_s: float = 0.08
    ) -> tuple[list[tuple[int, float]] | None, tuple[float, float, int] | None]:
        """
        High-speed pipelined USB query of MSP_MOTOR_TELEMETRY (139) + optional MSP_ANALOG (110)
        in a single write without tcflush overhead.
        Returns ([(mech_rpm, dshot_err_pct), ...], (vbat_v, amps_a, mah)).
        """
        with self._lock:
            if self._ser is None or not self._ser.is_open:
                raise RuntimeError("Serial port is closed")
            batch = b"$M<\x00\x8b\x8b" + (b"$M<\x00\x6e\x6e" if include_analog else b"")
            expected = 2 if include_analog else 1
            self._ser.write(batch)
            self._ser.flush()

            t0 = time.monotonic()
            buf = bytearray()
            got_telem: list[tuple[int, float]] | None = None
            got_analog: tuple[float, float, int] | None = None
            got_count = 0

            while got_count < expected and (time.monotonic() - t0) < timeout_s:
                n = self._ser.in_waiting
                chunk = self._ser.read(n or 64)
                if chunk:
                    buf.extend(chunk)
                    while True:
                        idx = buf.find(b"$M>")
                        if idx == -1 or len(buf) < idx + 5:
                            break
                        sz = buf[idx + 3]
                        c = buf[idx + 4]
                        if len(buf) < idx + 6 + sz:
                            break
                        pl = bytes(buf[idx + 5 : idx + 5 + sz])
                        rx_cs = buf[idx + 5 + sz]
                        del buf[: idx + 6 + sz]
                        calc = sz ^ c
                        for b in pl:
                            calc ^= b
                        if calc != rx_cs:
                            continue
                        if c == MSP_MOTOR_TELEMETRY and len(pl) >= 1 + 4 * 13:
                            res = []
                            for i in range(4):
                                off = 1 + i * 13
                                rpm, inv, *_ = struct.unpack_from("<IHBHHH", pl, off)
                                res.append((rpm, inv / 100.0))
                            got_telem = res
                            got_count += 1
                        elif c == MSP_ANALOG and len(pl) >= 7:
                            mah = struct.unpack_from("<H", pl, 1)[0]
                            amps = struct.unpack_from("<h", pl, 5)[0] / 100.0
                            vbat = (struct.unpack_from("<H", pl, 7)[0] / 100.0) if len(pl) >= 9 else (pl[0] / 10.0)
                            got_analog = (vbat, amps, mah)
                            got_count += 1
            return got_telem, got_analog


class SafetyGuard:
    """Coordinated multi-layer motor kill switch (atexit + signals + watchdog + hotkey)."""

    def __init__(self, client: MspClient | None) -> None:
        self.client = client
        self.abort_event = threading.Event()
        self.abort_reason = ""
        self._motor_active = False
        self._last_heartbeat = time.monotonic()
        self._wd_stop = threading.Event()
        self._wd_thread: threading.Thread | None = None
        self._old_tty: list[Any] | None = None
        self._stdin_fd: int | None = None

    def install(self) -> None:
        atexit.register(self.emergency_stop, "atexit")
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, self._signal_handler)

        if sys.stdin.isatty():
            self._stdin_fd = sys.stdin.fileno()
            self._old_tty = termios.tcgetattr(self._stdin_fd)
            tty.setcbreak(self._stdin_fd)

        self._wd_thread = threading.Thread(target=self._watchdog_loop, daemon=True)
        self._wd_thread.start()

    def uninstall(self) -> None:
        self._wd_stop.set()
        self.set_motor_active(False)
        if self.client is not None:
            self.client.stop_all_motors(repeats=3)
        if self._old_tty is not None and self._stdin_fd is not None:
            try:
                termios.tcsetattr(self._stdin_fd, termios.TCSADRAIN, self._old_tty)
            except Exception:
                pass
            self._old_tty = None

    def set_motor_active(self, active: bool) -> None:
        self._motor_active = active
        self._last_heartbeat = time.monotonic()

    def heartbeat(self) -> None:
        self._last_heartbeat = time.monotonic()

    def trigger_abort(self, reason: str) -> None:
        if not self.abort_event.is_set():
            self.abort_reason = reason
            self.abort_event.set()
        self.emergency_stop(reason)

    def emergency_stop(self, reason: str = "") -> None:
        self._motor_active = False
        if self.client is not None:
            self.client.stop_all_motors(repeats=3)

    def poll_abort_key(self) -> bool:
        if self._stdin_fd is None:
            return False
        rlist, _, _ = select.select([sys.stdin], [], [], 0)
        if rlist:
            ch = sys.stdin.read(1)
            if ch in (" ", "q", "Q", "\x1b"):
                self.trigger_abort(f"user key ({repr(ch)})")
                return True
        return False

    def wait_for_enter(self, prompt: str) -> bool:
        """Waits for Enter while allowing q/ESC/Ctrl+C to abort. Returns True to continue."""
        print(prompt, end="", flush=True)
        if self._stdin_fd is None:
            try:
                line = sys.stdin.readline()
                return bool(line) and line.strip().lower() not in ("q", "quit")
            except EOFError:
                return False
        while not self.abort_event.is_set():
            rlist, _, _ = select.select([sys.stdin], [], [], 0.1)
            if rlist:
                ch = sys.stdin.read(1)
                if ch in ("\r", "\n"):
                    print()
                    return True
                if ch in ("q", "Q", "\x1b"):
                    print()
                    self.trigger_abort(f"user key ({repr(ch)})")
                    return False
        return False

    def _signal_handler(self, signum: int, _frame: Any) -> None:
        name = signal.Signals(signum).name
        self.trigger_abort(f"signal {name}")

    def _watchdog_loop(self) -> None:
        while not self._wd_stop.is_set():
            if self._motor_active and (time.monotonic() - self._last_heartbeat > 0.6):
                self.trigger_abort("watchdog timeout (>0.6 s)")
                break
            time.sleep(0.05)


def decode_arm_flags(flags: int) -> list[str]:
    if flags == 0:
        return ["NONE (ready)"]
    names = []
    for bit in range(32):
        if flags & (1 << bit):
            names.append(ARMING_DISABLE_FLAGS[bit] if bit < len(ARMING_DISABLE_FLAGS) else f"BIT_{bit}")
    return names


def find_betaflight_port(override: str | None = None) -> str | None:
    if override:
        return override if os.path.exists(override) else None
    matches = sorted(glob.glob("/dev/serial/by-id/*Betaflight*"))
    return matches[0] if matches else None


def load_baseline(path: str) -> dict[int, float]:
    """Loads motor -> rpm_avg mapping from a previous JSON or CSV motortest log."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Baseline file not found: {path}")
    out: dict[int, float] = {}
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        for row in data.get("results", []):
            out[int(row["motor"])] = float(row["rpm_avg"])
    else:
        with p.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                out[int(row["motor"])] = float(row["rpm_avg"])
    return out


def save_logs(
    mode: str,
    props: bool,
    throttle: int,
    duration_s: float,
    port: str,
    cells: int,
    results: list[MotorResult],
) -> tuple[Path, Path]:
    logs_dir = Path("logs")
    logs_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    csv_path = logs_dir / f"motortest_{ts}.csv"
    json_path = logs_dir / f"motortest_{ts}.json"

    fieldnames = list(asdict(results[0]).keys()) if results else []
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))

    payload = {
        "timestamp": ts,
        "mode": mode,
        "props_mode": props,
        "throttle": throttle,
        "duration_s": duration_s,
        "port": port,
        "cells": cells,
        "motor_poles": MOTOR_POLES_EXPECTED,
        "results": [asdict(r) for r in results],
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return csv_path, json_path


def run_step(
    client: MspClient,
    guard: SafetyGuard,
    motor: int,
    throttle: int,
    duration_s: float,
    cells: int,
    ramp: bool = False,
    stop_after: bool = True,
    sample_period_s: float = 0.05,
    raw_samples_out: list[dict[str, Any]] | None = None,
) -> MotorResult:
    pos, direction = MOTOR_META[motor]
    vbat_start, _, _, _ = client.read_battery()

    pole_pairs = MOTOR_POLES_EXPECTED // 2
    rpms: list[int] = []
    errs: list[float] = []
    vbats: list[float] = []
    amps_list: list[float] = []
    settle_t = 0.25 if ramp else min(0.35, duration_s * 0.20)

    t0 = time.monotonic()
    step = 0
    guard.set_motor_active(True)
    try:
        while True:
            if guard.abort_event.is_set() or guard.poll_abort_key():
                break
            elapsed = time.monotonic() - t0
            if elapsed >= duration_s:
                break

            if ramp:
                half = duration_s / 2.0
                frac = (elapsed / half) if elapsed <= half else max(0.0, (duration_s - elapsed) / half)
                cmd_val = int(round(1000 + (throttle - 1000) * frac))
            else:
                cmd_val = throttle

            vals = [1000] * 8
            vals[motor - 1] = cmd_val
            client.set_motors(vals)
            guard.heartbeat()

            vb, _, amps, _ = client.read_battery()
            telem = client.read_motor_telemetry()

            if vb > 0.0 and cells > 0:
                vcell = vb / cells
                if vcell < MIN_RUN_VCELL:
                    guard.trigger_abort(f"vbat sag {vb:.2f}V ({vcell:.2f}V/cell < {MIN_RUN_VCELL:.2f}V)")
                    break

            if telem is not None:
                rpm, err_pct = telem[motor - 1]
                erpm = rpm * pole_pairs
                if raw_samples_out is not None:
                    raw_samples_out.append({
                        "ts_mono_s": round(time.monotonic(), 4),
                        "step_elapsed_s": round(elapsed, 4),
                        "motor": motor,
                        "position": pos,
                        "throttle": cmd_val,
                        "rpm": rpm,
                        "erpm": erpm,
                        "dshot_err_pct": round(err_pct, 2),
                        "vbat_v": round(vb, 2),
                        "amps_a": round(amps, 2),
                    })
                if elapsed >= settle_t:
                    rpms.append(rpm)
                    errs.append(err_pct)
                    if vb > 0.0:
                        vbats.append(vb)
                    amps_list.append(amps)
                print(
                    f"\r  M{motor} ({pos} {direction}) t={elapsed:4.1f}/{duration_s:.1f}s "
                    f"cmd={cmd_val:4d} eRPM={erpm:6d} (RPM={rpm:5d}) err={err_pct:4.2f}% "
                    f"vbat={vb:5.2f}V I={amps:5.2f}A   ",
                    end="",
                    flush=True,
                )

            step += 1
            dt = (t0 + step * sample_period_s) - time.monotonic()
            if dt > 0:
                time.sleep(dt)
    finally:
        guard.set_motor_active(False)
        if stop_after or guard.abort_event.is_set():
            client.stop_all_motors(repeats=3)
        print()

    vbat_min = min(vbats) if vbats else vbat_start
    erpms = [r * pole_pairs for r in rpms]
    erpm_avg = sum(erpms) / len(erpms) if erpms else 0.0
    erpm_std = (sum((x - erpm_avg) ** 2 for x in erpms) / len(erpms)) ** 0.5 if len(erpms) > 1 else 0.0
    stutters = sum(1 for x in erpms if (erpm_avg >= 1500 and x < 0.80 * erpm_avg) or x == 0)
    return MotorResult(
        motor=motor,
        position=pos,
        direction=direction,
        throttle=throttle,
        duration_s=duration_s,
        samples=len(rpms),
        rpm_avg=round(sum(rpms) / len(rpms), 1) if rpms else 0.0,
        rpm_min=min(rpms) if rpms else 0,
        rpm_max=max(rpms) if rpms else 0,
        dshot_err_avg_pct=round(sum(errs) / len(errs), 2) if errs else 0.0,
        dshot_err_max_pct=round(max(errs), 2) if errs else 0.0,
        vbat_start_v=round(vbat_start, 2),
        vbat_min_v=round(vbat_min, 2),
        vbat_sag_v=round(max(0.0, vbat_start - vbat_min), 2),
        amps_avg_a=round(sum(amps_list) / len(amps_list), 2) if amps_list else 0.0,
        amps_max_a=round(max(amps_list), 2) if amps_list else 0.0,
        erpm_avg=round(erpm_avg, 0),
        erpm_min=min(erpms) if erpms else 0,
        erpm_max=max(erpms) if erpms else 0,
        erpm_std=round(erpm_std, 0),
        stutter_samples=stutters,
        aborted_reason=guard.abort_reason if guard.abort_event.is_set() else "",
    )


def print_summary_table(results: list[MotorResult], baseline: dict[int, float] | None = None) -> None:
    valid = [r.rpm_avg for r in results if r.rpm_avg > 0]
    mean_rpm = (sum(valid) / len(valid)) if len(results) > 1 and valid else None

    for r in results:
        if mean_rpm and mean_rpm > 0:
            dev = (r.rpm_avg - mean_rpm) / mean_rpm * 100.0
            r.dev_vs_mean_pct = round(dev, 1)
            r.flag_outlier = abs(dev) > 10.0

    print("\n=== SUMMARY (motor_poles=12, Quad X Props Out) ===")
    hdr = (
        f"{'Motor':<12} {'Dir':<4} {'RPM avg':>8} {'Min..Max':>13} "
        f"{'Dev%':>7} {'Err%':>6} {'Vbat(sag)':>12} {'I avg/max':>11}"
    )
    if baseline:
        hdr += f" {'vs Base':>10}"
    hdr += "  Status"
    print(hdr)
    print("-" * len(hdr))

    for r in results:
        dev_s = f"{r.dev_vs_mean_pct:+6.1f}%" if r.dev_vs_mean_pct is not None else "    n/a"
        base_s = ""
        if baseline:
            if r.motor in baseline and baseline[r.motor] > 0:
                d_pct = (r.rpm_avg - baseline[r.motor]) / baseline[r.motor] * 100.0
                base_s = f" {d_pct:+8.1f}%"
            else:
                base_s = f" {'n/a':>9}"
        flags = []
        if r.flag_outlier:
            flags.append("OUTLIER >10%")
        if r.dshot_err_max_pct > 1.0:
            flags.append("DSHOT_ERR")
        if r.aborted_reason:
            flags.append(f"ABORT({r.aborted_reason})")
        status = ", ".join(flags) if flags else "OK"
        print(
            f"M{r.motor} ({r.position:<2})     {r.direction:<4} {r.rpm_avg:8.1f} "
            f"{r.rpm_min:5d}..{r.rpm_max:<6d} {dev_s:>7} {r.dshot_err_max_pct:5.2f}% "
            f"{r.vbat_min_v:5.2f}V(-{r.vbat_sag_v:4.2f}) {r.amps_avg_a:4.1f}/{r.amps_max_a:4.1f}A"
            f"{base_s}  {status}"
        )


def print_steps_table(results: list[MotorResult]) -> None:
    print("\n=== STEP-LADDER SUMMARY (motor_poles=12: eRPM = 6 × RPM) ===")
    hdr = (
        f"{'Motor':<10} {'Step':>5} {'eRPM avg':>9} {'eRPM min..max':>16} {'±std':>7} "
        f"{'RPM avg':>8} {'I avg/max':>11} {'DShot err avg/max':>18} {'Stutters':>8}  Status"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        flags = []
        if r.erpm_avg < 1500:
            flags.append("NO_SPIN/STALL")
        elif r.stutter_samples > 0 or (r.erpm_std / max(1.0, r.erpm_avg)) > 0.08:
            flags.append("TEARING/STUTTER")
        if r.dshot_err_max_pct > 1.0:
            flags.append("DSHOT_ERR")
        status = ", ".join(flags) if flags else "SMOOTH"
        print(
            f"M{r.motor} ({r.position:<2})   {r.throttle:5d} {r.erpm_avg:9.0f} "
            f"{r.erpm_min:7d}..{r.erpm_max:<7d} {r.erpm_std:7.0f} {r.rpm_avg:8.1f} "
            f"{r.amps_avg_a:4.2f}/{r.amps_max_a:4.2f}A "
            f"{r.dshot_err_avg_pct:6.2f}% / {r.dshot_err_max_pct:5.2f}% "
            f"{r.stutter_samples:8d}  {status}"
        )


def _add_common_args(p: argparse.ArgumentParser, suppress_defaults: bool = False) -> None:
    d_none = argparse.SUPPRESS if suppress_defaults else None
    d_false = argparse.SUPPRESS if suppress_defaults else False
    p.add_argument("--port", default=d_none, help="Explicit serial port (default: auto /dev/serial/by-id/*Betaflight*)")
    p.add_argument(
        "--props",
        action="store_true",
        default=d_false,
        help="Propellers-mounted safety profile (default throttle 1150, hard max 1250, step <= 3.0 s)",
    )
    p.add_argument("--throttle", "-t", type=int, default=d_none, help="Target throttle (default: 1150 with --props, 1100 without)")
    p.add_argument("--time", "-s", type=float, default=d_none, help="Step duration in seconds (default: 3.0 for airflow/steps, 2.0 otherwise; max 3.0 with --props)")
    p.add_argument("--pause", type=float, default=(argparse.SUPPRESS if suppress_defaults else 1.0), help="Pause between motors in sweep/compare/steps (default: 1.0 s)")
    p.add_argument("--baseline", default=d_none, help="Path to previous CSV/JSON log to compare RPM against")
    p.add_argument("--dry-run", action="store_true", default=d_false, help="Show execution plan & pre-flight status without spinning motors")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="motortest.py",
        description=(
            "Safe Betaflight USB MSP motor bench-test utility (Quad X Props Out, motor_poles=12).\n"
            "Emergency stop: Ctrl+C, SPACE, q, ESC, exception, or port disconnect."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    _add_common_args(parser, suppress_defaults=False)

    sub_common = argparse.ArgumentParser(add_help=False)
    _add_common_args(sub_common, suppress_defaults=True)

    sub = parser.add_subparsers(dest="mode", required=True)
    p_single = sub.add_parser("single", parents=[sub_common], help="Spin a single motor N (1..4) at constant throttle")
    p_single.add_argument("motor", type=int, choices=[1, 2, 3, 4], help="Motor number (1=RR, 2=FR, 3=RL, 4=FL)")

    sub.add_parser("sweep", parents=[sub_common], help="Spin motors 1..4 sequentially at constant throttle")

    p_ramp = sub.add_parser("ramp", parents=[sub_common], help="Smoothly ramp motor N: 1000 -> T -> 1000")
    p_ramp.add_argument("motor", type=int, choices=[1, 2, 3, 4], help="Motor number (1=RR, 2=FR, 3=RL, 4=FL)")

    p_steps = sub.add_parser("steps", parents=[sub_common], help="Step-ladder eRPM/current/DShot test across throttle steps")
    p_steps.add_argument("motors", type=int, nargs="+", choices=[1, 2, 3, 4], help="Motor numbers (e.g. 3 1)")
    p_steps.add_argument("--steps", default="1040,1060,1080,1100,1150,1200", help="Comma-separated throttle steps (default: 1040,1060,1080,1100,1150,1200)")
    p_steps.add_argument("--stop-between-steps", action="store_true", help="Stop at 1000 between steps (default: continuous staircase per motor)")

    sub.add_parser("compare", parents=[sub_common], help="Run sweep across all 4 motors + outlier & optional --baseline comparison")
    sub.add_parser("airflow", parents=[sub_common], help="Interactive airflow check: FL->FR->RL->RR, 3s @ 1150, Enter between motors")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # Validate throttle & duration limits
    default_thr = 1150 if (args.props or args.mode == "airflow") else 1100
    throttle = args.throttle if args.throttle is not None else default_thr
    duration_s = args.time if args.time is not None else (3.0 if args.mode in ("airflow", "steps") else 2.0)
    hard_max = 1250 if args.props else 1300

    step_list: list[int] = []
    if args.mode == "steps":
        step_list = [int(x.strip()) for x in args.steps.split(",") if x.strip()]
        if not step_list:
            parser.error("--steps cannot be empty.")
        for st in step_list:
            if st < 1000 or st > hard_max:
                parser.error(f"Step {st} out of allowed range [1000..{hard_max}].")
    else:
        if throttle < 1000 or throttle > hard_max:
            parser.error(
                f"Throttle {throttle} out of allowed range [1000..{hard_max}] "
                f"({'--props mode' if args.props else 'no-props mode'})."
            )
    if duration_s <= 0:
        parser.error("--time must be > 0.")
    if args.props and duration_s > 3.0:
        parser.error(f"--time {duration_s:.2f}s exceeds --props hard limit of 3.0 s.")

    if args.mode in ("single", "ramp"):
        motors = [args.motor]
    elif args.mode == "steps":
        motors = list(args.motors)
    elif args.mode == "airflow":
        motors = list(AIRFLOW_ORDER)
    else:
        motors = [1, 2, 3, 4]
    baseline = load_baseline(args.baseline) if args.baseline else None
    port = find_betaflight_port(args.port)

    print("=== chong-fly motortest.py ===")
    print(f"Mode        : {args.mode} | Motors: {motors}")
    print(f"Safety prof : {'--props (hard max 1250, step <= 3.0s)' if args.props else 'no-props (hard max 1300)'}")
    if args.mode == "steps":
        print(f"Steps       : {step_list} us | Step time: {duration_s:.2f} s | Pause between motors: {args.pause:.2f} s")
    else:
        print(f"Throttle    : {throttle} us | Step time: {duration_s:.2f} s | Pause: {args.pause:.2f} s")
    print(f"Port        : {port or 'NOT FOUND (/dev/serial/by-id/*Betaflight*)'}")
    print(f"Baseline    : {args.baseline or 'none'}")
    print(f"Dry-run     : {args.dry_run}")

    if args.dry_run:
        print("\n[DRY-RUN] Planned sequence:")
        for m in motors:
            pos, direction = MOTOR_META[m]
            if args.mode == "airflow":
                print(f"  - {AIRFLOW_DESC_UA[m]} -> {throttle} us for {duration_s:.2f} s, then wait Enter")
            elif args.mode == "steps":
                print(f"  - Motor {m} ({pos}, {direction}): steps {step_list} x {duration_s:.2f} s each")
            else:
                kind = f"ramp 1000->{throttle}->1000" if args.mode == "ramp" else f"const {throttle}"
                print(f"  - Motor {m} ({pos}, expected {direction}): {kind} for {duration_s:.2f} s")
        if port:
            client = MspClient(port)
            try:
                client.open()
                mode_flags, arm_flags = client.read_status_ex()
                vbat, cells, amps, mah = client.read_battery()
                vcell = (vbat / cells) if cells > 0 else 0.0
                print(
                    f"\n[DRY-RUN] Live AIO telemetry (read-only):\n"
                    f"  vbat={vbat:.2f} V | cells={cells}S | vcell={vcell:.2f} V/cell | "
                    f"amps={amps:.2f} A | mah={mah}\n"
                    f"  armed={bool(mode_flags & 1)} | arming_disable_flags=0x{arm_flags:08x} "
                    f"({', '.join(decode_arm_flags(arm_flags))})"
                )
                if cells == 0 or vcell < MIN_START_VCELL or vcell > MAX_START_VCELL:
                    print(
                        f"  [CHECK] Would REFUSE real run: vcell={vcell:.2f}V outside "
                        f"[{MIN_START_VCELL:.2f}..{MAX_START_VCELL:.2f}] V/cell."
                    )
                else:
                    print("  [CHECK] Battery voltage within safe start range [3.50..4.40] V/cell.")
            finally:
                client.close()
        else:
            print("\n[DRY-RUN] AIO not connected; skipped live read-only telemetry check.")
        print("\n[DRY-RUN] Complete. No motors spun, no logs written.")
        return

    if not port:
        print("[ERR] Betaflight AIO not found at /dev/serial/by-id/*Betaflight*.", file=sys.stderr)
        sys.exit(2)

    client = MspClient(port)
    client.open()
    try:
        mode_flags, arm_flags = client.read_status_ex()
        vbat, cells, amps, mah = client.read_battery()
        vcell = (vbat / cells) if cells > 0 else 0.0

        print("\n=== PRE-FLIGHT CHECK ===")
        print(f"Battery     : {vbat:.2f} V ({cells}S -> {vcell:.2f} V/cell) | I={amps:.2f} A | {mah} mAh")
        print(f"Armed       : {bool(mode_flags & 1)}")
        print(f"Arm flags   : 0x{arm_flags:08x} -> {', '.join(decode_arm_flags(arm_flags))}")

        if mode_flags & 1:
            print("[REFUSE] Flight controller is currently ARMED. Disarm before running motortest.", file=sys.stderr)
            sys.exit(3)
        if cells == 0 or vcell < MIN_START_VCELL or vcell > MAX_START_VCELL:
            print(
                f"[REFUSE] Battery voltage {vbat:.2f} V ({vcell:.2f} V/cell) is outside safe "
                f"start range [{MIN_START_VCELL:.2f}..{MAX_START_VCELL:.2f}] V/cell.",
                file=sys.stderr,
            )
            sys.exit(3)

        confirm = input('\nType exact phrase "yes, props secured" to start motors: ').strip()
        if confirm != "yes, props secured":
            print("[ABORT] Confirmation mismatch. No motors were spun.")
            sys.exit(0)

        guard = SafetyGuard(client)
        guard.install()
        results: list[MotorResult] = []
        raw_samples: list[dict[str, Any]] = []
        print("\n[RUN] Press SPACE / q / Ctrl+C at ANY moment for immediate motor stop!\n")
        try:
            for idx, m in enumerate(motors):
                if guard.abort_event.is_set():
                    break
                if args.mode == "steps":
                    pos, direction = MOTOR_META[m]
                    print(f"--- Motor M{m} ({pos}, {direction}) step-ladder: {step_list} x {duration_s:.1f}s ---")
                    for s_idx, st_thr in enumerate(step_list):
                        if guard.abort_event.is_set():
                            break
                        is_last_step = (s_idx + 1 == len(step_list))
                        res = run_step(
                            client=client,
                            guard=guard,
                            motor=m,
                            throttle=st_thr,
                            duration_s=duration_s,
                            cells=cells,
                            ramp=False,
                            stop_after=(is_last_step or args.stop_between_steps),
                            sample_period_s=0.04,
                            raw_samples_out=raw_samples,
                        )
                        results.append(res)
                        if not is_last_step and args.stop_between_steps and not guard.abort_event.is_set():
                            time.sleep(0.6)
                else:
                    if args.mode == "airflow":
                        print(f"\n>>> [{idx + 1}/{len(motors)}] {AIRFLOW_DESC_UA[m]}")
                    res = run_step(
                        client=client,
                        guard=guard,
                        motor=m,
                        throttle=throttle,
                        duration_s=duration_s,
                        cells=cells,
                        ramp=(args.mode == "ramp"),
                    )
                    results.append(res)
                if idx + 1 < len(motors) and not guard.abort_event.is_set():
                    if args.mode == "airflow":
                        next_m = motors[idx + 1]
                        if not guard.wait_for_enter(
                            f"Перевірив потік? Натисни Enter для наступного ({MOTOR_META[next_m][0]}, M{next_m}) або q для виходу: "
                        ):
                            break
                    else:
                        t_pause = time.monotonic()
                        while time.monotonic() - t_pause < args.pause:
                            if guard.abort_event.is_set() or guard.poll_abort_key():
                                break
                            time.sleep(0.05)
        finally:
            guard.uninstall()

        if results:
            if args.mode == "steps":
                print_steps_table(results)
            else:
                print_summary_table(results, baseline=baseline)
            csv_path, json_path = save_logs(
                mode=args.mode,
                props=args.props,
                throttle=(step_list[-1] if args.mode == "steps" else throttle),
                duration_s=duration_s,
                port=port,
                cells=cells,
                results=results,
            )
            print(f"\nLogs saved:\n  CSV : {csv_path}\n  JSON: {json_path}")
            if raw_samples:
                samples_csv = csv_path.with_name(csv_path.stem + "_samples.csv")
                with samples_csv.open("w", encoding="utf-8", newline="") as sf:
                    sw = csv.DictWriter(sf, fieldnames=list(raw_samples[0].keys()))
                    sw.writeheader()
                    sw.writerows(raw_samples)
                print(f"  RAW : {samples_csv} ({len(raw_samples)} samples)")
        if guard.abort_event.is_set():
            print(f"\n[STOPPED] Aborted due to: {guard.abort_reason}")
            sys.exit(4)
    finally:
        client.stop_all_motors(repeats=3)
        client.close()


if __name__ == "__main__":
    main()
