#!/usr/bin/env python3
"""
edge/embedded/esp32_flight/gpw70_udp_sender.py
==============================================
Bloody GPW70 Gamepad -> Wi-Fi UDP 50 Hz M0-M5 Flight Controller Sender & HUD
for `edge/embedded/esp32_flight` (192.168.4.1:4210).

Features:
  - `--inspect` mode: prints raw gamepad axes & pressed button indices.
  - `--log` mode: logs every valid 0xCF52 telemetry packet (reusing `decode_telem()`
    from `tools/bench/flight_logger.py`) + live gamepad state (`gp_thr_us`,
    `gp_yaw_us`, `gp_pitch_us`, `gp_roll_us`, `gp_btns`, `gp_rt`, `kill_latched`,
    `req_mode`) to `logs/flight_<ts>.csv`, flushing once per second.
  - Flight Modes (displayed in UPPERCASE in status bar + transition reason):
      M0 SENSORS   : Motors locked, ARM impossible, sensor stream only (Start = 11)
      M1 HOVER     : AltitudeHold (0.5m +-0.3m), tilt <=8 deg, flow P/D, yaw <=45 deg/s (A = 0)
      M2 CALM      : AltitudeHold, tilt <=15 deg, yaw <=90 deg/s, stick expo (B = 1)
      M3 NORMAL    : Manual throttle (slew <=1200 us/s + expo), tilt <=25 deg, yaw <=170 deg/s (X = 3)
      M4 UNLIMITED : Full 25 deg ANGLE & full rates, no slew (LB=9 + Y=4 combo!)
      M5 AUTO      : Neural R/P/Y stub + AltitudeHold (disabled unless --enable-auto)
  - Gamepad KILL on Back/Select (`--kill-btn 10`) + Keyboard KILL (`SPACE/k/ESC`).
  - `--throttle-rate`: the throttle stick no longer sets the throttle, it changes it (rate throttle, see
    RateThrottle): the target holds when the stick is centred. The firmware is unchanged: the ESP gets the
    same throttle channel.
"""

from __future__ import annotations

import argparse
import csv
import errno
import math
import os
import re
import select
import shutil
import socket
import struct
import sys
import termios
import time
import tty
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
BENCH_DIR = REPO_ROOT / "tools" / "bench"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from flight_logger import decode_telem  # noqa: E402

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from battery_monitor import (  # noqa: E402
    BEEP_CONTINUOUS_PERIOD_S, BEEP_WARN_PERIOD_S, DEFAULT_CAPACITY_MAH, DEFAULT_R_MOHM, Beeper, CellLatch,
    assess_battery,
)

FLIGHT_RC_MAGIC = 0xCF54
FLIGHT_RC_STRUCT = struct.Struct("<HHI8HBBHhB")
assert FLIGHT_RC_STRUCT.size == 31

RC_FLAG_KILL = 0x01
RC_FLAG_M4_COMBO = 0x02
RC_FLAG_SET_HOVER = 0x04
RC_FLAG_ALT_GAIN_1X = 0x08
RC_FLAG_ENABLE_AUTO = 0x10
RC_FLAG_CLEAR_HOVER = 0x20
RC_FLAG_TAKEOFF = 0x40         # auto take-off request (the ESP acts on the rising edge only); sent for TAKEOFF_FLAG_FRAMES frames
TAKEOFF_FLAG_FRAMES = 10
RC_FLAG_AUTOCAL = 0x80         # automatic hover calibration at 0.40 m (the ESP acts on the rising edge only, together with the M1 request)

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
STATUS_HOVER_NVS = 1 << 12
STATUS_RC_HOLD = 1 << 13  # ESP is ARMED and in STAGE1 RC HOLD (RC silent > 200 ms)
STATUS_TAKEOFF = 1 << 14  # ESP is running the auto take-off ramp (armed, active mode M3, the throttle is the ESP's)
STATUS_AUTOCAL = 1 << 15  # ... and it is the hover calibration (bit 14 is set too)

MODE_NAMES = {
    0: "M0:SENSORS",
    1: "M1:HOVER",
    2: "M2:CALM",
    3: "M3:NORMAL",
    4: "M4:UNLIMITED",
    5: "M5:AUTO",
}

REASON_SHORT = {
    "BOOT": "BOOT",
    "USER_REQ": "USER",
    "DENY_STICKS_NOT_CENTER": "DENY:CENTER_STICKS",
    "DENY_NO_HOVER_CAL": "DENY:NO_HOVER_CAL",
    "DENY_M4_COMBO_REQUIRED": "DENY:M4_COMBO",
    "DENY_AUTO_DISABLED": "DENY:AUTO_OFF",
    "ALT_FAIL_HOLD_1S": "ALT_FAIL_HOLD_1S",
    "ALT_FAIL_FALLBACK_M3": "ALT_FAIL->M3",
    "STICK_OVERRIDE_TO_M2": "STICK_OVR->M2",
    "TILT_OVER_60_DISARM": "TILT>60_DISARM",
    "LINK_LOSS_DISARM": "LINK_LOSS",
    "KILL_SWITCH": "KILL",
    "AUTO_LEASE_EXPIRED": "AUTO_LEASE_EXP",
    "TAKEOFF_START": "TAKEOFF",
    "TAKEOFF_COMPLETE": "TAKEOFF_DONE",
    "TAKEOFF_TIMEOUT": "TAKEOFF_TIMEOUT",
    "TAKEOFF_ABORT_STICKS": "TAKEOFF_ABORT:STICKS",
    "TAKEOFF_ABORT_TILT": "TAKEOFF_ABORT:TILT",
    "TAKEOFF_ABORT_ALT_LOST": "TAKEOFF_ABORT:ALT_LOST",
    "TAKEOFF_ABORT_USER": "TAKEOFF_ABORT:USER",
    "TAKEOFF_ABORT_RC_HOLD": "TAKEOFF_ABORT:RC_HOLD",
    "DENY_TAKEOFF": "DENY:TAKEOFF",
    "CAL_START": "AUTOCAL",
    "CAL_COMPLETE": "AUTOCAL_DONE",
    "CAL_TIMEOUT": "AUTOCAL_TIMEOUT",
    "CAL_ABORT_HIGH": "AUTOCAL_ABORT:HIGH",
    "CAL_RESULT_BAD": "AUTOCAL_ABORT:RESULT",
}

JS_EVENT_FMT = "IhBB"
JS_EVENT_SIZE = struct.calcsize(JS_EVENT_FMT)
JS_EVENT_BUTTON = 0x01
JS_EVENT_AXIS = 0x02
JS_EVENT_INIT = 0x80  # joydev replays the CURRENT state of every axis and button with this flag right after open()

ESP_RESET_BEEP_S = 30.0         # an ESP power alarm beeps for this long after the (sender-noticed / BROWNOUT) boot ...
ESP_RESET_BEEP_PERIOD_S = 1.0   # ... once per second; the red banner stays


def axis_to_us(raw: int, deadband: float = 0.04, expo: float = 0.0, invert: bool = False) -> int:
    """Maps raw stick axis (-32767..+32767) to PWM [1000..2000] with smooth deadband + cubic expo."""
    norm = max(-1.0, min(1.0, raw / 32767.0))
    if invert:
        norm = -norm
    db = max(0.0, min(0.45, deadband))
    if abs(norm) <= db:
        shaped = 0.0
    else:
        u = math.copysign((abs(norm) - db) / (1.0 - db), norm)
        ex = max(0.0, min(0.80, expo))
        shaped = u * (1.0 - ex) + (u * u * u) * ex
    return max(1000, min(2000, int(round(1500.0 + shaped * 500.0))))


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


# Bench-only RC send gaps (--bench-gaps): the sender stops transmitting 0xCF54 for a fixed time so the
# ESP's two-stage failsafe can be exercised on a stand. Case matters: g = 500 ms, G = 1200 ms.
BENCH_GAP_KEYS = {"g": 500, "G": 1200}
BENCH_GAP_EXPECT = {500: "RC HOLD", 1200: "LINK_LOSS_DISARM"}
# After a gap ends, g/G are ignored for this long. A HELD key auto-repeats; without the lockout a new gap would
# start in the very iteration where the previous one ended and the gaps would chain into one long silence
# (the 05.12 stand test reached LINK_LOSS_DISARM that way instead of through G).
BENCH_GAP_COOLDOWN_S = 1.0


class BenchGap:
    """One-shot 'do not send RC' window on the monotonic clock. Inactive until start() is called.
    A new gap is refused while one is running AND for `cooldown_s` after it ended."""

    def __init__(self, cooldown_s: float = BENCH_GAP_COOLDOWN_S) -> None:
        self.until = float("-inf")  # "no gap yet": neither active nor in cooldown, whatever the clock value
        self.total_ms = 0
        self.cooldown_s = cooldown_s

    def refusal(self, now: float) -> str | None:
        """None if a gap may start now, else 'running' or 'cooldown'."""
        if self.active(now):
            return "running"
        if now < self.until + self.cooldown_s:
            return "cooldown"
        return None

    def start(self, now: float, ms: int) -> bool:
        """Begin a gap of `ms`; refused (False) while another is running or in its cooldown."""
        if self.refusal(now) is not None:
            return False
        self.until = now + ms / 1000.0
        self.total_ms = int(ms)
        return True

    def active(self, now: float) -> bool:
        return now < self.until

    def remaining_ms(self, now: float) -> int:
        return max(0, int(round((self.until - now) * 1000.0))) if self.active(now) else 0

    def cancel(self) -> None:
        self.until = float("-inf")  # also drops the cooldown (it is measured from `until`)


# --- Rate throttle (--throttle-rate) -------------------------------------------------------------------
# The spring-centred left stick CHANGES the throttle instead of setting it: centre = hold. The ESP still gets
# an ordinary throttle channel (1000..1850), so the firmware is untouched.
THR_RATE_MAX_US_S = 300.0       # full stick deflection = +-300 us/s
THR_RATE_DEADBAND = 0.10        # |stick| <= 10 % -> hold (outside it the rate is rescaled, so it is continuous)
THR_MIN_US = 1000
THR_MAX_US = 1850
THR_STEP_MIN_INTERVAL_S = 0.1   # w/s/W/S: at most one accepted step per 100 ms (shared by all four keys)
THR_STEP_KEYS = {"w": 10, "s": -10, "W": 50, "S": -50}
THR_MAX_DT_S = 0.1              # one integration step never covers more than 100 ms (laptop stall != throttle jump)


def throttle_stick_to_rate_us_s(raw: int, invert: bool = True) -> float:
    """Stick Y (-32767..+32767, up = negative on the GPW70) -> throttle rate in us/s, deadband 10 %."""
    norm = max(-1.0, min(1.0, raw / 32767.0))
    if invert:
        norm = -norm
    if abs(norm) <= THR_RATE_DEADBAND:
        return 0.0
    u = math.copysign((abs(norm) - THR_RATE_DEADBAND) / (1.0 - THR_RATE_DEADBAND), norm)
    return u * THR_RATE_MAX_US_S


def esp_m3_throttle_us(thr_us: float) -> float:
    """What the ESP outputs (crsf_t) in M3 once its slew has settled: the expo of flight_modes.hpp
    (target = 1000 + 1000 * (0.85 r + 0.15 r^2), r = (thr - 1000) / 1000). Checked against the 05.12 bench CSV
    (exact pairs 1134->1117, 1155->1135, 1175->1153, 1278->1248, 1351->1317, all within 0.4 us)."""
    r = max(0.0, min(1.0, (thr_us - 1000.0) / 1000.0))
    return 1000.0 + 1000.0 * (0.85 * r + 0.15 * r * r)


def sender_thr_for_esp_output(crsf_t_us: float, mode_id: int) -> float:
    """The throttle CHANNEL value that makes the ESP keep outputting `crsf_t_us`. In M3 that is the inverse of the
    expo (copying crsf_t itself would drop the throttle by ~30-40 us the moment it is sent); the other modes
    (M4 pass-through; M1/M2/M5 do not use this channel) are taken 1:1."""
    if mode_id != 3:
        return crsf_t_us
    v = max(0.0, min(1.0, (crsf_t_us - 1000.0) / 1000.0))
    return 1000.0 + 1000.0 * (-0.85 + math.sqrt(0.7225 + 0.6 * v)) / 0.3


def throttle_rate_freeze_reason(tx_ok: bool, telem: dict | None, telem_age_s: float) -> str | None:
    """LEVEL causes that freeze the target while they last (stick and keys are ignored)."""
    if not tx_ok:
        return "TX ERR"
    if telem is not None and telem_age_s < TELEM_FRESH_S and (int(telem["status_flags"]) & STATUS_RC_HOLD):
        return "RC HOLD"
    if telem is not None and telem_age_s < TELEM_FRESH_S and (int(telem["status_flags"]) & STATUS_TAKEOFF):
        # the ESP owns the throttle: the target FOLLOWS it, so an abort / hand-off to M3 never jumps. The hover calibration
        # (STATUS_AUTOCAL, always together with STATUS_TAKEOFF) is the same cause: RateThrottle / the HUD know "TAKEOFF" only.
        return "TAKEOFF"
    return None


def throttle_rate_sync_target(telem: dict | None, telem_age_s: float) -> float | None:
    """The target that matches the throttle the ESP is sending right now (telemetry crsf_t), None without fresh telemetry."""
    if telem is None or telem_age_s >= TELEM_FRESH_S:
        return None
    return sender_thr_for_esp_output(float(telem["crsf_t"]), int(telem["mode_id"]))


class RateThrottle:
    """Target throttle in us, 1000..1850. Kept as a float (small stick deflections accumulate), sent rounded.
    `frozen`: stick and keys are ignored and the value is held (RC HOLD / link loss / TX error)."""

    def __init__(self) -> None:
        self.target = float(THR_MIN_US)
        self.frozen = False
        self._last_step_t = float("-inf")

    def value(self) -> int:
        return int(round(self.target))

    @staticmethod
    def _clamp(v: float) -> float:
        return max(float(THR_MIN_US), min(float(THR_MAX_US), v))

    def reset(self) -> None:
        """KILL / disarm: back to 1000, and no longer frozen."""
        self.target = float(THR_MIN_US)
        self.frozen = False

    def freeze(self) -> None:
        self.frozen = True

    def thaw(self, sync_us: float | None) -> None:
        """End of a freeze: take over the throttle the ESP is sending (no jump); without it keep the frozen value."""
        if sync_us is not None:
            self.target = self._clamp(sync_us)
        self.frozen = False

    def integrate(self, rate_us_s: float, dt_s: float) -> None:
        if self.frozen:
            return
        dt = max(0.0, min(dt_s, THR_MAX_DT_S))
        self.target = self._clamp(self.target + rate_us_s * dt)

    def step(self, delta_us: int, now: float) -> bool:
        """Key step; refused (False) while frozen or when the previous accepted step is younger than 100 ms."""
        if self.frozen or now - self._last_step_t < THR_STEP_MIN_INTERVAL_S:
            return False
        self._last_step_t = now
        self.target = self._clamp(self.target + delta_us)
        return True

    def tick(self, *, dt_s: float, stick_rate_us_s: float, reset: bool, freeze_cause: str | None,
             link_loss_event: bool, sync_us: float | None) -> str | None:
        """One control tick (main loop, 50 Hz). Returns what happened: "reset" / "frozen" / "synced" / "kept" / None.
        - reset (KILL, disarm, ARM REJECTED) -> 1000 and unfrozen, whatever else is going on;
        - freeze_cause (RC HOLD, TX ERR: levels) or link_loss_event (one-shot) -> frozen: stick and keys are ignored and
          the target FOLLOWS the ESP (target := sync_us every tick, the ESP slides its throttle down during RC HOLD), so
          what goes on the wire is always what the ESP is outputting and nothing jumps when RC returns; without fresh
          telemetry (sync_us None) the frozen value is simply held;
        - when no level cause is left the target := sync_us once more and the stick/keys work again (without fresh
          telemetry the held value stays);
        - otherwise the stick integrates."""
        if reset:
            self.reset()
            return "reset"
        event = None
        if (freeze_cause is not None or link_loss_event) and not self.frozen:
            self.freeze()
            event = "frozen"
        if self.frozen:
            if freeze_cause is not None:
                if sync_us is not None:
                    self.target = self._clamp(sync_us)
                return event
            self.thaw(sync_us)
            return "synced" if sync_us is not None else "kept"
        self.integrate(stick_rate_us_s, dt_s)
        return None


# 3x5-pixel digits; one pixel = two terminal cells ("██"), so the glyph is 6 cells wide and 5 rows high.
_BIG_FONT = {
    "0": ("###", "#.#", "#.#", "#.#", "###"),
    "1": (".#.", "##.", ".#.", ".#.", "###"),
    "2": ("###", "..#", "###", "#..", "###"),
    "3": ("###", "..#", "###", "..#", "###"),
    "4": ("#.#", "#.#", "###", "..#", "..#"),
    "5": ("###", "#..", "###", "..#", "###"),
    "6": ("###", "#..", "###", "#.#", "###"),
    "7": ("###", "..#", "..#", "..#", "..#"),
    "8": ("###", "#.#", "###", "#.#", "###"),
    "9": ("###", "#.#", "###", "..#", "###"),
    "-": ("...", "...", "###", "...", "..."),
    " ": ("...", "...", "...", "...", "..."),
}
BIG_ROWS = 5
BIG_DIGIT_CELLS = 6      # 3 pixels x 2 cells
BIG_GAP_CELLS = 2


def render_big_number(text: str) -> list[str]:
    """`text` (digits, '-', ' ') -> BIG_ROWS equal-width strings."""
    rows = []
    for r in range(BIG_ROWS):
        parts = ["".join("██" if px == "#" else "  " for px in _BIG_FONT[ch][r]) for ch in text]
        rows.append((" " * BIG_GAP_CELLS).join(parts))
    return rows


def render_throttle_hud(target_us: int, hest_us: int | None, armed: bool, frozen: bool = False) -> list[str]:
    """Lines of the big-digit block: a label row + BIG_ROWS rows with the target throttle and hEst side by side.
    hEst is shown as '----' when it is unknown (0 / no fresh telemetry)."""
    tgt = render_big_number(f"{target_us:4d}")
    hest = render_big_number(f"{hest_us:4d}" if hest_us else "----")
    col_t, col_h = ("\033[1;31m" if frozen else "\033[1;32m" if armed else "\033[1;37m"), "\033[1;33m"
    sep = " " * 6
    head = " THR RATE  газ (ціль), мкс"                       # visible text of the label row
    pad = " " * max(1, 1 + len(tgt[0]) + len(sep) - len(head))  # so that "hEst" starts above the hEst digits
    lines = [" \033[1;36mTHR RATE\033[0m  газ (ціль), мкс" + pad + "hEst, мкс"]
    for a, b in zip(tgt, hest):
        lines.append(f" {col_t}{a}\033[0m{sep}{col_h}{b}\033[0m")
    return lines


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def hud_rows(line: str, cols: int) -> int:
    """Terminal rows a line occupies (wrapping at `cols`, ANSI sequences take no room)."""
    return max(1, -(-len(_ANSI_RE.sub("", line)) // max(1, cols)))


def compose_hud_frame(lines: list[str], prev_rows: int, cols: int) -> tuple[str, int]:
    """Multi-line HUD frame. Moves up over the previous frame (`prev_rows` rows, cursor sits at the end of its
    last row), redraws every line and clears whatever is left below. Returns (text, rows of this frame)."""
    up = f"\033[{prev_rows - 1}A" if prev_rows > 1 else ""
    body = "\n".join(f"{ln}\033[K" for ln in lines)
    return f"{up}\r{body}\033[J", sum(hud_rows(ln, cols) for ln in lines)


TELEM_FRESH_S = 0.5

# The ESP arms on a LEVEL: ARM channel >= 1700 and throttle < 1050 (flight_modes.hpp, "5. ARM state machine"), with no
# edge needed. After RC has been silent for > rc_disarm_gap_ms (800 ms, flight_pins.hpp) the ESP has disarmed itself
# (STAGE2), so the first packet after such an outage with ARM high and a low throttle would ARM it again at once.
TX_OUTAGE_REARM_GUARD_S = 0.8
ESP_ARM_THR_LIMIT_US = 1050


def rearm_guard_needed(armed: bool, link_ok: bool, tx_age_s: float, thr_us: int) -> bool:
    """True when the packet about to go out would re-arm an ESP that has disarmed itself during a TX outage:
    the sender still says `armed` (a sendto() failure no longer clears it), the previous send failed, nothing got
    through for >= 800 ms, and the throttle is low enough for the ESP to accept an ARM. In flight the throttle is
    above 1050, so the guard never fires there (and can never disarm a flying craft)."""
    return armed and not link_ok and tx_age_s >= TX_OUTAGE_REARM_GUARD_S and thr_us < ESP_ARM_THR_LIMIT_US


# --- gamepad loss -----------------------------------------------------------------------------------------------------
# The joystick node can vanish mid-flight (cable, battery, /dev/input/js0 re-created): read() then raises ENODEV / EIO
# (joydev) or returns EOF (a FIFO whose writer closed). The sender must NOT exit (the ESP would only see RC silence and
# disarm); it keeps sending, centres the sticks, slides the throttle down like the ESP's RC HOLD does, and re-opens the
# device once per second.
GAMEPAD_RETRY_S = 1.0
GAMEPAD_LOST_SLIDE_US_S = 150.0   # same slope as the ESP's RC HOLD (rc_hold_throttle_slide_us_per_s)
GAMEPAD_LOST_ERRNOS = (errno.ENODEV, errno.EIO)


def slide_throttle_down(value_us: float, dt_s: float) -> float:
    """Absolute-throttle mode while the gamepad is lost: -150 us/s from the last sent value, floor 1000."""
    return max(float(THR_MIN_US), value_us - GAMEPAD_LOST_SLIDE_US_S * max(0.0, min(dt_s, THR_MAX_DT_S)))


class GamepadLink:
    """The joystick device: reads events, notices that it is gone and re-opens it once per second.

    poll(now) -> (events, change): `events` are (value, ev_type, number) as read (ev_type keeps JS_EVENT_INIT);
    `change` is "lost" (read failed with ENODEV / EIO, or EOF = a zero-length read, which a live non-blocking joydev
    never returns), "regained" (the re-open succeeded AND a probe read proved the device is alive) or None. When both
    happen in one poll the net result "lost" wins. Opening a FIFO succeeds even when nobody writes to it, so a re-open
    only counts after the probe read returned data or EAGAIN, never EOF. Uses the module-level `os` at call time.
    """

    def __init__(self, path: str, retry_s: float = GAMEPAD_RETRY_S) -> None:
        self.path = path
        self.retry_s = retry_s
        self.fd: int | None = None
        self.lost = False
        self.next_retry = 0.0
        self._pending: list[bytes] = []   # the event the re-open probe consumed

    def open(self) -> None:
        self.fd = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK)

    def close(self) -> None:
        self._drop_fd()

    def _drop_fd(self) -> None:
        if self.fd is not None:
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = None

    def _mark_lost(self, now: float) -> None:
        self._drop_fd()
        self.lost = True
        self.next_retry = now + self.retry_s
        self._pending = []

    def _reopen(self) -> bool:
        try:
            fd = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK)
        except OSError:
            return False
        try:
            raw = os.read(fd, JS_EVENT_SIZE)
        except BlockingIOError:
            raw = None                    # open, nothing to say yet: alive
        except OSError:
            self._close_quietly(fd)
            return False
        if raw is not None and len(raw) == 0:  # EOF: no writer / dead node
            self._close_quietly(fd)
            return False
        self.fd = fd
        self._pending = [raw] if (raw is not None and len(raw) == JS_EVENT_SIZE) else []
        return True

    @staticmethod
    def _close_quietly(fd: int) -> None:
        try:
            os.close(fd)
        except OSError:
            pass

    def poll(self, now: float) -> tuple[list[tuple[int, int, int]], str | None]:
        events: list[tuple[int, int, int]] = []
        change: str | None = None
        if self.lost:
            if now < self.next_retry:
                return events, None
            self.next_retry = now + self.retry_s
            if not self._reopen():
                return events, None
            self.lost = False
            change = "regained"
        raws = self._pending
        self._pending = []
        while self.fd is not None:
            try:
                raw = os.read(self.fd, JS_EVENT_SIZE)
            except BlockingIOError:
                break
            except OSError as exc:
                if exc.errno in GAMEPAD_LOST_ERRNOS:
                    self._mark_lost(now)
                    change = "lost"
                    break
                raise
            if len(raw) == 0:
                self._mark_lost(now)
                change = "lost"
                break
            if len(raw) < JS_EVENT_SIZE:
                break
            raws.append(raw)
        for raw in raws:
            _, val, ev_type, num = struct.unpack(JS_EVENT_FMT, raw)
            events.append((val, ev_type, num))
        return events, change


def hover_cmd_block_reason(key: str, telem: dict | None, telem_age_s: float) -> str | None:
    """
    Sender-side mirror of the firmware calibration lock (`FlightModeManager::step`, `cal_locked`):
    SET_HOVER (`h`) / CLEAR_HOVER (`c`) are IGNORED while the ESP is ARMED in any mode except M3
    (i.e. M1/M2/M4/M5); allowed when disarmed in any mode, or armed in M3.

    Returns None if the key may be sent, else the HUD notice (`"h ignored in M1"`). The mode shown
    is the one the ESP reports (`mode_id`), not the requested one. Without FRESH telemetry
    (< `TELEM_FRESH_S`) the ESP state is unknown (and `h` needs its hover estimate anyway), so
    the key is refused too; the firmware lock remains the authoritative backstop.
    """
    if telem is None or telem_age_s >= TELEM_FRESH_S:
        return f"{key} ignored: no fresh telemetry"
    armed = bool(int(telem["status_flags"]) & STATUS_ARMED)
    mode_id = int(telem["mode_id"])
    if armed and mode_id != 3:
        return f"{key} ignored in M{mode_id}"
    return None


def takeoff_block_reason(telem: dict | None, telem_age_s: float, kill_latched: bool, gp_lost: bool, thr_us: int,
                         key: str = "t") -> str | None:
    """The [t] key and the --btn-takeoff gamepad button (and, with key="p", the [p] hover calibration, which has the same
    preconditions): None if the request may be sent, else the HUD notice.
    Needs: no KILL, a gamepad, FRESH telemetry, the ESP armed in M3 without RC HOLD, no take-off already running and a LOW throttle
    (what this sender is sending, < 1050 = the firmware's own limit). The firmware checks the rest (on the floor, sticks centred,
    tilt) and answers DENY:TAKEOFF."""
    if kill_latched:
        return f"{key} refused: KILL is latched"
    if gp_lost:
        return f"{key} refused: gamepad lost"
    if telem is None or telem_age_s >= TELEM_FRESH_S:
        return f"{key} refused: no fresh telemetry"
    sflags = int(telem["status_flags"])
    if not (sflags & STATUS_ARMED):
        return f"{key} refused: not armed (arm in M3 at minimum throttle first)"
    if sflags & STATUS_TAKEOFF:
        return f"{key} refused: take-off already running"
    if sflags & STATUS_RC_HOLD:
        return f"{key} refused: RC HOLD"
    mode_id = int(telem["mode_id"])
    if mode_id != 3:
        return f"{key} refused: ESP is in M{mode_id} (it starts from armed M3)"
    if thr_us >= 1050:
        return f"{key} refused: throttle {thr_us} is not low (< 1050)"
    return None


# Reasons after which the sender takes over the ESP's mode as its own request (the ESP is back in M3 and ignores the stale M1)
TAKEOFF_END_REASONS = ("TAKEOFF_TIMEOUT", "TAKEOFF_ABORT_STICKS", "TAKEOFF_ABORT_TILT", "TAKEOFF_ABORT_ALT_LOST",
                       "TAKEOFF_ABORT_USER", "TAKEOFF_ABORT_RC_HOLD", "CAL_TIMEOUT", "CAL_ABORT_HIGH", "CAL_RESULT_BAD")
# After these the ESP slides its throttle DOWN (300 us/s) and the craft is not supposed to stay up on a frozen target: in rate mode the
# target goes to 1000 (a held target >= the ESP value would CANCEL the slide in the firmware: "the pilot asks for more"). After a stick /
# M3 / RC HOLD abort the target stays where it was synced (the pilot has taken over at that throttle).
TAKEOFF_LAND_REASONS = ("TAKEOFF_TIMEOUT", "TAKEOFF_ABORT_ALT_LOST", "TAKEOFF_ABORT_TILT",
                        "CAL_TIMEOUT", "CAL_ABORT_HIGH", "CAL_RESULT_BAD")
TAKEOFF_NOTICES = {
    "TAKEOFF_START": "TAKEOFF: ramp started (ESP owns the throttle; roll/pitch/yaw stick, M3 button or KILL aborts)",
    "TAKEOFF_COMPLETE": "TAKEOFF DONE: M1 holds the height (0.40 m); M3 button = manual",
    "TAKEOFF_TIMEOUT": "TAKEOFF TIMEOUT: no height in 2.5 s at the ceiling -> M3, throttle sliding down (target 1000) - take over or land!",
    "TAKEOFF_ABORT_STICKS": "TAKEOFF ABORTED by the roll/pitch/yaw stick -> M3, manual at the throttle it had",
    "TAKEOFF_ABORT_TILT": "TAKEOFF ABORTED: tilt > 45 deg -> M3, throttle sliding down (target 1000)",
    "TAKEOFF_ABORT_ALT_LOST": "TAKEOFF ABORTED: altimeter lost -> M3, throttle sliding down (target 1000)",
    "TAKEOFF_ABORT_USER": "TAKEOFF ABORTED: M3 requested",
    "TAKEOFF_ABORT_RC_HOLD": "TAKEOFF ABORTED: RC HOLD (STAGE1 slides the throttle down)",
    "DENY_TAKEOFF": "TAKEOFF REFUSED by the ESP (must be on the floor < 0.10 m, throttle low, sticks centred, level)",
    "CAL_START": "AUTOCAL: ramp, then climb to 0.40 m and measure the hover throttle (~10-20 s; sticks / M3 button / KILL abort)",
    "CAL_COMPLETE": "AUTOCAL DONE: M1 holds 0.40 m on the measured hover (saved to NVS at disarm); M3 button = manual",
    "CAL_TIMEOUT": "AUTOCAL TIMEOUT: no steady hover found -> M3, throttle sliding down (target 1000) - take over or land!",
    "CAL_ABORT_HIGH": "AUTOCAL ABORTED: height > 0.62 m -> M3, throttle sliding down (target 1000)",
    "CAL_RESULT_BAD": "AUTOCAL ABORTED: the measured hover is out of the believable range -> M3, throttle sliding down (nothing saved)",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Chong-Fly M0-M5 Gamepad UDP Sender (`esp32_flight`)")
    parser.add_argument("--js", default="/dev/input/js0", help="Joystick device (default: /dev/input/js0)")
    parser.add_argument("--no-gamepad", action="store_true", help="Run in M0_SENSORS without gamepad (bench telemetry test)")
    parser.add_argument("--ip", default="192.168.4.1", help="ESP32-S3 IP (default: 192.168.4.1)")
    parser.add_argument("--port", type=int, default=4210, help="UDP port (default: 4210)")
    parser.add_argument("--cells", type=int, default=3,
                        help="Cell count (default 3: this drone's pack is always 3S; 0 = auto-detect LiHV 4.40 V/cell, latched, "
                             "which misreads a deeply discharged pack at start)")
    parser.add_argument("--hover-pwm", type=int, default=0, help="Pre-calibrated hover PWM (1120..1850 -> saved to ESP NVS; 0 = use NVS)")
    parser.add_argument("--clear-hover", action="store_true", help="Clear saved hover_cal_pwm in ESP32 RAM + NVS on startup")
    parser.add_argument("--alt-gain-1x", action="store_true", help="Use full 1.0x AltitudeHold gains (default: safe 0.5x)")
    parser.add_argument("--enable-auto", action="store_true", help="Allow entering M5 AUTO stub")
    parser.add_argument("--battery-mah", type=int, default=DEFAULT_CAPACITY_MAH,
                        help="Pack capacity for the consumed-mAh ladder (FC mAh counter): 60%% yellow + beep every 5 s, 70%% "
                             "LAND + continuous beeping, 80%% arm blocked; 0 = mAh ladder off. Default %(default)s = the EFFECTIVE capacity of this "
                             "pack (nominal 550; the 06.12 pack collapsed at 464 counted mAh)")
    parser.add_argument("--battery-r-mohm", type=float, default=DEFAULT_R_MOHM,
                        help="Pack internal resistance (whole pack, mOhm) for vcell_rest = (V + I*R)/cells. Too HIGH an R "
                             "delays the voltage alarms, lower is the safe side; 0 = no compensation (default: %(default)s)")
    parser.add_argument("--no-audio", action="store_true", help="Terminal bell only: do not start paplay/beep")
    parser.add_argument("--beep-sound", default=None, help="Sound file for paplay (default: a freedesktop alert sound if present)")

    parser.add_argument("--log", action="store_true", help="Write every valid 0xCF52 packet + gamepad state to logs/flight_<ts>.csv")
    parser.add_argument("--log-out", default=None, help="Explicit CSV path when --log is enabled")
    parser.add_argument("--duration", type=float, default=0.0, help="Optional auto-stop after N seconds (0 = until q/Ctrl+C)")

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
    parser.add_argument("--btn-hover", type=int, default=-1,
                        help="Gamepad button = the [h] key (save HOVER_EST, same rules; find the number with --inspect). "
                             "Default -1 = disabled")
    parser.add_argument("--btn-takeoff", type=int, default=-1,
                        help="Gamepad button = the [t] key (AUTO TAKE-OFF from armed M3 on the floor, same blocks; find the number "
                             "with --inspect). Default -1 = disabled")

    parser.add_argument("--axis-roll", type=int, default=2)
    parser.add_argument("--axis-pitch", type=int, default=3)
    parser.add_argument("--axis-thr", type=int, default=1)
    parser.add_argument("--axis-yaw", type=int, default=0)
    parser.add_argument("--yaw-deadband", type=float, default=0.08, help="Yaw stick deadband [0..0.45] (default: 0.08)")
    parser.add_argument("--yaw-expo", type=float, default=0.30, help="Yaw stick cubic expo [0..0.80] (default: 0.30)")
    parser.add_argument("--rp-deadband", type=float, default=0.04, help="Roll/Pitch stick deadband [0..0.45] (default: 0.04)")
    parser.add_argument("--rp-expo", type=float, default=0.0, help="Extra Roll/Pitch expo in sender (default: 0.0)")
    parser.add_argument("--inspect", action="store_true", help="Inspect gamepad buttons/axes without transmitting UDP")
    parser.add_argument("--bench-gaps", action="store_true",
                        help="BENCH ONLY (props off): keys g / G stop sending RC for 500 / 1200 ms to test the ESP RC failsafe "
                             "(off by default so it cannot be hit by accident in flight)")
    parser.add_argument("--throttle-rate", action="store_true",
                        help="RATE throttle: the left stick CHANGES the throttle (+-300 us/s, deadband 10 %%, centre = hold), "
                             "keys w/s = +-10 us, W/S = +-50 us (<= 1 per 100 ms), range 1000..1850, ARM only at 1000; "
                             "KILL / disarm -> 1000; RC HOLD / link loss / TX error FREEZE the target and, when over, "
                             "sync it to the throttle the ESP is sending. HUD: 'THR RATE' + big target/hEst digits")
    args = parser.parse_args()

    if args.btn_hover >= 0:
        taken = {"--kill-btn": args.kill_btn, "--arm-btn": args.arm_btn, "--btn-m0": args.btn_m0, "--btn-m1": args.btn_m1,
                 "--btn-m2": args.btn_m2, "--btn-m3": args.btn_m3, "--btn-m4": args.btn_m4, "--btn-combo": args.btn_combo}
        clash = [name for name, num in taken.items() if num == args.btn_hover]
        if clash:
            parser.error(f"--btn-hover {args.btn_hover} is already bound to {', '.join(clash)}: pick a free button (see --inspect)")
    if args.btn_takeoff >= 0:
        taken = {"--kill-btn": args.kill_btn, "--arm-btn": args.arm_btn, "--btn-m0": args.btn_m0, "--btn-m1": args.btn_m1,
                 "--btn-m2": args.btn_m2, "--btn-m3": args.btn_m3, "--btn-m4": args.btn_m4, "--btn-combo": args.btn_combo,
                 "--btn-hover": args.btn_hover}
        clash = [name for name, num in taken.items() if num == args.btn_takeoff]
        if clash:
            parser.error(f"--btn-takeoff {args.btn_takeoff} is already bound to {', '.join(clash)}: pick a free button (see --inspect)")

    gamepad: GamepadLink | None = None
    if not args.no_gamepad:
        if not os.path.exists(args.js):
            print(f"[ERR] Gamepad not found at {args.js}. Check `ls /dev/input/js*`.", file=sys.stderr)
            sys.exit(1)
        gamepad = GamepadLink(args.js)
        gamepad.open()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setblocking(False)

    csv_path: Path | None = None
    csv_file = None
    csv_writer: csv.DictWriter | None = None
    csv_rows_written = 0
    last_csv_flush = time.monotonic()
    if args.log and not args.inspect:
        ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        csv_path = Path(args.log_out) if args.log_out else (REPO_ROOT / "logs" / f"flight_{ts}.csv")
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_file = csv_path.open("w", encoding="utf-8", newline="")

    axes: dict[int, int] = {args.arm_axis: -32767}
    buttons: dict[int, int] = {}
    armed = False
    arm_axis_was_high = False
    kill_latched = False
    link_ok = True
    seq = 0

    req_mode = 0  # Boot in M0 SENSORS
    m4_combo_latched = False
    hover_cal_pwm = args.hover_pwm if (1120 <= args.hover_pwm <= 1850) else 0
    send_hover_cal_frames = 10 if (hover_cal_pwm > 0 and not args.clear_hover) else 0
    send_clear_hover_frames = 10 if args.clear_hover else 0

    telem: dict | None = None
    telem_last_rx = 0.0
    esp_was_armed = False
    prev_esp_kill = False
    arm_req_deadline = 0.0
    last_crit_bell = 0.0

    def _bell_out(text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()

    beeper = Beeper(_bell_out, audio=not args.no_audio, sound=args.beep_sound)
    cell_latch = CellLatch(args.cells)
    esp_boot_prev: tuple[int, float] | None = None    # (boot_count, uptime_s) of the previous telemetry frame
    esp_reboot_t: float | None = None                 # monotonic time the sender noticed the ESP rebooted mid-session
    esp_reboot_rst = ""                               # its reset reason
    notice_msg = ""
    notice_until = 0.0
    bench_gap = BenchGap()
    thr_rate: RateThrottle | None = RateThrottle() if (args.throttle_rate and not args.inspect) else None
    thr_prev_armed = False
    thr_last_t: float | None = None
    thr_ll_event = False          # the ESP counted a new RC gap > 200 ms (one-shot, consumed by the next tick)
    send_takeoff_frames = 0       # frames still to carry RC_FLAG_TAKEOFF after the [t] key / --btn-takeoff
    send_autocal_frames = 0       # frames still to carry RC_FLAG_AUTOCAL after the [p] key
    prev_esp_reason = ""          # edge detector for the take-off notices
    thr_follow_cause: str | None = None   # why the rate-throttle target follows the ESP this tick (HUD)
    thr_prev_follow_cause: str | None = None
    rearm_guard = False           # after a long TX outage: ARM held low until the ESP's telemetry says what state it is in
    rearm_guard_ok_t: float | None = None   # monotonic time of the first successful send after that outage
    prev_link_loss_total: int | None = None
    hud_prev_rows = 0
    gp_lost = False               # the joystick node is gone: sticks centred, throttle sliding down, re-open once per second
    gp_abs_thr = 0.0              # absolute-throttle mode: the throttle while it slides down
    gp_prev_t: float | None = None
    last_thr_us = THR_MIN_US      # what the previous tick sent (the slide starts from it), and its target height
    last_target_mm = 500

    def flash_notice(msg: str, sec: float = 3.0, bell: bool = True) -> None:
        nonlocal notice_msg, notice_until
        notice_msg = msg
        notice_until = time.monotonic() + sec
        if bell:
            sys.stdout.write("\a")
            sys.stdout.flush()

    def request_hover_save() -> None:
        """The [h] key and the --btn-hover gamepad button: save the firmware's hover estimate as hover_cal_pwm (-> NVS)."""
        nonlocal hover_cal_pwm, send_clear_hover_frames, send_hover_cal_frames
        blocked = hover_cmd_block_reason("h", telem, time.monotonic() - telem_last_rx)
        if blocked:
            flash_notice(blocked)  # local hover_cal_pwm / frame counters stay untouched
        elif 1120 <= int(telem["hover_est_pwm"]) <= 1850:
            hover_cal_pwm = int(telem["hover_est_pwm"])
            send_clear_hover_frames = 0
            send_hover_cal_frames = 10
            flash_notice(f"Saved HOVER_PWM = {hover_cal_pwm} us (sender -> NVS)!", bell=False)
        else:
            flash_notice("h REFUSED: no valid HOVER_EST - hold a steady M3 hover for 2 s (armed, 0.25-1.0 m, |vz|<0.08 m/s, "
                         "throttle within 20 us); the tether must be slack!", sec=5.0)

    def request_takeoff() -> None:
        """The [t] key and the --btn-takeoff gamepad button: auto take-off. The M1 request goes WITH the flag: after the hand-off the
        ESP is in M1 and must not find M3 requested (it would fall back at once)."""
        nonlocal send_takeoff_frames, req_mode, m4_combo_latched
        blocked = takeoff_block_reason(telem, time.monotonic() - telem_last_rx, kill_latched, gp_lost, last_thr_us)
        if blocked:
            flash_notice(blocked)
            return
        m4_combo_latched = False
        req_mode = 1
        send_takeoff_frames = TAKEOFF_FLAG_FRAMES
        flash_notice("TAKEOFF requested (M1 + take-off flag)", bell=False)

    def request_calibrate() -> None:
        """The [p] key: automatic hover calibration at 0.40 m (same start conditions as the take-off). The ESP climbs, holds, measures the
        hover throttle, applies it (RAM now, NVS at disarm) and hands over to M1. Needs a fresh telemetry saying armed M3 + low throttle."""
        nonlocal send_autocal_frames, send_takeoff_frames, req_mode, m4_combo_latched
        blocked = takeoff_block_reason(telem, time.monotonic() - telem_last_rx, kill_latched, gp_lost, last_thr_us, key="p")
        if blocked:
            flash_notice(blocked)
            return
        m4_combo_latched = False
        req_mode = 1
        send_takeoff_frames = 0         # one request at a time (the firmware would take AUTOCAL anyway when both rise together)
        send_autocal_frames = TAKEOFF_FLAG_FRAMES
        flash_notice("AUTOCAL requested (M1 + calibration flag): keep sticks centred, KILL aborts", bell=False)

    def request_mode_change(new_mode: int, via_combo: bool = False) -> None:
        nonlocal req_mode, m4_combo_latched, armed
        if args.no_gamepad and new_mode != 0:
            return
        esp_currently_armed = (
            telem is not None
            and (time.monotonic() - telem_last_rx) < 0.5
            and bool(int(telem["status_flags"]) & STATUS_ARMED)
        )
        if new_mode == 0 and (armed or esp_currently_armed):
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
        nonlocal armed, arm_req_deadline
        if args.no_gamepad:
            return
        thr_now = throttle_axis_to_us(axes.get(args.axis_thr, 32767))
        if not armed:
            if req_mode == 0:
                flash_notice("ARM BLOCKED in M0:SENSORS (select M3 or M1/M2)!")
                return
            if req_mode == 5:
                # The request survives KILL / disarm (the firmware keeps its mode too). M5 runs AltitudeHold: armed on the floor with
                # no lease it would hold the hover throttle for 1 s there (ALT_FAIL_HOLD_1S). It is entered in the air: [3] first.
                flash_notice("ARM BLOCKED: M5 is requested - M5 is for the air. Press [3], arm, take off with [t], then [5].", sec=5.0)
                return
            if kill_latched or not link_ok:
                return
            if thr_rate is not None:
                # rate throttle: ARM only when the throttle target sent to the ESP is exactly 1000
                if thr_rate.value() != THR_MIN_US:
                    flash_notice(f"ARM BLOCKED: throttle target {thr_rate.value()} > {THR_MIN_US} (lower with s/S or the stick)!")
                    return
                if throttle_stick_to_rate_us_s(axes.get(args.axis_thr, 0)) > 0.0:
                    flash_notice("ARM BLOCKED: throttle stick is pushed up (it would raise the throttle at once)!")
                    return
            elif thr_now >= 1050:
                return
            # Every arm check below needs the ESP's state: no fresh telemetry (< TELEM_FRESH_S) -> no arming at all
            if telem is None or (time.monotonic() - telem_last_rx) >= TELEM_FRESH_S:
                flash_notice("ARM BLOCKED: no telemetry", sec=4.0)
                return
            sflags = int(telem["status_flags"])
            if sflags & STATUS_KILL:
                flash_notice("ARM BLOCKED: ESP KILL latched! Lower thr & press [r].")
                return
            bat = assess_battery(float(telem["vbat_v"]), float(telem.get("amps_a", 0.0)), int(telem.get("mah", 0)),
                                 cell_latch.update(float(telem["vbat_v"])), args.battery_mah, args.battery_r_mohm)
            if bat.no_arm:
                flash_notice(f"ARM BLOCKED: battery {bat.describe()}!", sec=5.0)
                return
            if req_mode in (1, 2) and not (sflags & STATUS_HOVER_CAL):
                flash_notice("ARM BLOCKED: hover_pwm not calibrated! Fly M3 & press [h].")
                return
            armed = True
            arm_req_deadline = time.monotonic() + 0.30
            if thr_rate is not None:
                thr_rate.reset()  # the throttle starts from exactly 1000 at ARM
        else:
            armed = False

    stdin_fd: int | None = None
    old_tty = None
    if sys.stdin.isatty():
        stdin_fd = sys.stdin.fileno()
        old_tty = termios.tcgetattr(stdin_fd)
        tty.setcbreak(stdin_fd)

    print("=== Chong-Fly M0-M5 Flight Sender (`esp32_flight`, 50 Hz) ===")
    print("Laptop keys : [SPACE/k/ESC]=KILL | [r]=reset KILL | [0..5]=mode ('$'=M4 combo) | [h]=save HOVER_EST | [c]=clear HOVER_CAL (h/c only in M3 or disarmed) | [t]=AUTO TAKE-OFF (armed M3 on the floor, throttle low) | [p]=AUTO HOVER CALIBRATION at 0.40 m (same start) | [q]=quit")
    print(
        f"Gamepad btns: KILL={args.kill_btn}(Back/Select) | M0={args.btn_m0}(Start) M1={args.btn_m1} "
        f"M2={args.btn_m2} M3={args.btn_m3} M4={args.btn_combo}+{args.btn_m4} | ARM=RT(ax#{args.arm_axis}) | "
        f"HOVER-save={args.btn_hover if args.btn_hover >= 0 else 'off (--btn-hover N)'} | "
        f"TAKEOFF={args.btn_takeoff if args.btn_takeoff >= 0 else 'off (--btn-takeoff N)'} or key [t]"
    )
    if thr_rate is not None:
        print(f"THR RATE    : left stick = throttle RATE (+-{THR_RATE_MAX_US_S:.0f} us/s, deadband {THR_RATE_DEADBAND * 100:.0f} %, centre holds) | "
              f"[w/s]=+-10 [W/S]=+-50 us (<=1 per {THR_STEP_MIN_INTERVAL_S * 1000:.0f} ms) | {THR_MIN_US}..{THR_MAX_US} | "
              f"ARM only at {THR_MIN_US} | KILL/disarm -> {THR_MIN_US} | RC HOLD/link loss/TX ERR freeze, then sync to the ESP")
    if args.bench_gaps:
        print("BENCH GAPS  : [g]=no RC for 500 ms (expect RC HOLD) | [G]=no RC for 1200 ms (expect LINK_LOSS_DISARM) -- PROPS OFF ONLY")
    print(f"Stick curves: YAW deadband={args.yaw_deadband:.2f} expo={args.yaw_expo:.2f} | R/P deadband={args.rp_deadband:.2f} expo={args.rp_expo:.2f}")
    if csv_path is not None:
        print(f"CSV Logging : {csv_path} (flush 1 Hz)")
    print()

    t_start = time.monotonic()
    # Sender-side TX interval tracking (monotonic clock): separates sender stalls (laptop
    # scheduling/CPU) from losses/delays in Wi-Fi when compared with the ESP's `rc_gap_ms`.
    last_tx_ns: int | None = None
    tx_gap_max_ms: float | None = None   # max gap between own RC sends since the last CSV row
    try:
        next_tick = time.monotonic()
        last_print = 0.0
        while True:
            now = time.monotonic()
            if args.duration > 0 and (now - t_start) >= args.duration:
                break

            # 1. Drain gamepad events (a vanished device is NOT fatal: see GamepadLink / "GAMEPAD LOST")
            last_pressed_btns = []
            gp_dt = 0.0 if gp_prev_t is None else min(max(0.0, now - gp_prev_t), THR_MAX_DT_S)
            gp_prev_t = now
            if gamepad is not None:
                gp_events, gp_change = gamepad.poll(now)
                if gp_change == "regained":
                    gp_lost = False
                    if thr_rate is None and armed:
                        # absolute throttle: the stick would make the throttle JUMP from the slid-down value to wherever it
                        # is now. ARM is dropped instead; the pilot re-arms with RT and the stick at the bottom.
                        armed = False
                        flash_notice("GAMEPAD BACK: DISARMED (the absolute throttle would jump) - lower the stick, re-arm with RT!")
                    else:
                        flash_notice(f"GAMEPAD BACK: sticks active again, throttle continues from {last_thr_us}")
                for val, ev_type, num in gp_events:
                    base_type = ev_type & ~JS_EVENT_INIT
                    # JS_EVENT_INIT = the device's CURRENT state, replayed after open(): it updates axes / buttons /
                    # arm_axis_was_high only and fires NO action (RT held while the gamepad comes back must not toggle ARM)
                    is_init = bool(ev_type & JS_EVENT_INIT)
                    if base_type == JS_EVENT_AXIS:
                        axes[num] = val
                        if not args.inspect and num == args.arm_axis:
                            is_high = val > 16000
                            if is_high and not arm_axis_was_high and not is_init:
                                try_toggle_arm()
                            arm_axis_was_high = is_high
                    elif base_type == JS_EVENT_BUTTON:
                        prev = buttons.get(num, 0)
                        buttons[num] = val
                        if val == 1 and prev == 0 and not is_init:
                            last_pressed_btns.append(num)
                            if not args.inspect:
                                if num == args.kill_btn:
                                    kill_latched = True
                                    armed = False
                                    flash_notice("GAMEPAD KILL LATCHED! (press [r] at min thr to reset)")
                                elif args.arm_btn >= 0 and num == args.arm_btn:
                                    try_toggle_arm()
                                elif args.btn_hover >= 0 and num == args.btn_hover:
                                    request_hover_save()
                                elif args.btn_takeoff >= 0 and num == args.btn_takeoff:
                                    request_takeoff()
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
                                elif num == args.btn_combo and buttons.get(args.btn_m4, 0) == 1:
                                    # Bidirectional combo: also works if Y was pressed ms before LB!
                                    request_mode_change(4, via_combo=True)
                if gp_change == "lost":
                    gp_lost = True
                    gp_abs_thr = float(last_thr_us)
                    axes.clear()                       # nothing a dead stick said before can still act
                    axes[args.arm_axis] = -32767
                    buttons.clear()
                    arm_axis_was_high = False
                    flash_notice(f"GAMEPAD LOST: sticks centred, throttle sliding down {GAMEPAD_LOST_SLIDE_US_S:.0f} us/s, "
                                 f"keyboard works, re-opening {args.js} every {GAMEPAD_RETRY_S:.0f} s!", sec=5.0)

            # 2. Laptop keyboard controls
            if stdin_fd is not None:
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
                    elif ch_in == "$":
                        request_mode_change(4, via_combo=True)
                    elif ch_in == "4":
                        request_mode_change(4, via_combo=False)
                    elif ch_in in ("h", "H"):
                        request_hover_save()
                    elif ch_in in ("t", "T"):
                        request_takeoff()
                    elif ch_in in ("p", "P"):
                        request_calibrate()
                    elif ch_in in ("c", "C"):
                        blocked = hover_cmd_block_reason("c", telem, time.monotonic() - telem_last_rx)
                        if blocked:
                            flash_notice(blocked)
                        else:
                            hover_cal_pwm = 0
                            send_hover_cal_frames = 0
                            send_clear_hover_frames = 10
                            flash_notice("Cleared HOVER_CAL (RAM + NVS)!", bell=False)
                    elif args.bench_gaps and ch_in in BENCH_GAP_KEYS:
                        gap_req_ms = BENCH_GAP_KEYS[ch_in]
                        if kill_latched:
                            flash_notice("GAP TEST refused: KILL is latched", bell=False)
                        elif bench_gap.start(time.monotonic(), gap_req_ms):
                            flash_notice(f"GAP TEST {gap_req_ms} мс: RC not sent, expect {BENCH_GAP_EXPECT[gap_req_ms]}",
                                         sec=3.0, bell=False)
                        elif bench_gap.refusal(time.monotonic()) == "cooldown":
                            flash_notice(f"GAP TEST locked for {BENCH_GAP_COOLDOWN_S:.0f} s after the last gap (key auto-repeat guard)",
                                         bell=False)
                        else:
                            flash_notice(f"GAP TEST already running ({bench_gap.total_ms} мс)", bell=False)
                    elif thr_rate is not None and ch_in in THR_STEP_KEYS:
                        thr_rate.step(THR_STEP_KEYS[ch_in], time.monotonic())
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

            # 3. Compute current gamepad channels & transmit 31-byte FlightRcUdpPacket (0xCF54)
            # rate mode: a throttle axis that has not reported yet means "centre" (rate 0), not "stick down"
            raw_thr_axis = axes.get(args.axis_thr, 0 if thr_rate is not None else 32767)
            if thr_rate is not None:
                tnow = time.monotonic()
                thr_dt = 0.0 if thr_last_t is None else tnow - thr_last_t
                thr_last_t = tnow
                telem_age = tnow - telem_last_rx
                # reset to 1000 ONLY on KILL and on armed -> disarmed (RT, ESP DISARMED incl. LINK_LOSS_DISARM / tilt,
                # ARM REJECTED); a TX error freezes the target instead (and no longer touches `armed` at all)
                thr_reset = kill_latched or (thr_prev_armed and not armed)
                thr_prev_armed = armed
                thr_follow_cause = throttle_rate_freeze_reason(link_ok, telem, telem_age)
                thr_event = thr_rate.tick(
                    dt_s=thr_dt,
                    stick_rate_us_s=(-GAMEPAD_LOST_SLIDE_US_S if gp_lost else throttle_stick_to_rate_us_s(raw_thr_axis)),
                    reset=thr_reset,
                    freeze_cause=thr_follow_cause,
                    link_loss_event=thr_ll_event,
                    sync_us=throttle_rate_sync_target(telem, telem_age),
                )
                thr_ll_event = False
                # the take-off follow is shown by the "THR RATE FOLLOW" tag and by the take-off notices (START / DONE / ABORT):
                # the generic THR RATE notices must not paint over them
                if thr_event == "frozen":
                    if thr_follow_cause != "TAKEOFF":
                        flash_notice(f"THR RATE: target FROZEN at {thr_rate.value()} (RC link problem)", bell=False)
                elif thr_event == "synced":
                    if thr_prev_follow_cause != "TAKEOFF":
                        flash_notice(f"THR RATE: target synced to the ESP throttle: {thr_rate.value()}", bell=False)
                elif thr_event == "kept":
                    if thr_prev_follow_cause != "TAKEOFF":
                        flash_notice(f"THR RATE: unfrozen, no fresh telemetry - target kept at {thr_rate.value()}", bell=False)
                thr_prev_follow_cause = thr_follow_cause
            if kill_latched:
                send_takeoff_frames = 0
                send_autocal_frames = 0
                roll, pitch, thr, yaw = 1500, 1500, 1000, 1500
                aux1 = 1000
                flags = RC_FLAG_KILL
            else:
                roll = axis_to_us(axes.get(args.axis_roll, 0), deadband=args.rp_deadband, expo=args.rp_expo)
                pitch = axis_to_us(axes.get(args.axis_pitch, 0), deadband=args.rp_deadband, expo=args.rp_expo, invert=True)
                yaw = axis_to_us(axes.get(args.axis_yaw, 0), deadband=args.yaw_deadband, expo=args.yaw_expo)
                if thr_rate is not None:
                    thr = thr_rate.value()             # lost gamepad: tick() above slides it down (a freeze still wins)
                elif gp_lost:
                    gp_abs_thr = slide_throttle_down(gp_abs_thr, gp_dt)
                    thr = int(round(gp_abs_thr))
                else:
                    thr = throttle_axis_to_us(raw_thr_axis)
                if gp_lost:
                    roll = pitch = yaw = 1500
                tx_age_s = 0.0 if last_tx_ns is None else (time.monotonic_ns() - last_tx_ns) / 1e9
                if not rearm_guard and rearm_guard_needed(armed, link_ok, tx_age_s, thr):
                    rearm_guard = True
                    rearm_guard_ok_t = None
                    flash_notice(f"TX OUTAGE {tx_age_s:.1f} s: ARM held low until the ESP reports its state (it may have disarmed)!")
                aux1 = 1900 if (armed and not rearm_guard) else 1000
                flags = 0
                if m4_combo_latched and req_mode == 4:
                    flags |= RC_FLAG_M4_COMBO
                if args.alt_gain_1x:
                    flags |= RC_FLAG_ALT_GAIN_1X
                if args.enable_auto:
                    flags |= RC_FLAG_ENABLE_AUTO
                if send_takeoff_frames > 0:
                    flags |= RC_FLAG_TAKEOFF
                    send_takeoff_frames -= 1
                if send_autocal_frames > 0:
                    flags |= RC_FLAG_AUTOCAL
                    send_autocal_frames -= 1
                if send_clear_hover_frames > 0:
                    flags |= RC_FLAG_CLEAR_HOVER
                    send_clear_hover_frames -= 1
                elif send_hover_cal_frames > 0 and hover_cal_pwm > 0:
                    flags |= RC_FLAG_SET_HOVER
                    send_hover_cal_frames -= 1

            if kill_latched:
                bench_gap.cancel()  # a KILL must never wait for a bench gap to expire
            gap_now = time.monotonic()
            gap_active = bench_gap.active(gap_now)
            # M1/M2 read the target height from the throttle stick: a lost gamepad must not make it step down, so it is held
            target_mm = last_target_mm if gp_lost else throttle_axis_to_target_mm(raw_thr_axis)
            last_target_mm = target_mm
            last_thr_us = thr
            channels = [roll, pitch, thr, yaw, aux1, 1900, 1000, 1000]
            client_ts_us = (time.monotonic_ns() // 1000) & 0xFFFFFFFF

            if not args.inspect and not gap_active:
                pkt = pack_flight_rc(seq, client_ts_us, channels, req_mode, flags, hover_cal_pwm, target_mm)
                try:
                    sock.sendto(pkt, (args.ip, args.port))
                    tx_ns = time.monotonic_ns()
                    if last_tx_ns is not None:
                        gap_ms = (tx_ns - last_tx_ns) / 1e6
                        if tx_gap_max_ms is None or gap_ms > tx_gap_max_ms:
                            tx_gap_max_ms = gap_ms
                    last_tx_ns = tx_ns
                    if rearm_guard and rearm_guard_ok_t is None:
                        rearm_guard_ok_t = tx_ns / 1e9
                    link_ok = True
                    seq += 1
                except OSError:
                    # `armed` is NOT touched: the sender keeps trying with the same ARM state, the ESP's failsafe acts
                    # (RC HOLD, DISARM after 800 ms) and the telemetry brings `armed` back in line ("ESP DISARMED")
                    link_ok = False

            # 4. Drain incoming 282-byte FlightTelemUdpPacket (0xCF52) & write CSV rows if --log
            gp_btns_str = "|".join(str(k) for k, v in sorted(buttons.items()) if v == 1)
            gp_rt_val = 1 if axes.get(args.arm_axis, -32767) > 16000 else 0
            while True:
                try:
                    raw, _ = sock.recvfrom(512)
                except (BlockingIOError, OSError):
                    break
                rx_mono_us = time.monotonic_ns() // 1000
                parsed = decode_telem(raw, rx_mono_us)
                if parsed is not None:
                    telem = parsed
                    now_rx = time.monotonic()
                    telem_last_rx = now_rx
                    boot_now = (int(parsed.get("boot_count", 0)), float(parsed.get("uptime_s", 0.0)))
                    if esp_boot_prev is not None and (boot_now[0] != esp_boot_prev[0] or boot_now[1] + 1.0 < esp_boot_prev[1]):
                        # ESP rebooted while the sender was running (supply glitch, brownout, panic, ...): shout, whatever the reason
                        esp_reboot_t = now_rx
                        esp_reboot_rst = str(parsed.get("reset_reason", "UNKNOWN"))
                        beeper.silence("esp_reboot")
                        flash_notice(f"ESP REBOOTED mid-session (rst={esp_reboot_rst}, boot {esp_boot_prev[0]}->{boot_now[0]})!", sec=8.0)
                    esp_boot_prev = boot_now
                    sflags_rx = int(parsed["status_flags"])
                    esp_armed = bool(sflags_rx & STATUS_ARMED)
                    esp_kill = bool(sflags_rx & STATUS_KILL)

                    if parsed["reason"] == "AUTO_LEASE_EXPIRED" and req_mode == 5:
                        # M5 asked, no lease yet: the firmware answers M2 + AUTO_LEASE_EXPIRED in the SAME 20 ms step, and the Pi's brain
                        # (edge/flight_link) starts leasing only after it sees that very frame. Copying the ESP's M2 into the request
                        # here would cancel M5 one frame later, so it could never be held. Keep asking; [2]/[3] or a stick move leave M5.
                        if parsed["reason"] != prev_esp_reason:
                            flash_notice("M5 requested, waiting for a lease from the brain (flight_link --auto)... [2]/[3] cancels", sec=4.0, bell=False)
                    elif parsed["reason"] in ("ALT_FAIL_FALLBACK_M3", "STICK_OVERRIDE_TO_M2", "AUTO_LEASE_EXPIRED"):
                        req_mode = int(parsed["mode_id"])
                    # take-off outcomes: on the EDGE only (a level sync would let one stale frame cancel a new request, and the
                    # firmware aborts a take-off whose request has fallen back to M3)
                    reason_now = str(parsed["reason"])
                    if reason_now != prev_esp_reason:
                        if reason_now in TAKEOFF_END_REASONS:
                            req_mode = int(parsed["mode_id"])
                            send_takeoff_frames = 0
                            send_autocal_frames = 0
                        if reason_now in TAKEOFF_LAND_REASONS and thr_rate is not None:
                            thr_rate.reset()          # throttle target -> 1000: lets the ESP's slide-down run (see TAKEOFF_LAND_REASONS)
                        if reason_now in TAKEOFF_NOTICES:
                            flash_notice(TAKEOFF_NOTICES[reason_now], sec=6.0 if reason_now in TAKEOFF_END_REASONS else 3.0,
                                         bell=reason_now in TAKEOFF_END_REASONS or reason_now == "DENY_TAKEOFF")
                        prev_esp_reason = reason_now

                    # Sync local ARM / KILL state with actual ESP32 telemetry so drone never auto-rearms!
                    if esp_kill:
                        armed = False
                        if not prev_esp_kill:
                            kill_latched = True
                            flash_notice(f"ESP KILL LATCHED ({parsed['reason']})! Lower thr & press [r].")
                    elif armed and not esp_armed:
                        if esp_was_armed:
                            armed = False
                            flash_notice(f"ESP DISARMED ({parsed['reason']})! Re-arm with RT at min thr.")
                        elif now_rx > arm_req_deadline:
                            armed = False
                            flash_notice(f"ARM REJECTED BY ESP ({parsed['reason']})!")

                    esp_was_armed = esp_armed
                    prev_esp_kill = esp_kill
                    if rearm_guard and rearm_guard_ok_t is not None and rx_mono_us / 1e6 > rearm_guard_ok_t:
                        rearm_guard = False       # `armed` above already follows what the ESP says
                        rearm_guard_ok_t = None

                    if thr_rate is not None:
                        # every RC gap > 200 ms the ESP counted (also one too short to be seen as RC HOLD) freezes the target for
                        # a tick and syncs it to the ESP's throttle - it does NOT reset it. The first packet only sets the
                        # baseline; a counter that went DOWN means an ESP reboot.
                        ll_now = int(parsed.get("link_loss_total", 0))
                        if prev_link_loss_total is not None and ll_now > prev_link_loss_total:
                            thr_ll_event = True
                        prev_link_loss_total = ll_now

                    if csv_file is not None:
                        csv_row = dict(parsed)
                        csv_row["gp_thr_us"] = thr
                        csv_row["gp_yaw_us"] = yaw
                        csv_row["gp_pitch_us"] = pitch
                        csv_row["gp_roll_us"] = roll
                        csv_row["gp_btns"] = gp_btns_str
                        csv_row["gp_rt"] = gp_rt_val
                        csv_row["gp_lost"] = 1 if gp_lost else 0
                        csv_row["kill_latched"] = 1 if (kill_latched or esp_kill) else 0
                        csv_row["req_mode"] = req_mode
                        # Max interval between own RC sends since the previous row (monotonic clock);
                        # empty if no send happened in between. host_epoch_s = wall clock (aligns with ping -D).
                        csv_row["tx_gap_ms"] = "" if tx_gap_max_ms is None else round(tx_gap_max_ms, 3)
                        csv_row["host_epoch_s"] = round(time.time(), 6)
                        if args.bench_gaps:
                            csv_row["bench_gap_ms"] = bench_gap.total_ms if bench_gap.active(time.monotonic()) else 0
                        tx_gap_max_ms = None
                        if csv_writer is None:
                            csv_writer = csv.DictWriter(csv_file, fieldnames=list(csv_row.keys()))
                            csv_writer.writeheader()
                        csv_writer.writerow(csv_row)
                        csv_rows_written += 1

            if csv_file is not None and (now - last_csv_flush) >= 1.0:
                csv_file.flush()
                last_csv_flush = now

            # 5. Render live HUD at ~7 Hz (ARMED / KILL driven directly by fresh ESP32 telemetry!)
            if args.inspect and last_pressed_btns:
                tags = [f"{b}{' (KILL_BTN)' if b == args.kill_btn else ''}" for b in last_pressed_btns]
                print(f"\n[INSPECT] Pressed button(s): {', '.join(tags)}")

            now = time.monotonic()
            if now - last_print >= 0.14:
                last_print = now
                if args.inspect:
                    active_b = [k for k, v in sorted(buttons.items()) if v == 1]
                    print(f"\r[INSPECT] AXES={axes} | HELD_BTNS={active_b}       ", end="", flush=True)
                else:
                    telem_fresh = (now - telem_last_rx) < 0.5 and (telem is not None)
                    if not link_ok:
                        st = "\033[1;31mTX ERR \033[0m"
                    elif not telem_fresh or telem is None:
                        st = "\033[1;31mKILL|NT\033[0m" if kill_latched else "\033[1;33mNO TEL \033[0m"
                    else:
                        sflags_hud = int(telem["status_flags"])
                        if (sflags_hud & STATUS_KILL) or kill_latched:
                            st = "\033[1;31mKILL!!!\033[0m"
                        elif sflags_hud & STATUS_RC_HOLD:
                            st = "\033[1;33mRC HOLD\033[0m"
                        elif sflags_hud & STATUS_AUTOCAL:
                            st = "\033[1;36mAUTOCAL\033[0m"
                        elif sflags_hud & STATUS_TAKEOFF:
                            st = "\033[1;36mTAKEOFF\033[0m"
                        elif not (sflags_hud & STATUS_LINK_OK):
                            st = "\033[1;31mRC LOSS\033[0m"
                        elif sflags_hud & STATUS_ARMED:
                            st = "\033[1;32mARMED  \033[0m"
                        elif armed:
                            st = "\033[1;33mARM REQ\033[0m"
                        else:
                            st = "DISARM "

                    if telem_fresh and telem is not None:
                        m_id = int(telem["mode_id"])
                        esp_m = MODE_NAMES.get(m_id, f"M{m_id}")
                        rsn = REASON_SHORT.get(str(telem["reason"]), str(telem["reason"]))
                        sflags = int(telem["status_flags"])
                        esp_armed_now = bool(sflags & STATUS_ARMED)
                        vbat = float(telem["vbat_v"])
                        bat = assess_battery(vbat, float(telem.get("amps_a", 0.0)), int(telem.get("mah", 0)),
                                             cell_latch.update(vbat), args.battery_mah, args.battery_r_mohm)
                        bat_s = f"{vbat:5.2f}V({bat.vcell:4.2f}V)" if bat.cells > 0 else f"{vbat:4.2f}V"
                        if bat.cells > 0 and bat.amps >= 1.0:
                            bat_s += f"[rest {bat.vcell_rest:4.2f}]"
                        if bat.mah_pct is not None:
                            bat_s += f" {bat.mah}mAh={bat.mah_pct:.0f}%"
                        alt_s = f"z={telem['alt_height_m']:4.2f}m"
                        hest = int(telem["hover_est_pwm"])
                        hcal = int(telem["hover_cal_pwm"])
                        if sflags & STATUS_HOVER_CAL:
                            hsrc = "NVS" if (sflags & STATUS_HOVER_NVS) else "sender"
                            h_s = f"hCal={hcal}({hsrc})" + (f"/{hest}" if hest else "")
                        else:
                            h_s = "hCal=-" + (f"/{hest}" if hest else "")

                        loss_tot = int(telem.get("link_loss_total", 0))
                        loss_arm = int(telem.get("link_loss_while_armed", 0))
                        gap_max = int(telem.get("max_rc_gap_ms", 0))
                        gap_1s = int(telem.get("max_rc_gap_1s_ms", 0))
                        rssi = int(telem.get("wifi_rssi_dbm", -127))
                        rssi_s = f"{rssi}dBm" if rssi > -127 else "N/A"
                        rst_s = str(telem.get("reset_reason", "UNKNOWN"))
                        up_s = int(float(telem.get("uptime_s", 0.0)))
                        loss_str = f"{loss_tot}({loss_arm})" if loss_arm > 0 else f"{loss_tot}"
                        rf_s = f"loss={loss_str} gap={gap_max}ms(1s:{gap_1s}) RSSI={rssi_s} rst={rst_s} up={up_s}s"

                        alerts = ""
                        # ESP supply alarm. Banner: stays red while the ESP's current boot started with a BROWNOUT, or the
                        # sender saw the ESP reboot mid-session (any reason: the 06.12 crash was a POWERON, not a BROWNOUT).
                        # Beeping is bounded (the reset reason is sticky for the whole boot): 1/s for 30 s of ESP uptime after a
                        # BROWNOUT boot, or for 30 s after the sender noticed the reboot.
                        reboot_recent = esp_reboot_t is not None and (now - esp_reboot_t) < ESP_RESET_BEEP_S
                        brownout_boot = rst_s == "BROWNOUT"
                        if brownout_boot or esp_reboot_t is not None:
                            what = f"RST:{rst_s}" if brownout_boot else f"ESP REBOOTED mid-session, rst={esp_reboot_rst}"
                            alerts += f" \033[1;41m [{what}: ESP POWER LOST - check 5V/GND, capacitor, battery!] \033[0m"
                        elif rst_s in ("PANIC", "INT_WDT", "TASK_WDT", "WDT", "PWR_GLITCH", "CPU_LOCKUP"):
                            alerts += f" \033[1;33m[RST:{rst_s}]\033[0m"
                        if reboot_recent or (brownout_boot and up_s < ESP_RESET_BEEP_S):
                            beeper.pulse("esp_reboot", ESP_RESET_BEEP_PERIOD_S, now)
                        if sflags & STATUS_RC_HOLD:
                            alerts += " \033[1;33m!!! RC HOLD: no RC from sender, craft levelled, throttle sliding !!!\033[0m"
                            if now - last_crit_bell >= 0.8:
                                last_crit_bell = now
                                sys.stdout.write("\a")
                        if sflags & (STATUS_ALT_FAIL_HOLD | STATUS_ALT_FAIL_MANUAL):
                            alerts += " \033[1;31m!!! ALT FAIL — MANUAL !!!\033[0m"
                            if now - last_crit_bell >= 0.8:
                                last_crit_bell = now
                                sys.stdout.write("\a")
                        # Battery alarms (battery_monitor.py): LAND + continuous beeping only while armed; the warn beep (every 5 s)
                        # runs on every level that is not LAND-while-armed.
                        if bat.land and esp_armed_now:
                            alerts += f" \033[1;31m!!! СІДАЙ ЗАРАЗ: {'; '.join(bat.reasons)} !!!\033[0m"
                            beeper.pulse("bat", BEEP_CONTINUOUS_PERIOD_S, now)
                        elif bat.no_arm:
                            alerts += f" \033[1;31m[NO-ARM: {'; '.join(bat.reasons)}]\033[0m"
                            beeper.pulse("bat", BEEP_WARN_PERIOD_S, now)
                        elif bat.warn:
                            alerts += f" \033[1;33m[LOW BAT: {'; '.join(bat.reasons)}]\033[0m"
                            beeper.pulse("bat", BEEP_WARN_PERIOD_S, now)
                        else:
                            beeper.silence("bat")
                        mode_hud = f"{esp_m}({rsn})"
                    else:
                        mode_hud = f"REQ:{MODE_NAMES.get(req_mode, '?')}(WAIT_TELEM)"
                        bat_s = "VBAT=N/A"
                        alt_s = "z=N/A"
                        h_s = f"hCal={hover_cal_pwm}(sender)" if hover_cal_pwm else "hCal=-"
                        rf_s = "loss=- gap=- RSSI=N/A rst=- up=-"
                        alerts = ""

                    note = f" | \033[1;33m{notice_msg}\033[0m" if now < notice_until else ""
                    if gp_lost:
                        note += " | \033[1;41m GAMEPAD LOST \033[0m"
                    if bench_gap.active(now):
                        note += f" | \033[1;45m GAP TEST {bench_gap.total_ms} мс (ще {bench_gap.remaining_ms(now)} мс) \033[0m"
                    thr_tag = ("" if thr_rate is None else
                               "\033[1;36mTHR RATE FOLLOW\033[0m " if (thr_rate.frozen and thr_follow_cause == "TAKEOFF") else
                               "\033[1;33mTHR RATE FROZEN\033[0m " if thr_rate.frozen else "\033[1;36mTHR RATE\033[0m ")
                    hud_line = (
                        f"[{st}] {mode_hud:<20} | {thr_tag}T={thr:4d} R={roll:4d} P={pitch:4d} Y={yaw:4d} | "
                        f"{alt_s} {h_s} {bat_s} | {rf_s}{alerts}{note}"
                    )
                    if thr_rate is None:
                        print(f"\r{hud_line}\033[K", end="", flush=True)
                    else:
                        hest_big = int(telem["hover_est_pwm"]) if (telem_fresh and telem is not None) else 0
                        frame, hud_prev_rows = compose_hud_frame(
                            [hud_line] + render_throttle_hud(
                                thr, hest_big,
                                armed or (telem_fresh and telem is not None and bool(int(telem["status_flags"]) & STATUS_ARMED)),
                                frozen=thr_rate.frozen),
                            hud_prev_rows, shutil.get_terminal_size((200, 24)).columns)
                        print(frame, end="", flush=True)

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
        if old_tty is not None and stdin_fd is not None:
            termios.tcsetattr(stdin_fd, termios.TCSADRAIN, old_tty)
        if gamepad is not None:
            gamepad.close()
        beeper.close()
        if csv_file is not None:
            csv_file.flush()
            csv_file.close()
        sock.close()
        if args.inspect:
            print("\nInspect stopped.")
        else:
            print("\nStopped safely (DISARM/KILL sent).")
            if csv_path is not None:
                print(f"CSV log saved: {csv_path} ({csv_rows_written} frames)")


if __name__ == "__main__":
    main()
