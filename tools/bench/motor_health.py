#!/usr/bin/env python3
"""
tools/bench/motor_health.py
===========================
Detailed low-throttle & commutation health diagnostics for `chong-fly` brushless
motors over Betaflight USB MSP (read-only FC config + `MSP_SET_MOTOR`, no arming,
zero Betaflight CLI/EEPROM writes).

Reuses `MspClient`, `SafetyGuard`, and voltage/port helpers directly from
`tools/bench/motortest.py`.

Diagnostic suite:
  1. Startup reliability: 5x (1000 -> motor_idle_us) — time to first valid eRPM & failed starts
  2. Steps UP: 1040..1120 (step 5 us) + 1150, 1200, 1300 (capped to 1250 with --props), 3 s/step
  3. Steps DOWN: 1200 -> 1040 (step 5 us) — lock-up threshold, dropout-down threshold & hysteresis
  4. Coast-down: 1200 -> 1000 — decay curve to <1500 mech RPM & coast-down time (<50 ms all => damped-light invalid)
  5. All motors together: idle_us and idle_us+10 us for 10 s each — shared-rail/idle stability
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from motortest import (  # noqa: E402
    MAX_START_VCELL,
    MIN_RUN_VCELL,
    MIN_START_VCELL,
    MOTOR_META,
    MspClient,
    SafetyGuard,
    decode_arm_flags,
    find_betaflight_port,
)

MOTOR_LABELS: dict[int, str] = {
    1: "M1 RR",
    2: "M2 FR",
    3: "M3 RL",
    4: "M4 FL",
}
MOTOR_COLORS: dict[int, str] = {
    1: "#2a78d6",
    2: "#1baf7a",
    3: "#eb6834",
    4: "#6250d6",
}

MIN_VALID_MECH_RPM = 1500.0
STARTUP_VALID_MECH_RPM = 450.0
SETTLE_TIME_S = 0.45


# ── Pure Analysis & Detection Functions (Unit-Tested on Synthetic Data) ──────


def build_step_schedules(quick: bool = False, ceiling_us: int = 1300) -> tuple[list[int], list[int]]:
    """Returns (steps_up, steps_down) respecting --quick and --props ceiling."""
    step_sz = 10 if quick else 5
    up = list(range(1040, 1120 + 1, step_sz)) + [1150, 1200, 1300]
    up = sorted({s for s in up if s <= ceiling_us})
    down_top = min(1200, ceiling_us)
    down = list(range(down_top, 1040 - 1, -step_sz))
    return up, down


def estimate_plan_duration_s(
    motors: list[int],
    quick: bool = False,
    ceiling_us: int = 1300,
    pause_s: float = 1.0,
    tests: set[int] | None = None,
) -> dict[str, Any]:
    """Computes exact planned test durations for --dry-run."""
    active_tests = tests if tests is not None else {1, 2, 3, 4, 5}
    steps_up, steps_down = build_step_schedules(quick=quick, ceiling_us=ceiling_us)
    step_dur = 2.0 if quick else 3.0
    n_m = len(motors)

    t1_per_motor = (5 * (1.2 + 0.8)) if (1 in active_tests) else 0.0
    t2_per_motor = (len(steps_up) * step_dur) if (2 in active_tests) else 0.0
    t3_per_motor = (len(steps_down) * step_dur) if (3 in active_tests) else 0.0
    t4_per_motor = (2.0 + 1.5) if (4 in active_tests) else 0.0
    solo_count = sum(1 for k in (1, 2, 3, 4) if k in active_tests)
    t5_total = (2 * 10.0 + pause_s) if (5 in active_tests) else 0.0

    solo_total = n_m * (t1_per_motor + t2_per_motor + t3_per_motor + t4_per_motor + solo_count * pause_s)
    total_s = solo_total + t5_total
    return {
        "motors": motors,
        "tests": sorted(active_tests),
        "step_duration_s": step_dur,
        "steps_up": steps_up,
        "steps_down": steps_down,
        "test1_start_s": round(n_m * t1_per_motor, 1),
        "test2_up_s": round(n_m * t2_per_motor, 1),
        "test3_down_s": round(n_m * t3_per_motor, 1),
        "test4_coast_s": round(n_m * t4_per_motor, 1),
        "test5_together_s": round(t5_total, 1),
        "pauses_s": round(n_m * solo_count * pause_s, 1),
        "total_s": round(total_s, 1),
    }


def detect_dropouts(
    t_s: list[float],
    erpm: list[float],
    mech_rpm: list[float],
    cmd_us: int,
    threshold_us: int | None = None,
    settle_s: float = SETTLE_TIME_S,
    merge_gap_s: float = 0.045,
) -> int:
    """
    Counts commutation dropout / tearing events on a constant-command step:
      1) Fast >30% eRPM drop within <100 ms (`erpm[i] < 0.70 * max_erpm_in_last_100ms`
         when `max_erpm_in_last_100ms >= 2500`), OR
      2) `mech_rpm[i] < 1500` when `threshold_us` is known and `cmd_us > threshold_us`.
    Samples during initial `settle_s` spin-up transient are ignored unless the step
    entered already spinning (`mech_rpm[0] >= 1500`).
    """
    n = len(t_s)
    if n == 0:
        return 0

    t0 = t_s[0]
    already_spinning = mech_rpm[0] >= MIN_VALID_MECH_RPM
    eff_settle = 0.05 if already_spinning else settle_s

    bad_flags = [False] * n
    left = 0
    for i in range(n):
        while left < i and (t_s[i] - t_s[left]) > 0.100:
            left += 1
        if (t_s[i] - t0) < eff_settle:
            continue

        # Criterion 1: >30% drop within <100 ms
        window_peak = max(erpm[left : i + 1])
        fast_drop = (window_peak >= 2500.0) and (erpm[i] < 0.70 * window_peak)

        # Criterion 2: <1500 mech RPM at command strictly above lock threshold
        below_min_rpm = (threshold_us is not None) and (cmd_us > threshold_us) and (mech_rpm[i] < MIN_VALID_MECH_RPM)

        if fast_drop or below_min_rpm:
            bad_flags[i] = True

    # Group contiguous bad flags (merging tiny 1-sample recoveries <= merge_gap_s)
    events = 0
    last_bad_t: float | None = None
    in_event = False
    for i, flag in enumerate(bad_flags):
        if flag:
            if not in_event:
                if last_bad_t is None or (t_s[i] - last_bad_t) > merge_gap_s:
                    events += 1
                in_event = True
            last_bad_t = t_s[i]
        else:
            if in_event and last_bad_t is not None and (t_s[i] - last_bad_t) > merge_gap_s:
                in_event = False
    return events


def is_step_cleanly_locked(step_metric: dict[str, Any], min_clean_rpm: float = 500.0) -> bool:
    """True if a step achieved smooth closed-loop lock without tearing or stall."""
    rpm_avg = float(step_metric.get("rpm_avg", 0.0))
    rpm_min = float(step_metric.get("rpm_min", 0.0))
    erpm_avg = float(step_metric.get("erpm_avg", 0.0))
    erpm_std = float(step_metric.get("erpm_std", 0.0))
    dropouts = int(step_metric.get("dropouts", 0))
    if rpm_avg < min_clean_rpm or rpm_min < 250.0 or erpm_avg <= 0.0:
        return False
    if dropouts > 0:
        return False
    cv = erpm_std / erpm_avg
    return cv <= 0.08


def find_hysteresis_thresholds(
    up_metrics: list[dict[str, Any]],
    down_metrics: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Finds:
      - `lock_up_us`: lowest command in `up_metrics` (sorted ascending) from which
        that step AND all higher steps are cleanly locked.
      - `dropout_down_us`: highest command in `down_metrics` (sorted descending)
        where clean lock is lost (`not is_step_cleanly_locked`). None if clean all
        the way down to the lowest tested command.
      - `min_hold_down_us`: lowest command in `down_metrics` before first dropout.
      - `hysteresis_us`: `lock_up_us - min_hold_down_us` (positive => motor holds spin
        lower on the way down than it can start on the way up).
    """
    up_sorted = sorted(up_metrics, key=lambda r: int(r["cmd_us"]))
    down_sorted = sorted(down_metrics, key=lambda r: int(r["cmd_us"]), reverse=True)

    lock_up_us: int | None = None
    for i in range(len(up_sorted)):
        if all(is_step_cleanly_locked(s) for s in up_sorted[i:]):
            lock_up_us = int(up_sorted[i]["cmd_us"])
            break

    dropout_down_us: int | None = None
    min_hold_down_us: int | None = None
    for s in down_sorted:
        if is_step_cleanly_locked(s):
            min_hold_down_us = int(s["cmd_us"])
        else:
            dropout_down_us = int(s["cmd_us"])
            break

    hysteresis_us: int | None = None
    if lock_up_us is not None and min_hold_down_us is not None:
        hysteresis_us = lock_up_us - min_hold_down_us

    return {
        "lock_up_us": lock_up_us,
        "dropout_down_us": dropout_down_us,
        "min_hold_down_us": min_hold_down_us,
        "hysteresis_us": hysteresis_us,
    }


def analyze_coastdown_curve(
    t_s: list[float],
    mech_rpm: list[float],
    stop_rpm_threshold: float = MIN_VALID_MECH_RPM,
) -> dict[str, Any]:
    """
    Computes coast-down time (ms) from `t_s[0]` (instant 1000 command sent from 1200)
    until `mech_rpm` drops below `stop_rpm_threshold` (1500 mech RPM), using linear
    interpolation between bracketing samples.
    """
    if not t_s or not mech_rpm:
        return {"coastdown_ms": 0.0, "start_rpm": 0.0, "reached_threshold": False}

    t0 = t_s[0]
    start_rpm = float(mech_rpm[0])
    if start_rpm < stop_rpm_threshold:
        return {"coastdown_ms": 0.0, "start_rpm": round(start_rpm, 1), "reached_threshold": True}

    for i in range(1, len(t_s)):
        r_prev = float(mech_rpm[i - 1])
        r_cur = float(mech_rpm[i])
        if r_cur < stop_rpm_threshold:
            dt = t_s[i] - t_s[i - 1]
            denom = r_prev - r_cur
            frac = ((r_prev - stop_rpm_threshold) / denom) if denom > 1e-6 else 0.0
            frac = max(0.0, min(1.0, frac))
            t_cross = t_s[i - 1] + frac * dt
            return {
                "coastdown_ms": round((t_cross - t0) * 1000.0, 2),
                "start_rpm": round(start_rpm, 1),
                "reached_threshold": True,
            }

    return {
        "coastdown_ms": round((t_s[-1] - t0) * 1000.0, 2),
        "start_rpm": round(start_rpm, 1),
        "reached_threshold": False,
    }


def evaluate_coastdown_validity(coastdowns_ms: dict[int, float]) -> tuple[bool, str]:
    """If ALL tested motors coast down in < 50 ms, ESC active braking makes friction metric invalid."""
    vals = [v for v in coastdowns_ms.values() if v >= 0.0]
    if vals and all(v < 50.0 for v in vals):
        return False, "ESC гальмує, метрика недійсна"
    return True, "OK"


def analyze_startup_attempt(
    t_s: list[float],
    mech_rpm: list[float],
    erpm: list[float],
    cmd_us: int,
    valid_rpm_threshold: float = STARTUP_VALID_MECH_RPM,
) -> dict[str, Any]:
    """
    Evaluates a single 1000 -> idle_us startup attempt:
      - `first_valid_ms`: ms from `t_s[0]` to first sample with `mech_rpm >= valid_rpm_threshold`
      - `startup_ms`: ms from `t_s[0]` until `mech_rpm` STAYS >= `valid_rpm_threshold` through the
        last sample of the window (see `stable_startup_ms`); None if it never got there.
      - `failed`: True if it never reached valid spin, OR tore/stuttered (>30% drop) after starting,
        OR ended below `valid_rpm_threshold`.
    """
    if not t_s:
        return {"first_valid_ms": None, "startup_ms": None, "failed": True, "reason": "no_samples"}

    t0 = t_s[0]
    first_valid_ms: float | None = None
    for t, r in zip(t_s, mech_rpm):
        if r >= valid_rpm_threshold:
            first_valid_ms = round((t - t0) * 1000.0, 2)
            break

    if first_valid_ms is None:
        return {"first_valid_ms": None, "startup_ms": None, "failed": True, "reason": "never_spun"}

    tail_rpms = mech_rpm[max(0, len(mech_rpm) * 2 // 3) :]
    tail_avg = sum(tail_rpms) / len(tail_rpms) if tail_rpms else 0.0
    dips = detect_dropouts(t_s, erpm, mech_rpm, cmd_us=cmd_us, threshold_us=None, settle_s=0.45)
    failed = (tail_avg < valid_rpm_threshold) or (dips > 0)
    reason = "ok" if not failed else ("stutter_on_idle" if dips > 0 else "stalled_after_start")
    return {
        "first_valid_ms": first_valid_ms,
        "startup_ms": stable_startup_ms(t_s, mech_rpm, valid_rpm_threshold),
        "failed": failed,
        "reason": reason,
        "dropouts": dips,
    }


def stable_startup_ms(
    t_s: list[float],
    mech_rpm: list[float],
    valid_rpm_threshold: float = STARTUP_VALID_MECH_RPM,
) -> float | None:
    """
    Time to STABLE eRPM: ms from `t_s[0]` to the first sample of the final uninterrupted run of
    samples with `mech_rpm >= valid_rpm_threshold` that lasts to the end of the window.
    Any dip below the threshold restarts the clock, so a start that spins up early but stutters
    or stalls still reports a late `startup_ms` (unlike `first_valid_ms`).
    Returns None if the window is empty or the last sample is below the threshold (never stable).
    Note: dips that stay ABOVE the threshold (e.g. 2500 -> 900 RPM) do not move this value; within
    the first `SETTLE_TIME_S` they are also ignored by `detect_dropouts`.
    """
    n = min(len(t_s), len(mech_rpm))
    if n == 0 or mech_rpm[n - 1] < valid_rpm_threshold:
        return None
    i = n - 1
    while i > 0 and mech_rpm[i - 1] >= valid_rpm_threshold:
        i -= 1
    return round((t_s[i] - t_s[0]) * 1000.0, 2)


def summarize_startup_runs(startup_runs: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Per-motor T1 aggregate for the `startup_ms` column. Reports the WORST (max) stable-lock time
    over the attempts - the mean would hide a single slow start (e.g. 730 ms among ~190 ms ones).
    `startup_unstable_attempts` counts attempts that never held valid spin to the end of the window
    (their `startup_ms` is None); they are NOT averaged away - the console marks them.
    """
    vals = [r.get("startup_ms") for r in startup_runs]
    stable = [float(v) for v in vals if v is not None]
    return {
        "startup_ms": round(max(stable), 1) if stable else None,
        "startup_unstable_attempts": len(vals) - len(stable),
        "startup_attempts_n": len(vals),
    }


def format_startup_cell(md: dict[str, Any]) -> str:
    """Console cell for `startup_ms`: 'n/a' (T1 not run / old summary), 'never', '730', or '730!' (some attempts unstable)."""
    n = int(md.get("startup_attempts_n") or 0)
    if n == 0:
        return "n/a"
    ms = md.get("startup_ms")
    if ms is None:
        return "never"
    return f"{ms:.0f}" + ("!" if md.get("startup_unstable_attempts") else "")


def compute_linear_slope(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return round(num / den, 3) if den > 1e-9 else None


def compare_with_baseline(
    current: dict[str, Any],
    baseline: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Compares `current` summary against `baseline` summary and flags:
      - |ΔRPM| > 3% (on working steps >= 1100)
      - ΔCurrent > +15% (on working steps >= 1150, when baseline >= 0.15 A)
      - |ΔThreshold| > 10 us (`lock_up_us` or `dropout_down_us`)
      - ΔCoastdown < -20% (only when both current & baseline coastdowns are valid)
    """
    cur_motors = current.get("per_motor", {})
    base_motors = baseline.get("per_motor", {})
    coast_ok = bool(current.get("coastdown_valid")) and bool(baseline.get("coastdown_valid"))

    diffs: list[dict[str, Any]] = []
    for m_key, cm in cur_motors.items():
        if m_key not in base_motors:
            continue
        bm = base_motors[m_key]
        flags: list[str] = []

        # Reference step 1200 (or highest common step >= 1100)
        c_up = {int(s["cmd_us"]): s for s in cm.get("steps_up", [])}
        b_up = {int(s["cmd_us"]): s for s in bm.get("steps_up", [])}
        common_work = sorted(k for k in c_up if k in b_up and k >= 1100)
        ref_cmd = 1200 if 1200 in common_work else (common_work[-1] if common_work else None)

        rpm_diff_pct: float | None = None
        amps_diff_pct: float | None = None
        if ref_cmd is not None:
            cr, br = float(c_up[ref_cmd]["rpm_avg"]), float(b_up[ref_cmd]["rpm_avg"])
            if br > 100.0:
                rpm_diff_pct = round((cr - br) / br * 100.0, 2)
                if abs(rpm_diff_pct) > 3.0:
                    flags.append(f"RPM_DIFF {rpm_diff_pct:+.1f}% (@{ref_cmd})")
            ca, ba = float(c_up[ref_cmd]["amps_avg_a"]), float(b_up[ref_cmd]["amps_avg_a"])
            if ba >= 0.10:
                amps_diff_pct = round((ca - ba) / ba * 100.0, 2)
                if amps_diff_pct > 15.0:
                    flags.append(f"AMPS_HIGH {amps_diff_pct:+.1f}% (@{ref_cmd})")

        c_lock = cm.get("lock_up_us")
        b_lock = bm.get("lock_up_us")
        lock_shift_us: int | None = None
        if c_lock is not None and b_lock is not None:
            lock_shift_us = int(c_lock) - int(b_lock)
            if abs(lock_shift_us) > 10:
                flags.append(f"LOCK_THR_SHIFT {lock_shift_us:+d}us")

        c_drop = cm.get("dropout_down_us")
        b_drop = bm.get("dropout_down_us")
        drop_shift_us: int | None = None
        if c_drop is not None and b_drop is not None:
            drop_shift_us = int(c_drop) - int(b_drop)
            if abs(drop_shift_us) > 10:
                flags.append(f"DROP_THR_SHIFT {drop_shift_us:+d}us")

        coast_diff_pct: float | None = None
        if coast_ok:
            cc = cm.get("coastdown_ms")
            bc = bm.get("coastdown_ms")
            if cc is not None and bc is not None and float(bc) > 1.0:
                coast_diff_pct = round((float(cc) - float(bc)) / float(bc) * 100.0, 2)
                if coast_diff_pct < -20.0:
                    flags.append(f"COASTDOWN {coast_diff_pct:+.1f}%")

        diffs.append({
            "motor": int(m_key),
            "label": cm.get("label", f"M{m_key}"),
            "ref_cmd_us": ref_cmd,
            "rpm_diff_pct": rpm_diff_pct,
            "amps_diff_pct": amps_diff_pct,
            "lock_shift_us": lock_shift_us,
            "drop_shift_us": drop_shift_us,
            "coast_diff_pct": coast_diff_pct,
            "flags": flags,
        })
    return diffs


# ── Hardware Sampling & Step Summarization ───────────────────────────────────


def summarize_step_samples(
    samples: list[dict[str, Any]],
    motor: int,
    cmd_us: int,
    poles: int,
    vbat_start: float,
    lock_threshold_us: int | None = None,
) -> dict[str, Any]:
    pole_pairs = max(1, poles // 2)
    t_s = [float(s["ts_s"]) for s in samples]
    mech_all = [float(s[f"rpm{motor}"]) for s in samples]
    erpm_all = [r * pole_pairs for r in mech_all]
    err_all = [float(s[f"err{motor}"]) for s in samples]
    vbat_all = [float(s["vbat_v"]) for s in samples if float(s["vbat_v"]) > 0.0]
    amps_all = [float(s["amps_a"]) for s in samples]

    if t_s:
        t0 = t_s[0]
        already_spin = mech_all[0] >= MIN_VALID_MECH_RPM
        eff_settle = 0.05 if already_spin else min(SETTLE_TIME_S, (t_s[-1] - t0) * 0.25)
        keep = [i for i, t in enumerate(t_s) if (t - t0) >= eff_settle]
        if not keep:
            keep = list(range(len(t_s)))
    else:
        keep = []

    mech = [mech_all[i] for i in keep]
    erpm = [erpm_all[i] for i in keep]
    errs = [err_all[i] for i in keep]
    amps = [amps_all[i] for i in keep]
    vbats = [float(samples[i]["vbat_v"]) for i in keep if float(samples[i]["vbat_v"]) > 0.0]

    rpm_avg = statistics.mean(mech) if mech else 0.0
    erpm_avg = statistics.mean(erpm) if erpm else 0.0
    rpm_std = statistics.pstdev(mech) if len(mech) > 1 else 0.0
    erpm_std = statistics.pstdev(erpm) if len(erpm) > 1 else 0.0
    vbat_min = min(vbats) if vbats else (min(vbat_all) if vbat_all else vbat_start)

    dips = detect_dropouts(t_s, erpm_all, mech_all, cmd_us=cmd_us, threshold_us=lock_threshold_us)

    return {
        "motor": motor,
        "label": MOTOR_LABELS[motor],
        "cmd_us": cmd_us,
        "samples": len(keep),
        "erpm_avg": round(erpm_avg, 0),
        "erpm_std": round(erpm_std, 0),
        "erpm_min": int(round(min(erpm))) if erpm else 0,
        "erpm_max": int(round(max(erpm))) if erpm else 0,
        "rpm_avg": round(rpm_avg, 1),
        "rpm_std": round(rpm_std, 1),
        "rpm_min": int(round(min(mech))) if mech else 0,
        "rpm_max": int(round(max(mech))) if mech else 0,
        "dropouts": dips,
        "amps_avg_a": round(statistics.mean(amps), 3) if amps else 0.0,
        "amps_max_a": round(max(amps), 3) if amps else 0.0,
        "dshot_err_avg_pct": round(statistics.mean(errs), 2) if errs else 0.0,
        "dshot_err_max_pct": round(max(errs), 2) if errs else 0.0,
        "vbat_start_v": round(vbat_start, 2),
        "vbat_min_v": round(vbat_min, 2),
        "vbat_sag_v": round(max(0.0, vbat_start - vbat_min), 2),
    }


class HealthRunner:
    def __init__(
        self,
        client: MspClient,
        guard: SafetyGuard,
        cells: int,
        poles: int,
    ) -> None:
        self.client = client
        self.guard = guard
        self.cells = cells
        self.poles = poles
        self.pole_pairs = max(1, poles // 2)
        self.t_origin = time.monotonic()
        self.all_samples: list[dict[str, Any]] = []
        self.paired_poll_count = 0
        self.paired_poll_time_s = 0.0
        self.fast_poll_count = 0
        self.fast_poll_time_s = 0.0

    def capture_window(
        self,
        test_name: str,
        rep: int,
        motor_cmds: list[int],
        duration_s: float,
        focus_motor: int = 0,
        include_analog: bool = True,
        status_prefix: str = "",
    ) -> list[dict[str, Any]]:
        """Commands `motor_cmds` and polls USB MSP as fast as possible for `duration_s`."""
        window_samples: list[dict[str, Any]] = []
        last_vbat = 0.0
        last_amps = 0.0
        last_cmd_refresh = 0.0

        self.guard.set_motor_active(any(c > 1000 for c in motor_cmds))
        self.client.set_motors(motor_cmds)
        self.guard.heartbeat()
        t0 = time.monotonic()
        last_hud = 0.0

        while True:
            if self.guard.abort_event.is_set() or self.guard.poll_abort_key():
                break
            now = time.monotonic()
            elapsed = now - t0
            if elapsed >= duration_s:
                break

            # Refresh MSP_SET_MOTOR every 0.25s + heartbeat watchdog
            if now - last_cmd_refresh >= 0.25:
                self.client.set_motors(motor_cmds)
                last_cmd_refresh = now
            self.guard.heartbeat()

            tp0 = time.monotonic()
            telem, analog = self.client.poll_telemetry_and_analog(include_analog=include_analog)
            tp1 = time.monotonic()

            if telem is None:
                continue

            if include_analog:
                self.paired_poll_count += 1
                self.paired_poll_time_s += (tp1 - tp0)
            else:
                self.fast_poll_count += 1
                self.fast_poll_time_s += (tp1 - tp0)

            if analog is not None:
                last_vbat, last_amps, _ = analog
                if last_vbat > 0.0 and self.cells > 0:
                    vcell = last_vbat / self.cells
                    if vcell < MIN_RUN_VCELL:
                        self.guard.trigger_abort(
                            f"vbat sag {last_vbat:.2f}V ({vcell:.2f}V/cell < {MIN_RUN_VCELL:.2f}V)"
                        )
                        break

            row = {
                "ts_s": round(tp1 - self.t_origin, 5),
                "step_t_s": round(tp1 - t0, 5),
                "test": test_name,
                "rep": rep,
                "focus_motor": focus_motor,
                "cmd_us": motor_cmds[focus_motor - 1] if focus_motor > 0 else max(motor_cmds[:4]),
                "vbat_v": round(last_vbat, 2),
                "amps_a": round(last_amps, 2),
                "rpm1": telem[0][0],
                "rpm2": telem[1][0],
                "rpm3": telem[2][0],
                "rpm4": telem[3][0],
                "erpm1": telem[0][0] * self.pole_pairs,
                "erpm2": telem[1][0] * self.pole_pairs,
                "erpm3": telem[2][0] * self.pole_pairs,
                "erpm4": telem[3][0] * self.pole_pairs,
                "err1": round(telem[0][1], 2),
                "err2": round(telem[1][1], 2),
                "err3": round(telem[2][1], 2),
                "err4": round(telem[3][1], 2),
            }
            window_samples.append(row)
            self.all_samples.append(row)

            if status_prefix and (tp1 - last_hud) >= 0.15:
                last_hud = tp1
                if focus_motor > 0:
                    mrpm = telem[focus_motor - 1][0]
                    merpm = mrpm * self.pole_pairs
                    merr = telem[focus_motor - 1][1]
                    print(
                        f"\r  {status_prefix} t={elapsed:4.1f}/{duration_s:.1f}s "
                        f"eRPM={merpm:6d} (RPM={mrpm:5d}) I={last_amps:4.2f}A err={merr:4.2f}% V={last_vbat:5.2f}V   ",
                        end="",
                        flush=True,
                    )
                else:
                    rpms_str = "/".join(f"{telem[i][0]:4d}" for i in range(4))
                    print(
                        f"\r  {status_prefix} t={elapsed:4.1f}/{duration_s:.1f}s "
                        f"RPM[1..4]={rpms_str} I={last_amps:4.2f}A V={last_vbat:5.2f}V   ",
                        end="",
                        flush=True,
                    )
        return window_samples

    def full_stop_pause(self, pause_s: float = 1.0) -> None:
        self.guard.set_motor_active(False)
        self.client.stop_all_motors(repeats=3)
        t0 = time.monotonic()
        while time.monotonic() - t0 < pause_s:
            if self.guard.abort_event.is_set() or self.guard.poll_abort_key():
                break
            time.sleep(0.05)


# ── Plotting Suite (5 Diagnostic Panels) ─────────────────────────────────────


def generate_plots(
    out_dir: Path,
    summary: dict[str, Any],
    all_samples: list[dict[str, Any]],
    steps_up_list: list[int],
) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import numpy as np

    fig = plt.figure(figsize=(16, 22))
    gs = gridspec.GridSpec(5, 2, height_ratios=[1.15, 1.15, 1.0, 0.95, 1.05], hspace=0.36, wspace=0.22)

    ax_time = fig.add_subplot(gs[0, :])
    ax_hyst = fig.add_subplot(gs[1, 0])
    ax_amps = fig.add_subplot(gs[1, 1])
    ax_heat = fig.add_subplot(gs[2, :])
    ax_coast = fig.add_subplot(gs[3, :])
    ax_all4 = fig.add_subplot(gs[4, :])

    fc = summary["fc_config"]
    poll_hz = summary["usb_polling"]["paired_hz"]
    fig.suptitle(
        f"chong-fly motor_health — {summary['timestamp']} | idle={fc['motor_idle']} ({fc['idle_pwm_us']} µs), "
        f"poles={fc['motor_poles']}, USB poll={poll_hz:.1f} Гц",
        fontsize=14,
        fontweight="bold",
        y=0.993,
    )

    per_motor = summary["per_motor"]
    tested_motors = [int(k) for k in per_motor.keys()]

    # 1. eRPM vs relative time across steps_up (4 motors overlaid)
    for m in tested_motors:
        m_rows = [s for s in all_samples if s["test"] == "steps_up" and int(s["focus_motor"]) == m]
        if m_rows:
            t0 = float(m_rows[0]["ts_s"])
            ts = [float(r["ts_s"]) - t0 for r in m_rows]
            ys = [float(r[f"erpm{m}"]) / 1000.0 for r in m_rows]
            ax_time.plot(ts, ys, color=MOTOR_COLORS[m], lw=1.8 if m == 3 else 1.3, label=MOTOR_LABELS[m], alpha=0.9)
    ax_time.set_title("1. eRPM у часі по сходинках вгору (4 мотори накладено)", loc="left", fontsize=11)
    ax_time.set_ylabel("тис. eRPM")
    ax_time.set_xlabel("час сходинок вгору, с")
    ax_time.grid(True, color="#dedcd4", lw=0.7)
    if ax_time.get_legend_handles_labels()[0]:
        ax_time.legend(loc="upper left", ncol=4, fontsize=9)

    # 2. Mech RPM vs command (UP = solid, DOWN = dashed) -> hysteresis
    for m in tested_motors:
        md = per_motor[str(m)]
        up = md["steps_up"]
        dn = sorted(md["steps_down"], key=lambda r: int(r["cmd_us"]))
        if up:
            ax_hyst.plot(
                [r["cmd_us"] for r in up],
                [r["rpm_avg"] for r in up],
                color=MOTOR_COLORS[m],
                ls="-",
                marker="o",
                ms=3.5,
                lw=1.7,
                label=f"{MOTOR_LABELS[m]} ↑ (lock={md['lock_up_us'] or '-'})",
            )
        if dn:
            ax_hyst.plot(
                [r["cmd_us"] for r in dn],
                [r["rpm_avg"] for r in dn],
                color=MOTOR_COLORS[m],
                ls="--",
                lw=1.3,
                alpha=0.8,
                label=f"{MOTOR_LABELS[m]} ↓ (drop={md['dropout_down_us'] or '<1040'})",
            )
    ax_hyst.axhline(MIN_VALID_MECH_RPM, color="#888888", lw=0.9, ls=":")
    ax_hyst.set_title("2. Мех. RPM від команди: вгору (суцільна) і вниз (пунктир — гістерезис)", loc="left", fontsize=10.5)
    ax_hyst.set_xlabel("команда, µs")
    ax_hyst.set_ylabel("мех. RPM")
    ax_hyst.grid(True, color="#dedcd4", lw=0.7)
    if ax_hyst.get_legend_handles_labels()[0]:
        ax_hyst.legend(loc="upper left", fontsize=7.8, ncol=2)

    # 3. Current vs command
    for m in tested_motors:
        up = per_motor[str(m)]["steps_up"]
        if up:
            ax_amps.plot(
                [r["cmd_us"] for r in up],
                [r["amps_avg_a"] for r in up],
                color=MOTOR_COLORS[m],
                marker="s",
                ms=3.5,
                lw=1.7,
                label=MOTOR_LABELS[m],
            )
    ax_amps.set_title("3. Струм від команди (одиночний мотор + FC)", loc="left", fontsize=10.5)
    ax_amps.set_xlabel("команда, µs")
    ax_amps.set_ylabel("струм, А")
    ax_amps.grid(True, color="#dedcd4", lw=0.7)
    if ax_amps.get_legend_handles_labels()[0]:
        ax_amps.legend(loc="upper left", fontsize=9)

    # 4. Heatmap of dropouts (motor x step_up)
    mat = np.zeros((len(tested_motors), len(steps_up_list)), dtype=float)
    for r_idx, m in enumerate(tested_motors):
        by_cmd = {int(s["cmd_us"]): int(s["dropouts"]) for s in per_motor[str(m)]["steps_up"]}
        for c_idx, st in enumerate(steps_up_list):
            mat[r_idx, c_idx] = by_cmd.get(st, 0)
    im = ax_heat.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0, vmax=max(3.0, float(np.max(mat))))
    ax_heat.set_yticks(range(len(tested_motors)), [MOTOR_LABELS[m] for m in tested_motors], fontsize=9.5)
    ax_heat.set_xticks(range(len(steps_up_list)), [str(s) for s in steps_up_list], rotation=45, fontsize=8.5)
    for r_idx in range(len(tested_motors)):
        for c_idx in range(len(steps_up_list)):
            val = int(mat[r_idx, c_idx])
            ax_heat.text(c_idx, r_idx, str(val), ha="center", va="center", fontsize=8.5, color="black" if val < 2 else "white")
    fig.colorbar(im, ax=ax_heat, fraction=0.02, pad=0.01, label="зривів")
    ax_heat.set_title("4. Теплова карта зривів на сходинках вгору (мотор × команда µs)", loc="left", fontsize=11)

    # 5. Coast-down curves (1200 -> 1000)
    for m in tested_motors:
        curve = per_motor[str(m)]["coastdown_curve"]
        if curve:
            ax_coast.plot(
                [pt[0] * 1000.0 for pt in curve],
                [pt[1] for pt in curve],
                color=MOTOR_COLORS[m],
                lw=1.8 if m == 3 else 1.4,
                label=f"{MOTOR_LABELS[m]} ({per_motor[str(m)]['coastdown_ms']:.1f} мс)",
            )
    ax_coast.axhline(MIN_VALID_MECH_RPM, color="#d62828", lw=1.0, ls="--", label="поріг 1500 мех. RPM")
    coast_banner = "" if summary["coastdown_valid"] else f" — УВАГА: {summary['coastdown_note']}"
    ax_coast.set_title(f"5. Криві вибігу (1200 → 1000){coast_banner}", loc="left", fontsize=11)
    ax_coast.set_xlabel("час після команди стоп, мс")
    ax_coast.set_ylabel("мех. RPM")
    ax_coast.grid(True, color="#dedcd4", lw=0.7)
    ax_coast.legend(loc="upper right", fontsize=9)

    # 6. Bonus panel: All motors together at idle & idle+10
    all4_rows = [s for s in all_samples if s["test"] == "all_together"]
    if all4_rows:
        t0 = float(all4_rows[0]["ts_s"])
        ts = [float(r["ts_s"]) - t0 for r in all4_rows]
        for m in tested_motors:
            ax_all4.plot(ts, [float(r[f"rpm{m}"]) for r in all4_rows], color=MOTOR_COLORS[m], lw=1.5, label=MOTOR_LABELS[m])
    ax_all4.set_title("6. Спільна робота всіх моторів на idle та idle+10 µs (по 10 с)", loc="left", fontsize=11)
    ax_all4.set_xlabel("час спільного тесту, с")
    ax_all4.set_ylabel("мех. RPM")
    ax_all4.grid(True, color="#dedcd4", lw=0.7)
    if all4_rows:
        ax_all4.legend(loc="upper left", ncol=4, fontsize=9)

    out_png = out_dir / "motor_health.png"
    fig.savefig(out_png, dpi=115, bbox_inches="tight")
    plt.close(fig)
    return out_png


# ── CLI & Orchestration ──────────────────────────────────────────────────────


def parse_motors_arg(raw: str) -> list[int]:
    out = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        m = int(tok)
        if m not in (1, 2, 3, 4):
            raise argparse.ArgumentTypeError(f"Motor {m} must be in 1..4")
        if m not in out:
            out.append(m)
    if not out:
        raise argparse.ArgumentTypeError("--motors cannot be empty")
    return out


def parse_tests_arg(raw: str) -> set[int]:
    out: set[int] = set()
    for tok in raw.split(","):
        tok = tok.strip().upper().lstrip("T")
        if not tok:
            continue
        t = int(tok)
        if t not in (1, 2, 3, 4, 5):
            raise argparse.ArgumentTypeError(f"Test {t} must be in 1..5")
        out.add(t)
    if not out:
        raise argparse.ArgumentTypeError("--tests cannot be empty")
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="motor_health.py",
        description="Detailed brushless motor low-throttle & commutation health diagnostics over Betaflight MSP.",
    )
    p.add_argument("--port", default=None, help="Explicit Betaflight serial port")
    p.add_argument("--props", action="store_true", help="Props-on tethered mode (ceiling 1250, phrase 'yes, tethered')")
    p.add_argument("--quick", action="store_true", help="Quick profile: 10 us steps, 2.0 s per step")
    p.add_argument("--motors", type=parse_motors_arg, default=[1, 2, 3, 4], help="Comma-separated motors, e.g. 3,1 (default: 1,2,3,4)")
    p.add_argument("--tests", type=parse_tests_arg, default={1, 2, 3, 4, 5}, help="Comma-separated test subset, e.g. 1,5 (default: 1,2,3,4,5)")
    p.add_argument("--pause", type=float, default=1.0, help="Stop pause between tests/motors in seconds (default: 1.0)")
    p.add_argument("--baseline", type=Path, default=None, help="Compare results against a previous summary/baseline JSON")
    p.add_argument("--save-baseline", type=Path, default=None, help="Save summary JSON to explicit baseline path")
    p.add_argument("--dry-run", action="store_true", help="Print test plan, expected duration & read-only FC config without spinning motors")
    return p


def print_console_report(summary: dict[str, Any]) -> None:
    fc = summary["fc_config"]
    poll = summary["usb_polling"]
    print("\n" + "=" * 108)
    print(
        f"MOTOR HEALTH SUMMARY | idle={fc['motor_idle']} ({fc['idle_pwm_us']} µs) | poles={fc['motor_poles']} | "
        f"bidir={fc['dshot_bidir']} | USB polling={poll['paired_hz']:.1f} Hz (coast={poll['coast_hz']:.1f} Hz)"
    )
    print("=" * 108)
    hdr = (
        f"{'Motor':<8} {'Start fail':>10} {'1stRPM ms':>9} {'startup_ms':>10} {'Lock↑':>6} {'Drop↓':>7} {'Hyst':>6} "
        f"{'Slope RPM/µs':>13} {'RPM/A@1200':>11} {'Coast ms':>10} {'Dev vs med':>11}"
    )
    print(hdr)
    print("-" * len(hdr))
    for m_key, md in summary["per_motor"].items():
        st_ms = f"{md['startup_mean_ms']:.0f}" if md["startup_mean_ms"] is not None else "n/a"
        su_ms = format_startup_cell(md)
        l_up = str(md["lock_up_us"]) if md["lock_up_us"] is not None else "FAIL"
        d_dn = str(md["dropout_down_us"]) if md["dropout_down_us"] is not None else "<1040"
        hyst = f"{md['hysteresis_us']:+d}" if md["hysteresis_us"] is not None else "n/a"
        slp = f"{md['rpm_per_us_slope']:.1f}" if md["rpm_per_us_slope"] is not None else "n/a"
        rpma = f"{md['rpm_per_amp_1200']:.0f}" if md["rpm_per_amp_1200"] is not None else "n/a"
        cst = f"{md['coastdown_ms']:.1f}" if summary["coastdown_valid"] else f"{md['coastdown_ms']:.1f}*"
        dev = f"{md['dev_vs_others_median_pct']:+.1f}%" if md["dev_vs_others_median_pct"] is not None else "n/a"
        print(
            f"{md['label']:<8} {md['failed_starts']:>7d}/5 {st_ms:>9} {su_ms:>10} {l_up:>6} {d_dn:>7} {hyst:>6} "
            f"{slp:>13} {rpma:>11} {cst:>10} {dev:>11}"
        )
    print(
        "  startup_ms = НАЙГІРША зі спроб T1: час до стабільного eRPM (≥450 mech-RPM до кінця вікна); "
        "1stRPM ms = середній час до першого семпла ≥450."
    )
    unstable = [
        f"{md['label']}: {md['startup_unstable_attempts']}/{md.get('startup_attempts_n')}"
        for md in summary["per_motor"].values()
        if md.get("startup_unstable_attempts")
    ]
    if unstable:
        print(
            "  ! startup_ms: спроби, що не втримали ≥450 mech-RPM до кінця вікна — "
            + ", ".join(unstable)
            + " ('never' = жодна не стабілізувалась)."
        )
    if not summary["coastdown_valid"]:
        print(f"  * Вибіг: {summary['coastdown_note']} (у всіх моторів < 50 мс).")

    t5 = summary.get("all_together", {})
    if t5:
        print("\n--- Спільний режим (Тест 5: по 10 с) ---")
        for step_key, per_m in t5.items():
            parts = [f"{d['label']}: {d['rpm_avg']:.0f} RPM (зривів={d['dropouts']})" for d in per_m.values()]
            print(f"  {step_key:<14}: " + " | ".join(parts))

    bdiffs = summary.get("baseline_comparison")
    if bdiffs:
        print("\n--- Порівняння з baseline ---")
        for row in bdiffs:
            fl = ", ".join(row["flags"]) if row["flags"] else "OK"
            print(
                f"  {row['label']:<8} | ΔRPM={row['rpm_diff_pct'] if row['rpm_diff_pct'] is not None else 'n/a'}% | "
                f"ΔI={row['amps_diff_pct'] if row['amps_diff_pct'] is not None else 'n/a'}% | "
                f"ΔLock={row['lock_shift_us'] if row['lock_shift_us'] is not None else 'n/a'}us | "
                f"Flags: {fl}"
            )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    ceiling_us = 1250 if args.props else 1300
    confirm_phrase = "yes, tethered" if args.props else "yes, props removed"
    plan = estimate_plan_duration_s(args.motors, quick=args.quick, ceiling_us=ceiling_us, pause_s=args.pause, tests=args.tests)
    port = find_betaflight_port(args.port)

    mins = int(plan["total_s"] // 60)
    secs = int(round(plan["total_s"] % 60))

    print("=== chong-fly motor_health.py ===")
    print(f"Safety mode  : {'--props (strict ceiling 1250 us, tethered)' if args.props else 'NO-PROPS (ceiling 1300 us)'}")
    print(f"Confirm req  : \"{confirm_phrase}\"")
    print(f"Profile      : {'--quick (step 10 us, 2.0 s/step)' if args.quick else 'full (step 5 us, 3.0 s/step)'}")
    print(f"Motors       : {[MOTOR_LABELS[m] for m in args.motors]} | Tests: {sorted(args.tests)}")
    print(f"Port         : {port or 'NOT FOUND (/dev/serial/by-id/*Betaflight*)'}")
    print(f"Est duration : {plan['total_s']:.1f} s (~{mins}m {secs:02d}s)")
    print(f"  1) Startup : 5x (1000 -> idle) per motor          [{plan['test1_start_s']:.1f} s]")
    print(f"  2) Steps ↑ : {len(plan['steps_up'])} steps {plan['steps_up'][0]}..{plan['steps_up'][-1]} x {plan['step_duration_s']:.0f}s  [{plan['test2_up_s']:.1f} s]")
    print(f"  3) Steps ↓ : {len(plan['steps_down'])} steps {plan['steps_down'][0]}..{plan['steps_down'][-1]} x {plan['step_duration_s']:.0f}s  [{plan['test3_down_s']:.1f} s]")
    print(f"  4) Coast   : 1200 -> 1000 (<1500 mech RPM)        [{plan['test4_coast_s']:.1f} s]")
    print(f"  5) Together: idle & idle+10 us x 10.0s            [{plan['test5_together_s']:.1f} s]")

    fc_cfg: dict[str, Any] | None = None
    vbat, cells, amps, mah = 0.0, 0, 0.0, 0
    mode_flags, arm_flags = 0, 0

    if port:
        client = MspClient(port)
        client.open()
        try:
            fc_cfg = client.read_fc_motor_config()
            mode_flags, arm_flags = client.read_status_ex()
            vbat, cells, amps, mah = client.read_battery()
        finally:
            if args.dry_run:
                client.close()

        vcell = (vbat / cells) if cells > 0 else 0.0
        print("\n=== READ-ONLY FC & BATTERY CHECK ===")
        print(
            f"FC motor cfg : motor_idle={fc_cfg['motor_idle']} ({fc_cfg['idle_pwm_us']} µs) | "
            f"motor_poles={fc_cfg['motor_poles']} | dshot_bidir={'ON' if fc_cfg['dshot_bidir'] else 'OFF'}"
        )
        print(f"Battery      : {vbat:.2f} V ({cells}S -> {vcell:.2f} V/cell) | I={amps:.2f} A | {mah} mAh")
        print(f"Armed        : {bool(mode_flags & 1)} | flags=0x{arm_flags:08x} ({', '.join(decode_arm_flags(arm_flags))})")

        if args.dry_run:
            if not fc_cfg["dshot_bidir"]:
                print("  [CHECK] Would REFUSE real run: dshot_bidir is OFF (no eRPM telemetry)!")
            elif mode_flags & 1:
                print("  [CHECK] Would REFUSE real run: FC is ARMED!")
            elif cells == 0 or vcell < MIN_START_VCELL or vcell > MAX_START_VCELL:
                print(f"  [CHECK] Would REFUSE real run: vcell={vcell:.2f}V outside [{MIN_START_VCELL:.2f}..{MAX_START_VCELL:.2f}] V/cell.")
            else:
                print("  [CHECK] Ready for hardware execution.")
            print("\n[DRY-RUN] Complete. Zero motor commands sent, zero Betaflight writes.")
            return
    else:
        if args.dry_run:
            print("\n[DRY-RUN] AIO USB port not connected; printed static schedule & duration.")
            return
        print("[ERR] Betaflight AIO not found at /dev/serial/by-id/*Betaflight*.", file=sys.stderr)
        sys.exit(2)

    assert fc_cfg is not None
    try:
        vcell = (vbat / cells) if cells > 0 else 0.0
        if not fc_cfg["dshot_bidir"]:
            print("[REFUSE] dshot_bidir is OFF! Without bidirectional DShot eRPM telemetry, motor_health is meaningless.", file=sys.stderr)
            sys.exit(3)
        if mode_flags & 1:
            print("[REFUSE] Flight controller is ARMED! Disarm first.", file=sys.stderr)
            sys.exit(3)
        if cells == 0 or vcell < MIN_START_VCELL or vcell > MAX_START_VCELL:
            print(
                f"[REFUSE] Battery voltage {vbat:.2f}V ({vcell:.2f}V/cell) outside [{MIN_START_VCELL:.2f}..{MAX_START_VCELL:.2f}] V/cell.",
                file=sys.stderr,
            )
            sys.exit(3)

        typed = input(f'\nType exact phrase "{confirm_phrase}" to start motor diagnostics: ').strip()
        if typed != confirm_phrase:
            print("[ABORT] Confirmation phrase mismatch. No motors were spun.")
            sys.exit(0)

        guard = SafetyGuard(client)
        guard.install()
        runner = HealthRunner(client=client, guard=guard, cells=cells, poles=fc_cfg["motor_poles"])
        idle_us = int(fc_cfg["idle_pwm_us"])
        steps_up = plan["steps_up"]
        steps_down = plan["steps_down"]
        step_dur = float(plan["step_duration_s"])

        per_motor_out: dict[str, Any] = {}
        coastdowns_ms_map: dict[int, float] = {}
        all_together_out: dict[str, Any] = {}

        print("\n[RUN] Press SPACE / q / ESC / Ctrl+C at ANY moment for immediate stop!\n")
        try:
            for m in args.motors:
                if guard.abort_event.is_set():
                    break
                label = MOTOR_LABELS[m]
                solo_active = [k for k in (1, 2, 3, 4) if k in args.tests]
                if solo_active:
                    print(f"=== [{label}] Solo Tests {solo_active} ===")

                # Test 1: 5x startup 1000 -> idle_us
                startup_runs = []
                if 1 in args.tests:
                    for rep in range(1, 6):
                        if guard.abort_event.is_set():
                            break
                        runner.full_stop_pause(0.8)
                        cmds = [1000] * 8
                        cmds[m - 1] = idle_us
                        win = runner.capture_window(
                            "start_idle", rep, cmds, duration_s=1.2, focus_motor=m,
                            status_prefix=f"{label} T1-start#{rep}@{idle_us}",
                        )
                        res_st = analyze_startup_attempt(
                            [float(r["step_t_s"]) for r in win],
                            [float(r[f"rpm{m}"]) for r in win],
                            [float(r[f"erpm{m}"]) for r in win],
                            cmd_us=idle_us,
                        )
                        startup_runs.append(res_st)
                    print()
                    runner.full_stop_pause(args.pause)

                # Test 2: Steps UP (continuous staircase)
                up_raw_by_cmd: list[tuple[int, float, list[dict[str, Any]]]] = []
                if 2 in args.tests:
                    for st in steps_up:
                        if guard.abort_event.is_set():
                            break
                        vb_st = runner.all_samples[-1]["vbat_v"] if runner.all_samples else vbat
                        cmds = [1000] * 8
                        cmds[m - 1] = st
                        win = runner.capture_window(
                            "steps_up", 0, cmds, duration_s=step_dur, focus_motor=m,
                            status_prefix=f"{label} T2-up@{st}",
                        )
                        up_raw_by_cmd.append((st, float(vb_st), win))
                    print()
                    runner.full_stop_pause(args.pause)

                # Test 3: Steps DOWN (1200 -> 1040)
                down_raw_by_cmd: list[tuple[int, float, list[dict[str, Any]]]] = []
                if 3 in args.tests:
                    for st in steps_down:
                        if guard.abort_event.is_set():
                            break
                        vb_st = runner.all_samples[-1]["vbat_v"] if runner.all_samples else vbat
                        cmds = [1000] * 8
                        cmds[m - 1] = st
                        win = runner.capture_window(
                            "steps_down", 0, cmds, duration_s=step_dur, focus_motor=m,
                            status_prefix=f"{label} T3-dn@{st}",
                        )
                        down_raw_by_cmd.append((st, float(vb_st), win))
                    print()
                    runner.full_stop_pause(args.pause)

                # Test 4: Coast-down 1200 -> 1000
                coast_res = {"coastdown_ms": 0.0, "start_rpm": 0.0, "reached_threshold": False}
                coast_curve: list[list[float]] = []
                if (4 in args.tests) and not guard.abort_event.is_set():
                    cmds_spin = [1000] * 8
                    cmds_spin[m - 1] = min(1200, ceiling_us)
                    runner.capture_window(
                        "coast_pre", 0, cmds_spin, duration_s=2.0, focus_motor=m,
                        status_prefix=f"{label} T4-spin@{cmds_spin[m-1]}",
                    )
                    win_c = runner.capture_window(
                        "coastdown", 0, [1000] * 8, duration_s=1.5, focus_motor=m,
                        include_analog=False, status_prefix=f"{label} T4-coast",
                    )
                    print()
                    runner.full_stop_pause(args.pause)
                    c_ts = [float(r["step_t_s"]) for r in win_c]
                    c_rpms = [float(r[f"rpm{m}"]) for r in win_c]
                    coast_res = analyze_coastdown_curve(c_ts, c_rpms)
                    coast_curve = [[round(t, 4), round(r, 1)] for t, r in zip(c_ts, c_rpms)]

                # Two-pass step summarization: first pass finds lock_up_us, second pass refines dropouts above lock_up_us
                up_pass1 = [
                    summarize_step_samples(w, m, st, fc_cfg["motor_poles"], vb0, lock_threshold_us=None)
                    for st, vb0, w in up_raw_by_cmd
                ]
                dn_pass1 = [
                    summarize_step_samples(w, m, st, fc_cfg["motor_poles"], vb0, lock_threshold_us=None)
                    for st, vb0, w in down_raw_by_cmd
                ]
                hyst = find_hysteresis_thresholds(up_pass1, dn_pass1)
                lock_thr = hyst["lock_up_us"]
                up_metrics = [
                    summarize_step_samples(w, m, st, fc_cfg["motor_poles"], vb0, lock_threshold_us=lock_thr)
                    for st, vb0, w in up_raw_by_cmd
                ]
                dn_metrics = [
                    summarize_step_samples(w, m, st, fc_cfg["motor_poles"], vb0, lock_threshold_us=lock_thr)
                    for st, vb0, w in down_raw_by_cmd
                ]
                hyst = find_hysteresis_thresholds(up_metrics, dn_metrics)

                valid_start_ms = [r["first_valid_ms"] for r in startup_runs if r["first_valid_ms"] is not None]
                failed_starts = sum(1 for r in startup_runs if r["failed"])

                # Slope RPM/us on cleanly locked steps >= max(lock_up_us, 1080)
                lin_floor = max(1080, hyst["lock_up_us"] or 1080)
                lin_pts = [s for s in up_metrics if int(s["cmd_us"]) >= lin_floor and s["rpm_avg"] > 500]
                slope = compute_linear_slope([float(s["cmd_us"]) for s in lin_pts], [float(s["rpm_avg"]) for s in lin_pts])

                s1200 = next((s for s in up_metrics if int(s["cmd_us"]) == min(1200, ceiling_us)), None)
                rpm_per_amp = (
                    round(float(s1200["rpm_avg"]) / float(s1200["amps_avg_a"]), 1)
                    if s1200 and float(s1200["amps_avg_a"]) > 0.05
                    else None
                )

                if 4 in args.tests:
                    coastdowns_ms_map[m] = float(coast_res["coastdown_ms"])
                per_motor_out[str(m)] = {
                    "motor": m,
                    "label": label,
                    "startup_attempts": startup_runs,
                    "failed_starts": failed_starts,
                    "startup_mean_ms": round(statistics.mean(valid_start_ms), 1) if valid_start_ms else None,
                    **summarize_startup_runs(startup_runs),  # startup_ms = worst attempt, time to STABLE eRPM
                    **hyst,
                    "rpm_per_us_slope": slope,
                    "rpm_per_amp_1200": rpm_per_amp,
                    "coastdown_ms": float(coast_res["coastdown_ms"]),
                    "coastdown_start_rpm": float(coast_res["start_rpm"]),
                    "coastdown_curve": coast_curve,
                    "dev_vs_others_median_pct": None,
                    "steps_up": up_metrics,
                    "steps_down": dn_metrics,
                }

            # Test 5: All selected motors together at idle_us and idle_us + 10 for 10s each
            if (5 in args.tests) and not guard.abort_event.is_set():
                print(f"=== [ALL MOTORS {args.motors}] Test 5: idle ({idle_us}) & idle+10 ({idle_us+10}) x 10s ===")
                for tag, st_us in [(f"idle_{idle_us}", idle_us), (f"idle+10_{idle_us+10}", idle_us + 10)]:
                    if guard.abort_event.is_set():
                        break
                    vb_st = runner.all_samples[-1]["vbat_v"] if runner.all_samples else vbat
                    cmds = [1000] * 8
                    for m in args.motors:
                        cmds[m - 1] = st_us
                    win = runner.capture_window(
                        "all_together", 0, cmds, duration_s=10.0, focus_motor=0,
                        status_prefix=f"T5-{tag}",
                    )
                    print()
                    all_together_out[tag] = {
                        str(m): summarize_step_samples(
                            win, m, st_us, fc_cfg["motor_poles"], float(vb_st),
                            lock_threshold_us=per_motor_out.get(str(m), {}).get("lock_up_us"),
                        )
                        for m in args.motors
                    }
                runner.full_stop_pause(args.pause)
        finally:
            guard.uninstall()

        # Compute deviation of each motor vs median of the remaining motors (@1200 or highest common step)
        if len(per_motor_out) >= 2:
            ref_target = min(1200, ceiling_us)
            rpms_at_ref = {}
            for m_key, md in per_motor_out.items():
                match = next((s for s in md["steps_up"] if int(s["cmd_us"]) == ref_target), None)
                if match and float(match["rpm_avg"]) > 0:
                    rpms_at_ref[m_key] = float(match["rpm_avg"])
            for m_key, my_rpm in rpms_at_ref.items():
                others = [v for k, v in rpms_at_ref.items() if k != m_key]
                if others:
                    med_others = statistics.median(others)
                    if med_others > 0:
                        per_motor_out[m_key]["dev_vs_others_median_pct"] = round(
                            (my_rpm - med_others) / med_others * 100.0, 2
                        )

        coast_valid, coast_note = evaluate_coastdown_validity(coastdowns_ms_map)
        paired_hz = (runner.paired_poll_count / runner.paired_poll_time_s) if runner.paired_poll_time_s > 0 else 0.0
        coast_hz = (runner.fast_poll_count / runner.fast_poll_time_s) if runner.fast_poll_time_s > 0 else 0.0

        ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        out_dir = Path("logs") / f"motor_health_{ts}"
        out_dir.mkdir(parents=True, exist_ok=True)

        summary: dict[str, Any] = {
            "timestamp": ts,
            "props_mode": args.props,
            "quick_mode": args.quick,
            "ceiling_us": ceiling_us,
            "fc_config": fc_cfg,
            "battery_start_v": round(vbat, 2),
            "cells": cells,
            "usb_polling": {
                "paired_samples": runner.paired_poll_count,
                "paired_hz": round(paired_hz, 2),
                "coast_samples": runner.fast_poll_count,
                "coast_hz": round(coast_hz, 2),
            },
            "coastdown_valid": coast_valid,
            "coastdown_note": coast_note,
            "per_motor": per_motor_out,
            "all_together": all_together_out,
            "aborted_reason": guard.abort_reason if guard.abort_event.is_set() else "",
        }

        if args.baseline:
            base_data = json.loads(args.baseline.read_text(encoding="utf-8"))
            summary["baseline_path"] = str(args.baseline)
            summary["baseline_comparison"] = compare_with_baseline(summary, base_data)

        samples_csv = out_dir / "samples.csv"
        if runner.all_samples:
            with samples_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(runner.all_samples[0].keys()))
                w.writeheader()
                w.writerows(runner.all_samples)

        summary_json = out_dir / "summary.json"
        summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

        if args.save_baseline:
            args.save_baseline.parent.mkdir(parents=True, exist_ok=True)
            args.save_baseline.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

        png_path = generate_plots(out_dir, summary, runner.all_samples, steps_up)
        print_console_report(summary)
        print(f"\nSaved artifacts in {out_dir}:")
        print(f"  Samples CSV : {samples_csv} ({len(runner.all_samples)} rows)")
        print(f"  Summary JSON: {summary_json}")
        print(f"  Plots PNG   : {png_path}")
        if args.save_baseline:
            print(f"  Baseline    : {args.save_baseline}")

        if guard.abort_event.is_set():
            print(f"\n[STOPPED] Aborted due to: {guard.abort_reason}", file=sys.stderr)
            sys.exit(4)
    finally:
        client.stop_all_motors(repeats=3)
        client.close()


if __name__ == "__main__":
    main()
