#!/usr/bin/env python3
"""
tools/bench/flight_logger.py
============================
50 Hz UDP Telemetry Logger, Latency Profiler, and System-ID Calibration Suite
for `edge/embedded/esp32_flight` (listens on UDP port 4211 by default).

Measures & logs to CSV + JSON:
  1. End-to-end Wi-Fi RTT (laptop CLOCK_MONOTONIC <-> ESP32 echo_client_ts_us)
  2. MSP data ages (msp_att_age_ms, msp_imu_age_ms) & UART2 msp_crc_errors
  3. CRSF frame period & jitter (crsf_period_us, target 20000 us = 50 Hz)
  4. True physical refresh rates (Hz) of VL53L0X, VL53L5CX (8x8), and PMW3901

Calibration modes:
  - record       : General flight/bench CSV logger + latency/rate summary
  - cal-hover    : Measures steady hover_pwm (|vz| < 0.10 m/s, h >= 0.20 m) for AltitudeHold
  - cal-attitude : Step-response identification of dead-time & attitude_tau (Roll/Pitch)
  - cal-yaw      : Steady-state yaw rate (deg/s & rad/s) vs stick & gyro_z scale verification
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import socket
import statistics
import struct
import sys
import time
from datetime import datetime
from pathlib import Path

FLIGHT_RC_MAGIC = 0xCF54
FLIGHT_TELEM_MAGIC = 0xCF52
FLIGHT_TELEM_LEGACY_STRUCT = struct.Struct("<HIIIHHBBBH3Hh5H3h6h4H5H4H4I4HHhHHhhH4hBH64HH")
assert FLIGHT_TELEM_LEGACY_STRUCT.size == 264
FLIGHT_TELEM_STRUCT = struct.Struct("<HIIIHHBBBH3Hh5H3h6h4H5H4H4I4HHhHHhhH4hBH64HIHBb5HH")
assert FLIGHT_TELEM_STRUCT.size == 282

RESET_REASON_NAMES = {
    0: "UNKNOWN",
    1: "POWERON",
    2: "EXT",
    3: "SW",
    4: "PANIC",
    5: "INT_WDT",
    6: "TASK_WDT",
    7: "WDT",
    8: "DEEPSLEEP",
    9: "BROWNOUT",
    10: "SDIO",
    11: "USB",
    12: "JTAG",
    13: "EFUSE",
    14: "PWR_GLITCH",
    15: "CPU_LOCKUP",
}

MODE_NAMES = {
    0: "M0_SENSORS",
    1: "M1_HOVER",
    2: "M2_CALM",
    3: "M3_NORMAL",
    4: "M4_UNLIMITED",
    5: "M5_AUTO",
}

REASON_NAMES = {
    0: "BOOT",
    1: "USER_REQ",
    2: "DENY_STICKS_NOT_CENTER",
    3: "DENY_NO_HOVER_CAL",
    4: "DENY_M4_COMBO_REQUIRED",
    5: "DENY_AUTO_DISABLED",
    6: "ALT_FAIL_HOLD_1S",
    7: "ALT_FAIL_FALLBACK_M3",
    8: "STICK_OVERRIDE_TO_M2",
    9: "TILT_OVER_60_DISARM",
    10: "LINK_LOSS_DISARM",
    11: "KILL_SWITCH",
    12: "AUTO_LEASE_EXPIRED",
    13: "TAKEOFF_START",
    14: "TAKEOFF_COMPLETE",
    15: "TAKEOFF_TIMEOUT",
    16: "TAKEOFF_ABORT_STICKS",
    17: "TAKEOFF_ABORT_TILT",
    18: "TAKEOFF_ABORT_ALT_LOST",
    19: "DENY_TAKEOFF",
    20: "TAKEOFF_ABORT_USER",
    21: "TAKEOFF_ABORT_RC_HOLD",
    22: "CAL_START",
    23: "CAL_COMPLETE",
    24: "CAL_TIMEOUT",
    25: "CAL_ABORT_HIGH",
    26: "CAL_RESULT_BAD",
}


def crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
    return crc


def pack_m0_ping(seq: int, client_ts_us: int) -> bytes:
    """Safe M0_SENSORS disarmed ping packet (used only when --active-ping is set)."""
    ch = [1500, 1500, 1000, 1500, 1000, 1900, 1000, 1000]
    body = struct.pack("<HHI8HBBHh", FLIGHT_RC_MAGIC, seq & 0xFFFF, client_ts_us & 0xFFFFFFFF, *ch, 0, 0, 0, 500)
    crc = 0
    for b in body:
        crc ^= b
    return body + bytes([crc])


def decode_telem(data: bytes, rx_mono_us: int) -> dict | None:
    if len(data) == FLIGHT_TELEM_STRUCT.size:
        f = FLIGHT_TELEM_STRUCT.unpack(data)
        has_diag = True
    elif len(data) == FLIGHT_TELEM_LEGACY_STRUCT.size:
        f = FLIGHT_TELEM_LEGACY_STRUCT.unpack(data)
        has_diag = False
    else:
        return None
    if f[0] != FLIGHT_TELEM_MAGIC:
        return None
    if crc16_ccitt(data[:-2]) != f[-1]:
        return None

    echo_us = f[3]
    rtt_ms = -1.0
    if echo_us != 0:
        diff_us = (rx_mono_us - echo_us) & 0xFFFFFFFF
        if 0 < diff_us < 2_000_000:  # Valid if < 2.0 s
            rtt_ms = round(diff_us / 1000.0, 3)

    tof_mm = list(f[62:126])
    center_mm = [tof_mm[r * 8 + c] for r in range(2, 6) for c in range(2, 6)]

    uptime_ms = int(f[126]) if has_diag else int(f[2] // 1000)
    boot_count = int(f[127]) if has_diag else 0
    reset_code = int(f[128]) if has_diag else 0
    wifi_rssi_dbm = int(f[129]) if has_diag else -127
    link_loss_total = int(f[130]) if has_diag else 0
    link_loss_while_armed = int(f[131]) if has_diag else 0
    rc_gap_ms = int(f[132]) if has_diag else 0
    max_rc_gap_1s_ms = int(f[133]) if has_diag else 0
    max_rc_gap_ms = int(f[134]) if has_diag else 0

    row = {
        "host_ts_s": round(rx_mono_us * 1e-6, 6),
        "seq": f[1],
        "esp_ts_us": f[2],
        "uptime_ms": uptime_ms,
        "uptime_s": round(uptime_ms * 0.001, 3),
        "boot_count": boot_count,
        "reset_reason_code": reset_code,
        "reset_reason": RESET_REASON_NAMES.get(reset_code, f"CODE_{reset_code}"),
        "wifi_rssi_dbm": wifi_rssi_dbm,
        "link_loss_total": link_loss_total,
        "link_loss_while_armed": link_loss_while_armed,
        "rc_gap_ms": rc_gap_ms,
        "max_rc_gap_1s_ms": max_rc_gap_1s_ms,
        "max_rc_gap_ms": max_rc_gap_ms,
        "rtt_ms": rtt_ms,
        "crsf_period_us": f[4],
        "msp_crc_errors": f[5],
        "mode": MODE_NAMES.get(f[6], str(f[6])),
        "mode_id": f[6],
        "prev_mode_id": f[7],
        "reason": REASON_NAMES.get(f[8], str(f[8])),
        "status_flags": f[9],
        "armed": int(bool(f[9] & 0x01)),
        "rc_hold": int(bool(f[9] & (1 << 13))),  # ARMED and held by the STAGE1 RC failsafe
        "takeoff": int(bool(f[9] & (1 << 14))),  # auto take-off ramp in progress (the ESP owns the throttle, active mode M3)
        "autocal": int(bool(f[9] & (1 << 15))),  # ... and it is the automatic hover calibration (takeoff is 1 too)
        "hover_cal_pwm": f[10],
        "hover_cal_src": ("NVS" if (f[9] & (1 << 12)) else "sender") if (f[9] & (1 << 7)) else "none",
        "hover_est_pwm": f[11],
        "hover_est_samples": f[12],
        "target_height_mm": f[13],
        "msp_att_age_ms": f[14],
        "msp_imu_age_ms": f[15],
        "alt_age_ms": f[16],
        "flow_age_ms": f[17],
        "tof_age_ms": f[18],
        "roll_deg": round(f[19] * 0.1, 1),
        "pitch_deg": round(f[20] * 0.1, 1),
        "yaw_deg": f[21],
        "acc_x": f[22],
        "acc_y": f[23],
        "acc_z": f[24],
        "gyro_x": f[25],
        "gyro_y": f[26],
        "gyro_z": f[27],
        "crsf_r": f[28],
        "crsf_p": f[29],
        "crsf_t": f[30],
        "crsf_y": f[31],
        "msp_r": f[32],
        "msp_p": f[33],
        "msp_y": f[34],
        "msp_t": f[35],
        "msp_aux1": f[36],
        "m1": f[37],
        "m2": f[38],
        "m3": f[39],
        "m4": f[40],
        "rpm1": f[41],
        "rpm2": f[42],
        "rpm3": f[43],
        "rpm4": f[44],
        "dshot_err1_pct": round(f[45] / 100.0, 2),
        "dshot_err2_pct": round(f[46] / 100.0, 2),
        "dshot_err3_pct": round(f[47] / 100.0, 2),
        "dshot_err4_pct": round(f[48] / 100.0, 2),
        "vbat_v": round(f[49] * 0.01, 2),
        "amps_a": round(f[50] * 0.01, 2),
        "mah": f[51],
        "alt_slant_m": round(f[52] * 0.001, 3),
        "alt_height_m": round(f[53] * 0.001, 3),
        "alt_vz_mps": round(f[54] * 0.001, 3),
        "alt_sample_id": f[55],
        "flow_dx": f[56],
        "flow_dy": f[57],
        "flow_vx_mps": round(f[58] * 0.001, 3),
        "flow_vy_mps": round(f[59] * 0.001, 3),
        "flow_squal": f[60],
        "tof_sample_id": f[61],
        "tof_min_m": round(min(tof_mm) * 0.001, 3),
        "tof_center_min_m": round(min(center_mm) * 0.001, 3),
    }
    for i in range(64):
        row[f"tof_{i:02d}_mm"] = tof_mm[i]
    return row


def pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return s[idx]


def compute_timing_summary(rows: list[dict]) -> dict:
    if len(rows) < 2:
        return {"frames": len(rows)}
    dt_total = rows[-1]["host_ts_s"] - rows[0]["host_ts_s"]
    if dt_total <= 1e-6:
        dt_total = 1e-6

    seq_span = max(1, rows[-1]["seq"] - rows[0]["seq"])
    pkt_loss_pct = max(0.0, (1.0 - (len(rows) - 1) / seq_span) * 100.0)

    # Unwrap uint16 sample IDs for true physical VL53L0X & VL53L5CX frequencies
    alt_deltas = 0
    tof_deltas = 0
    flow_updates = 0
    for prev, cur in zip(rows, rows[1:]):
        da = (cur["alt_sample_id"] - prev["alt_sample_id"]) & 0xFFFF
        dt = (cur["tof_sample_id"] - prev["tof_sample_id"]) & 0xFFFF
        if 0 < da < 1000:
            alt_deltas += da
        if 0 < dt < 1000:
            tof_deltas += dt
        if cur["flow_age_ms"] <= prev["flow_age_ms"] or (cur["esp_ts_us"] - prev["esp_ts_us"]) >= 18000:
            if cur["flow_age_ms"] < 100:
                flow_updates += 1

    rtts = [r["rtt_ms"] for r in rows if r["rtt_ms"] >= 0.0]
    rssis = [r["wifi_rssi_dbm"] for r in rows if r.get("wifi_rssi_dbm", -127) > -127]
    rc_gaps = [float(r.get("rc_gap_ms", 0)) for r in rows]
    crsf_us = [r["crsf_period_us"] for r in rows if 5000 <= r["crsf_period_us"] <= 60000]
    att_ages = [r["msp_att_age_ms"] for r in rows if r["msp_att_age_ms"] < 60000]
    imu_ages = [r["msp_imu_age_ms"] for r in rows if r["msp_imu_age_ms"] < 60000]
    alt_ages = [r["alt_age_ms"] for r in rows if r["alt_age_ms"] < 60000]
    tof_ages = [r["tof_age_ms"] for r in rows if r["tof_age_ms"] < 60000]
    uptime_monotonic = all(
        cur.get("uptime_ms", 0) >= prev.get("uptime_ms", 0)
        for prev, cur in zip(rows, rows[1:])
    )
    boot_start = int(rows[0].get("boot_count", 0))
    boot_end = int(rows[-1].get("boot_count", 0))
    reboot_detected = (not uptime_monotonic) or (boot_end != boot_start)
    loss_tot_start = int(rows[0].get("link_loss_total", 0))
    loss_tot_end = int(rows[-1].get("link_loss_total", 0))
    loss_arm_start = int(rows[0].get("link_loss_while_armed", 0))
    loss_arm_end = int(rows[-1].get("link_loss_while_armed", 0))

    return {
        "frames": len(rows),
        "duration_s": round(dt_total, 2),
        "telem_rate_hz": round((len(rows) - 1) / dt_total, 2),
        "packet_loss_pct": round(pkt_loss_pct, 2),
        "esp_health": {
            "uptime_start_s": rows[0].get("uptime_s"),
            "uptime_end_s": rows[-1].get("uptime_s"),
            "uptime_monotonic": uptime_monotonic,
            "boot_count_start": boot_start,
            "boot_count_end": boot_end,
            "reboot_detected": reboot_detected,
            "reset_reason": rows[-1].get("reset_reason"),
            "wifi_rssi_dbm_mean": round(statistics.mean(rssis), 1) if rssis else None,
            "wifi_rssi_dbm_min": min(rssis) if rssis else None,
            "link_loss_total_end": loss_tot_end,
            "link_loss_total_in_session": max(0, loss_tot_end - loss_tot_start),
            "link_loss_while_armed_end": loss_arm_end,
            "link_loss_while_armed_in_session": max(0, loss_arm_end - loss_arm_start),
            "max_rc_gap_ms_end": int(rows[-1].get("max_rc_gap_ms", 0)),
            "rc_gap_ms_p95": round(pct(rc_gaps, 0.95), 1) if rc_gaps else None,
            "rc_gap_ms_max_in_session": int(max(rc_gaps)) if rc_gaps else 0,
        },
        "rtt_ms": {
            "mean": round(statistics.mean(rtts), 2) if rtts else None,
            "p50": round(pct(rtts, 0.50), 2) if rtts else None,
            "p95": round(pct(rtts, 0.95), 2) if rtts else None,
            "max": round(max(rtts), 2) if rtts else None,
        },
        "crsf_period_us": {
            "mean": round(statistics.mean(crsf_us), 1) if crsf_us else None,
            "min": min(crsf_us) if crsf_us else None,
            "max": max(crsf_us) if crsf_us else None,
            "rate_hz": round(1e6 / statistics.mean(crsf_us), 2) if crsf_us else None,
        },
        "msp_uart2": {
            "crc_errors_end": rows[-1]["msp_crc_errors"],
            "att_age_ms_mean": round(statistics.mean(att_ages), 1) if att_ages else None,
            "att_age_ms_p95": round(pct(att_ages, 0.95), 1) if att_ages else None,
            "imu_age_ms_mean": round(statistics.mean(imu_ages), 1) if imu_ages else None,
        },
        "sensor_rates_hz": {
            "vl53l0x_hz": round(alt_deltas / dt_total, 2),
            "vl53l0x_age_p95_ms": round(pct(alt_ages, 0.95), 1) if alt_ages else None,
            "vl53l5cx_hz": round(tof_deltas / dt_total, 2),
            "vl53l5cx_age_p95_ms": round(pct(tof_ages, 0.95), 1) if tof_ages else None,
            "pmw3901_hz": round(flow_updates / dt_total, 2),
            "pmw3901_valid_pct": round(sum(1 for r in rows if r["status_flags"] & 0x10) / len(rows) * 100.0, 1),
        },
    }


def analyze_hover_calibration(rows: list[dict]) -> dict:
    steady = [
        r for r in rows
        if r["armed"] == 1
        and 0.20 <= r["alt_height_m"] <= 1.20
        and abs(r["alt_vz_mps"]) < 0.10
        and abs(r["roll_deg"]) < 10.0
        and abs(r["pitch_deg"]) < 10.0
        and r["crsf_t"] >= 1120
    ]
    if not steady:
        return {"valid": False, "reason": "No steady hover samples (need armed, h in 0.20..1.20m, |vz|<0.10 m/s)"}
    thrs = [float(r["crsf_t"]) for r in steady]
    vbats = [float(r["vbat_v"]) for r in steady if r["vbat_v"] > 2.0]
    med_pwm = int(round(statistics.median(thrs)))
    return {
        "valid": True,
        "steady_samples": len(steady),
        "hover_pwm_median": med_pwm,
        "hover_pwm_mean": round(statistics.mean(thrs), 1),
        "hover_pwm_p25_p75": [round(pct(thrs, 0.25), 1), round(pct(thrs, 0.75), 1)],
        "recommended_min_pwm": max(1090, med_pwm - 150),
        "recommended_max_pwm": min(1950, med_pwm + 250),
        "mean_vbat_v": round(statistics.mean(vbats), 2) if vbats else None,
        "sender_flag": f"--hover-pwm {med_pwm}",
    }


def analyze_attitude_tau(rows: list[dict], axis: str) -> dict:
    cmd_key = "crsf_r" if axis == "roll" else "crsf_p"
    ang_key = "roll_deg" if axis == "roll" else "pitch_deg"
    taus_ms = []
    dead_ms = []
    n = len(rows)
    i = 5
    while i < n - 25:
        prev_cmd = rows[i - 1][cmd_key]
        cur_cmd = rows[i][cmd_key]
        # Detect crisp stick step away from center (|prev-1500| < 40 -> |cur-1500| >= 150)
        if abs(prev_cmd - 1500) < 40 and abs(cur_cmd - 1500) >= 150:
            # Verify held for at least 0.35 s (~17 frames)
            window = rows[i : min(n, i + 25)]
            if sum(1 for r in window[:15] if abs(r[cmd_key] - cur_cmd) < 60) >= 12:
                ang0 = rows[i - 1][ang_key]
                ang_ss = statistics.mean(r[ang_key] for r in window[12:18])
                delta_ang = ang_ss - ang0
                if abs(delta_ang) >= 3.0:
                    t0 = rows[i]["host_ts_s"]
                    thresh_dead = 0.10 * abs(delta_ang)
                    thresh_63 = 0.632 * abs(delta_ang)
                    t_d = None
                    t_63 = None
                    for r in window:
                        prog = (r[ang_key] - ang0) * (1.0 if delta_ang > 0 else -1.0)
                        if t_d is None and prog >= thresh_dead:
                            t_d = r["host_ts_s"]
                        if t_63 is None and prog >= thresh_63:
                            t_63 = r["host_ts_s"]
                            break
                    if t_d is not None and t_63 is not None and t_63 >= t_d:
                        dead_ms.append((t_d - t0) * 1000.0)
                        taus_ms.append((t_63 - t_d) * 1000.0)
                i += 20
                continue
        i += 1
    if not taus_ms:
        return {"valid": False, "axis": axis, "reason": "No clean step inputs (>=150 us held >=0.35s) detected"}
    return {
        "valid": True,
        "axis": axis,
        "steps_detected": len(taus_ms),
        "dead_time_ms_median": round(statistics.median(dead_ms), 1),
        "attitude_tau_ms_median": round(statistics.median(taus_ms), 1),
        "sim_reference_tau_ms": 50.0,
    }


def analyze_yaw_rate(rows: list[dict]) -> dict:
    # Unwrap integer yaw_deg (0..359) and correlate steady segments where |crsf_y - 1500| >= 100
    rates_extrap_dps = []
    gyro_lsb_ratios = []
    n = len(rows)
    i = 5
    while i < n - 20:
        if rows[i]["armed"] == 1 and abs(rows[i]["crsf_y"] - 1500) >= 100:
            seg = rows[i : i + 16]
            cmd0 = seg[0]["crsf_y"]
            if all(abs(r["crsf_y"] - cmd0) < 40 for r in seg):
                # Measure unwrapped yaw slope over second half of segment (settled)
                s2 = seg[6:]
                dyaw = 0.0
                for a, b in zip(s2, s2[1:]):
                    d = b["yaw_deg"] - a["yaw_deg"]
                    if d > 180:
                        d -= 360
                    elif d < -180:
                        d += 360
                    dyaw += d
                dt = s2[-1]["host_ts_s"] - s2[0]["host_ts_s"]
                if dt > 0.08:
                    rate_dps = dyaw / dt
                    stick_u = (cmd0 - 1500.0) / 500.0
                    if abs(stick_u) >= 0.2:
                        rates_extrap_dps.append(abs(rate_dps / stick_u))
                    gz_mean = statistics.mean(abs(r["gyro_z"]) for r in s2)
                    if abs(rate_dps) >= 15.0:
                        gyro_lsb_ratios.append(gz_mean / abs(rate_dps))
                i += 16
                continue
        i += 1
    if not rates_extrap_dps:
        return {"valid": False, "reason": "No sustained yaw deflection (>=100 us for >=0.3s while armed) detected"}
    med_dps = statistics.median(rates_extrap_dps)
    return {
        "valid": True,
        "segments": len(rates_extrap_dps),
        "full_stick_yaw_rate_dps": round(med_dps, 1),
        "full_stick_yaw_rate_rads": round(math.radians(med_dps), 2),
        "sim_reference_dps": 171.9,
        "gyro_raw_lsb_per_dps": round(statistics.median(gyro_lsb_ratios), 2) if gyro_lsb_ratios else None,
    }


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--bind-ip", default="0.0.0.0", help="Local UDP bind IP (default: 0.0.0.0)")
    common.add_argument("--port", type=int, default=4211, help="Local UDP listen port (default: 4211)")
    common.add_argument("--esp-ip", default="192.168.4.1", help="ESP32 IP (used only with --active-ping)")
    common.add_argument("--esp-port", type=int, default=4210, help="ESP32 RC UDP port (default: 4210)")
    common.add_argument(
        "--active-ping",
        action="store_true",
        help="Send safe M0_SENSORS disarmed pings at 20 Hz (use ONLY when gpw70_udp_sender.py is NOT running!)",
    )
    common.add_argument("--duration", "-d", type=float, default=0.0, help="Stop automatically after N seconds (0 = until Ctrl+C)")
    common.add_argument("--out", default=None, help="Custom output CSV path (default: logs/flight_<mode>_<ts>.csv)")
    common.add_argument("--dry-run", action="store_true", help="Print measurement/calibration plan without opening sockets")

    p = argparse.ArgumentParser(
        prog="flight_logger.py",
        description=(
            "50 Hz UDP telemetry CSV logger, RTT/MSP/CRSF/sensor-rate profiler, and "
            "calibration analyzer (hover_pwm, attitude_tau, yaw_rate) for esp32_flight."
        ),
        parents=[common],
    )
    sub = p.add_subparsers(dest="cmd", required=False)
    sub.add_parser("record", parents=[common], help="Record 50 Hz CSV + compute RTT, ages, CRSF period & sensor Hz")
    sub.add_parser("cal-hover", parents=[common], help="Calibrate steady hover_pwm (|vz| < 0.10 m/s in M3)")
    p_att = sub.add_parser("cal-attitude", parents=[common], help="Estimate dead-time & attitude_tau from Roll/Pitch steps")
    p_att.add_argument("--axis", choices=["roll", "pitch"], default="roll", help="Axis to analyze (default: roll)")
    sub.add_parser("cal-yaw", parents=[common], help="Estimate full-stick yaw rate (deg/s & rad/s) & gyro_z scale")
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    cmd = args.cmd or "record"

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    csv_path = Path(args.out) if args.out else Path("logs") / f"flight_{cmd}_{ts}.csv"
    json_path = csv_path.with_suffix(".json")

    print("=== chong-fly flight_logger.py ===")
    print(f"Subcommand  : {cmd}")
    print(f"Listen UDP  : {args.bind_ip}:{args.port} (282-byte FlightTelemUdpPacket 0xCF52)")
    print(f"Active ping : {args.active_ping} ({args.esp_ip}:{args.esp_port} in M0_SENSORS if enabled)")
    print(f"Duration    : {f'{args.duration:.1f} s' if args.duration > 0 else 'until Ctrl+C'}")
    print(f"Output CSV  : {csv_path}")
    print(f"Summary JSON: {json_path}")

    if args.dry_run:
        print("\n[DRY-RUN] Metrics & calibration plan:")
        print("  1. Latency & Rates (always computed):")
        print("     - Wi-Fi RTT (ms)        : CLOCK_MONOTONIC delta from echoed client_ts_us (mean/p50/p95/max)")
        print("     - MSP UART2 ages (ms)   : msp_att_age_ms, msp_imu_age_ms + cumulative msp_crc_errors")
        print("     - CRSF TX period (us)   : crsf_period_us (target 20000 us = 50.0 Hz)")
        print("     - Physical sensor rates : VL53L0X Hz (alt_sample_id), VL53L5CX Hz (tof_sample_id), PMW3901 Hz")
        if cmd == "cal-hover":
            print("  2. Hover Calibration (`cal-hover`):")
            print("     - Fly steady hover in M3_NORMAL at z = 0.3..0.8 m for 5-10 s (|vz| < 0.10 m/s, tilt < 10 deg).")
            print("     - Outputs median hover_pwm, min_pwm = max(1090, hover-150), max_pwm = hover+250.")
        elif cmd == "cal-attitude":
            print(f"  2. Attitude Tau Calibration (`cal-attitude --axis {getattr(args, 'axis', 'roll')}`):")
            print("     - Execute 3-5 crisp stick steps (>=150 us from 1500, held ~0.4 s) in M2/M3.")
            print("     - Extracts dead-time t_dead_ms and 63.2% time constant attitude_tau_ms (sim ref: 50 ms).")
        elif cmd == "cal-yaw":
            print("  2. Yaw Rate Calibration (`cal-yaw`):")
            print("     - Execute sustained yaw turns (>=100 us from 1500 for >=0.4 s).")
            print("     - Extracts full-stick yaw rate in deg/s & rad/s (sim ref: 171.9 deg/s = 3.0 rad/s) + gyro_z scale.")
        print("\n[DRY-RUN] Complete. No sockets opened, no files written.")
        return

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((args.bind_ip, args.port))
    sock.settimeout(0.05)

    rows: list[dict] = []
    writer: csv.DictWriter | None = None
    t_start = time.monotonic()
    last_print = 0.0
    last_ping = 0.0
    ping_seq = 0

    print("\nListening for telemetry... Press Ctrl+C to stop and generate summary.\n")
    try:
        with csv_path.open("w", encoding="utf-8", newline="") as f_csv:
            while True:
                now = time.monotonic()
                if args.duration > 0 and (now - t_start) >= args.duration:
                    break

                if args.active_ping and (now - last_ping) >= 0.05:
                    last_ping = now
                    ts_us = (time.monotonic_ns() // 1000) & 0xFFFFFFFF
                    try:
                        sock.sendto(pack_m0_ping(ping_seq, ts_us), (args.esp_ip, args.esp_port))
                        ping_seq += 1
                    except OSError:
                        pass

                try:
                    data, _ = sock.recvfrom(512)
                except socket.timeout:
                    continue
                except OSError:
                    continue

                rx_us = (time.monotonic_ns() // 1000) & 0xFFFFFFFF
                row = decode_telem(data, rx_us)
                if row is None:
                    continue

                if writer is None:
                    writer = csv.DictWriter(f_csv, fieldnames=list(row.keys()))
                    writer.writeheader()
                writer.writerow(row)
                rows.append(row)

                if now - last_print >= 0.20:
                    last_print = now
                    print(
                        f"\r[{row['mode']:<12}] n={len(rows):5d} RTT={row['rtt_ms']:5.1f}ms "
                        f"RSSI={row['wifi_rssi_dbm']:4d}dBm gap={row['max_rc_gap_ms']}ms loss={row['link_loss_total']}({row['link_loss_while_armed']}) "
                        f"CRSF={row['crsf_period_us']:5d}us | "
                        f"z={row['alt_height_m']:4.2f}m V={row['vbat_v']:5.2f}V up={row['uptime_s']:.0f}s  ",
                        end="",
                        flush=True,
                    )
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()

    print("\n")
    summary: dict = {"cmd": cmd, "timing": compute_timing_summary(rows)}
    if cmd == "cal-hover":
        summary["calibration"] = analyze_hover_calibration(rows)
    elif cmd == "cal-attitude":
        summary["calibration"] = analyze_attitude_tau(rows, getattr(args, "axis", "roll"))
    elif cmd == "cal-yaw":
        summary["calibration"] = analyze_yaw_rate(rows)

    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== FLIGHT LOGGER SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved:\n  CSV : {csv_path}\n  JSON: {json_path}")


if __name__ == "__main__":
    main()
