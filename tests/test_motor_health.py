from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "tools" / "bench"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import motor_health as mh  # noqa: E402


def test_detect_dropouts_smooth_vs_fast_30pct_dips() -> None:
    # 3.0 s step @ 50 Hz (dt = 0.02 s), 12 poles => erpm = 6 * rpm
    t_s = [round(i * 0.02, 4) for i in range(150)]
    mech_smooth = [3000.0] * 150
    erpm_smooth = [r * 6.0 for r in mech_smooth]
    assert mh.detect_dropouts(t_s, erpm_smooth, mech_smooth, cmd_us=1100, threshold_us=1075) == 0

    # Inject two separate >30% drops lasting 40 ms (<100 ms) at t=0.80s and t=1.80s
    mech_dips = list(mech_smooth)
    for idx in (40, 41, 90, 91):
        mech_dips[idx] = 1800.0  # 40% drop from 3000 (< 0.70 * 3000 = 2100), still > 1500 RPM
    erpm_dips = [r * 6.0 for r in mech_dips]
    assert mh.detect_dropouts(t_s, erpm_dips, mech_dips, cmd_us=1100, threshold_us=1075) == 2

    # Mild 10% ripple should NOT count as a dropout
    mech_ripple = [3000.0 if (i % 4) else 2750.0 for i in range(150)]
    erpm_ripple = [r * 6.0 for r in mech_ripple]
    assert mh.detect_dropouts(t_s, erpm_ripple, mech_ripple, cmd_us=1100, threshold_us=1075) == 0


def test_detect_dropouts_below_1500_mech_rpm_above_threshold() -> None:
    t_s = [round(i * 0.02, 4) for i in range(100)]
    # Smooth 750 mech RPM (4500 eRPM): at cmd=1080 (equal to lock_up=1080) -> valid low-speed lock (0 dropouts)
    mech_low = [750.0] * 100
    erpm_low = [r * 6.0 for r in mech_low]
    assert mh.detect_dropouts(t_s, erpm_low, mech_low, cmd_us=1080, threshold_us=1080) == 0

    # Same <1500 mech RPM when command is strictly ABOVE threshold (e.g. stalled at 1120 > 1080) -> dropout!
    assert mh.detect_dropouts(t_s, erpm_low, mech_low, cmd_us=1120, threshold_us=1080) >= 1


def test_find_hysteresis_thresholds_and_non_monotonic_false_lock() -> None:
    # Upward steps: 1040..1070 tear, brief lucky spin at 1055, tear again at 1060..1070, clean lock >= 1075
    up_steps = []
    for cmd in range(1040, 1125, 5):
        clean = (cmd == 1055) or (cmd >= 1075)
        up_steps.append({
            "cmd_us": cmd,
            "rpm_avg": 1800.0 if clean else 900.0,
            "rpm_min": 1700.0 if clean else 180.0,
            "erpm_avg": 10800.0 if clean else 5400.0,
            "erpm_std": 150.0 if clean else 3500.0,
            "dropouts": 0 if clean else 6,
        })

    # Downward steps: stays locked down to 1055, drops out at 1050
    down_steps = []
    for cmd in range(1200, 1035, -5):
        clean = cmd >= 1055
        down_steps.append({
            "cmd_us": cmd,
            "rpm_avg": max(650.0, (cmd - 1030) * 40.0) if clean else 400.0,
            "rpm_min": 600.0 if clean else 0.0,
            "erpm_avg": 6000.0,
            "erpm_std": 120.0 if clean else 2500.0,
            "dropouts": 0 if clean else 4,
        })

    res = mh.find_hysteresis_thresholds(up_steps, down_steps)
    assert res["lock_up_us"] == 1075
    assert res["min_hold_down_us"] == 1055
    assert res["dropout_down_us"] == 1050
    assert res["hysteresis_us"] == 20


def test_coastdown_interpolation_and_active_braking_guard() -> None:
    # Linear decay from 9000 RPM at t=0.00s to 0 RPM at t=0.30s -> crosses 1500 RPM at 0.25s = 250.0 ms
    t_s = [round(i * 0.01, 4) for i in range(35)]
    rpms = [max(0.0, 9000.0 * (1.0 - t / 0.30)) for t in t_s]
    c = mh.analyze_coastdown_curve(t_s, rpms)
    assert c["reached_threshold"] is True
    assert abs(c["coastdown_ms"] - 250.0) < 0.5

    # Case A: All 4 motors coast < 50 ms (BLHeli_S / Bluejay Damped Light active braking)
    valid_a, note_a = mh.evaluate_coastdown_validity({1: 24.0, 2: 28.5, 3: 19.2, 4: 26.1})
    assert valid_a is False
    assert note_a == "ESC гальмує, метрика недійсна"

    # Case B: Freewheeling > 50 ms -> friction metric valid, M3 drag clearly distinguishable
    valid_b, note_b = mh.evaluate_coastdown_validity({1: 240.0, 2: 245.0, 3: 145.0, 4: 238.0})
    assert valid_b is True
    assert note_b == "OK"


def test_baseline_comparison_flags_and_plot_generation(tmp_path: Path) -> None:
    steps_up, _ = mh.build_step_schedules(quick=True, ceiling_us=1250)
    assert max(steps_up) == 1200  # 1300 capped out by --props 1250 ceiling

    base = {
        "timestamp": "2026-11-30_000000",
        "fc_config": {"motor_idle": 700, "idle_pwm_us": 1070, "motor_poles": 12, "dshot_bidir": True},
        "usb_polling": {"paired_hz": 50.4, "coast_hz": 98.0},
        "coastdown_valid": True,
        "coastdown_note": "OK",
        "per_motor": {
            "3": {
                "motor": 3,
                "label": "M3 RL",
                "failed_starts": 0,
                "startup_mean_ms": 60.0,
                "lock_up_us": 1075,
                "dropout_down_us": 1055,
                "min_hold_down_us": 1060,
                "hysteresis_us": 15,
                "rpm_per_us_slope": 68.0,
                "rpm_per_amp_1200": 22000.0,
                "coastdown_ms": 220.0,
                "coastdown_curve": [[0.0, 8800.0], [0.1, 4500.0], [0.22, 1500.0], [0.3, 400.0]],
                "dev_vs_others_median_pct": -1.2,
                "steps_up": [{"cmd_us": 1080, "rpm_avg": 750.0, "amps_avg_a": 0.30, "dropouts": 0},
                             {"cmd_us": 1200, "rpm_avg": 9000.0, "amps_avg_a": 0.40, "dropouts": 0}],
                "steps_down": [{"cmd_us": 1200, "rpm_avg": 9000.0, "amps_avg_a": 0.40, "dropouts": 0},
                               {"cmd_us": 1080, "rpm_avg": 760.0, "amps_avg_a": 0.30, "dropouts": 0}],
            }
        },
        "all_together": {},
    }

    # Degraded M3: -6% RPM, +25% current, +15 us threshold shift, -30% coastdown
    degraded = {
        **base,
        "per_motor": {
            "3": {
                **base["per_motor"]["3"],
                "lock_up_us": 1090,
                "coastdown_ms": 150.0,
                "steps_up": [{"cmd_us": 1080, "rpm_avg": 400.0, "amps_avg_a": 0.35, "dropouts": 3},
                             {"cmd_us": 1200, "rpm_avg": 8460.0, "amps_avg_a": 0.50, "dropouts": 0}],
            }
        },
    }

    diffs = mh.compare_with_baseline(degraded, base)
    assert len(diffs) == 1
    flags_joined = " | ".join(diffs[0]["flags"])
    assert "RPM_DIFF" in flags_joined
    assert "AMPS_HIGH" in flags_joined
    assert "LOCK_THR_SHIFT" in flags_joined
    assert "COASTDOWN" in flags_joined

    # Smoke-test 6-panel matplotlib PNG generation on synthetic samples
    synth_samples = [
        {
            "ts_s": i * 0.02,
            "step_t_s": i * 0.02,
            "test": "steps_up",
            "rep": 0,
            "focus_motor": 3,
            "cmd_us": 1200,
            "vbat_v": 12.2,
            "amps_a": 0.45,
            "rpm1": 0, "rpm2": 0, "rpm3": 8500, "rpm4": 0,
            "erpm1": 0, "erpm2": 0, "erpm3": 51000, "erpm4": 0,
            "err1": 0.0, "err2": 0.0, "err3": 0.0, "err4": 0.0,
        }
        for i in range(20)
    ]
    png = mh.generate_plots(tmp_path, degraded, synth_samples, [1080, 1200])
    assert png.exists() and png.stat().st_size > 20_000


def test_analyze_startup_attempt_healthy_vs_failed() -> None:
    t_s = [round(i * 0.02, 4) for i in range(60)]  # 1.2 s @ 50 Hz
    # Healthy motor reaches >=450 RPM at t=0.06s (60 ms) and holds 750 RPM smoothly
    rpm_ok = [0.0, 0.0, 220.0] + [750.0] * 57
    res_ok = mh.analyze_startup_attempt(t_s, rpm_ok, [r * 6.0 for r in rpm_ok], cmd_us=1070)
    assert res_ok["failed"] is False
    assert res_ok["first_valid_ms"] == 60.0

    # Tearing motor bursts to 2500 RPM then collapses back to 200 RPM repeatedly
    rpm_tear = [0.0, 0.0] + ([2500.0, 2400.0, 300.0, 200.0] * 14) + [200.0, 200.0]
    res_tear = mh.analyze_startup_attempt(t_s, rpm_tear, [r * 6.0 for r in rpm_tear], cmd_us=1070)
    assert res_tear["failed"] is True
    assert res_tear["reason"] in ("stutter_on_idle", "stalled_after_start")



def test_stable_startup_ms_reveals_stutter_that_first_valid_hides() -> None:
    t_s = [round(i * 0.02, 4) for i in range(60)]  # 1.2 s @ 50 Hz

    # Healthy: crosses 450 at 60 ms and stays -> both metrics agree
    rpm_ok = [0.0, 0.0, 220.0] + [750.0] * 57
    ok = mh.analyze_startup_attempt(t_s, rpm_ok, [r * 6.0 for r in rpm_ok], cmd_us=1070)
    assert ok["first_valid_ms"] == 60.0 and ok["startup_ms"] == 60.0

    # Early false start: touches 800 RPM at 40 ms, falls back to 100 RPM, locks for good at 500 ms
    rpm_late = [0.0, 0.0, 800.0] + [100.0] * 22 + [900.0] * 35
    late = mh.analyze_startup_attempt(t_s, rpm_late, [r * 6.0 for r in rpm_late], cmd_us=1070)
    assert late["first_valid_ms"] == 40.0       # the old metric looks fast...
    assert late["startup_ms"] == 500.0          # ...startup_ms shows when it really became stable

    # Never stable: last sample below threshold -> None (not 0, not first_valid)
    rpm_dead = [0.0, 0.0, 900.0] + [900.0] * 40 + [100.0] * 17
    dead = mh.analyze_startup_attempt(t_s, rpm_dead, [r * 6.0 for r in rpm_dead], cmd_us=1070)
    assert dead["first_valid_ms"] == 40.0 and dead["startup_ms"] is None

    # Never spun / no samples carry the key too (None)
    assert mh.analyze_startup_attempt([], [], [], cmd_us=1070)["startup_ms"] is None
    flat = [0.0] * 60
    assert mh.analyze_startup_attempt(t_s, flat, flat, cmd_us=1070)["startup_ms"] is None
    assert mh.stable_startup_ms([], []) is None


def test_summarize_startup_runs_reports_worst_attempt_not_mean() -> None:
    # Real first_valid_ms of 2026-11-30 post_clean baseline, M2 FR: one 730 ms start among ~190 ms ones.
    m2 = [{"startup_ms": v} for v in (730.14, 197.48, 162.73, 217.61, 164.78)]
    s2 = mh.summarize_startup_runs(m2)
    assert s2["startup_ms"] == 730.1 and s2["startup_unstable_attempts"] == 0 and s2["startup_attempts_n"] == 5
    assert mh.format_startup_cell(s2) == "730"      # mean (~294 ms) would have hidden this

    # Same baseline, M3 RL: one attempt never stabilised -> worst stable value + '!' marker
    m3 = [{"startup_ms": v} for v in (1059.87, 1159.86, 1134.94, 1129.74, None)]
    s3 = mh.summarize_startup_runs(m3)
    assert s3["startup_ms"] == 1159.9 and s3["startup_unstable_attempts"] == 1
    assert mh.format_startup_cell(s3) == "1160!"

    # No attempt stabilised -> 'never' (visible, not n/a); T1 not run / old summary -> n/a
    s_never = mh.summarize_startup_runs([{"startup_ms": None}] * 5)
    assert s_never["startup_ms"] is None and s_never["startup_unstable_attempts"] == 5
    assert mh.format_startup_cell(s_never) == "never"
    s_none = mh.summarize_startup_runs([])
    assert s_none["startup_attempts_n"] == 0 and mh.format_startup_cell(s_none) == "n/a"
    assert mh.format_startup_cell({"startup_mean_ms": 60.0}) == "n/a"   # old baseline-style dict


def test_console_report_has_startup_ms_column(capsys) -> None:
    def md(label: str, runs: list[dict]) -> dict:
        return {
            "label": label, "failed_starts": 0, "startup_mean_ms": 190.0, "lock_up_us": 1090,
            "dropout_down_us": 1070, "hysteresis_us": 20, "rpm_per_us_slope": 70.0,
            "rpm_per_amp_1200": 22000.0, "coastdown_ms": 220.0, "dev_vs_others_median_pct": 0.5,
            **mh.summarize_startup_runs(runs),
        }

    summary = {
        "fc_config": {"motor_idle": 900, "idle_pwm_us": 1090, "motor_poles": 12, "dshot_bidir": True},
        "usb_polling": {"paired_hz": 50.0, "coast_hz": 98.0},
        "coastdown_valid": True,
        "coastdown_note": "OK",
        "per_motor": {
            "2": md("M2 FR", [{"startup_ms": v} for v in (730.14, 197.48, 162.73, 217.61, 164.78)]),
            "3": md("M3 RL", [{"startup_ms": v} for v in (300.0, 310.0, None, 305.0, 295.0)]),
        },
        "all_together": {},
    }
    mh.print_console_report(summary)
    out = capsys.readouterr().out
    assert "startup_ms" in out and "1stRPM ms" in out
    row_m2 = next(line for line in out.splitlines() if line.startswith("M2 FR"))
    row_m3 = next(line for line in out.splitlines() if line.startswith("M3 RL"))
    assert " 730 " in row_m2 and "!" not in row_m2
    assert " 310! " in row_m3
    assert "M3 RL: 1/5" in out and "M2 FR:" not in out.split("startup_ms: спроби")[-1]
