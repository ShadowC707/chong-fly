"""tools/bench/flow_sign_check.py: stand test of the PMW3901 flow signs. Synthetic data only: a hand moves the drone 0.3 m and the sensor's counts
are generated from the same formula the tool inverts (counts = shift / (rad_per_pixel * h)), so the tests pin signs, windows, repeats, wrap."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "bench"))
import flow_sign_check as fsc  # noqa: E402

RPP = fsc.RAD_PER_PIXEL
DIST = 0.3


def _build(path: Path, *, sign=(1, 1), swap=False, scale=1.0, h=0.2, squal=80, repeat_frames=True, t_base=100.0, wrap_at=None,
           plan=(("still", 1.0), ("forward", 1.5), ("still", 1.0), ("back", 1.5), ("still", 1.0), ("left", 1.5), ("right", 1.5), ("still", 1.0))):
    """50 Hz frames; the flow sensor updates at 25 Hz, so every second frame repeats the previous counts with a growing flow_age_ms (what the
    firmware sends); the tool must not count a repeat twice. Returns the cue dict."""
    rows, cues, t, i, esp_us = [], [], 0.0, 0, 5_000_000
    last = (0, 0)
    for label, dur in plan:
        t0 = t
        n = int(round(dur * 50))
        vx, vy = (fsc.EXPECTED[label][0], fsc.EXPECTED[label][1])
        for k in range(n):
            phase = (k + 0.5) / n
            speed = DIST / dur * (1 - math.cos(2 * math.pi * phase))            # smooth bell: integrates to DIST over the cue
            fresh = (i % 2 == 0) or not repeat_frames
            if fresh:
                dt = 0.04 if repeat_frames else 0.02
                x_m, y_m = vx * speed * dt * scale, vy * speed * dt * scale
                cx, cy = round(x_m / (RPP * h)), round(y_m / (RPP * h))
                if swap:
                    cx, cy = cy, cx
                last = (cx * sign[0], cy * sign[1])
                age = 5
            else:
                age = 25
            ts = t_base + t
            if wrap_at is not None:
                ts = (ts % wrap_at) if ts >= wrap_at else ts
            rows.append({"host_ts_s": f"{ts % fsc.WRAP_S:.6f}", "esp_ts_us": esp_us, "flow_dx": last[0], "flow_dy": last[1], "flow_age_ms": age,
                         "flow_squal": squal, "alt_height_m": h, "roll_deg": 1.0, "pitch_deg": 1.0})
            t += 0.02
            i += 1
            esp_us += 20000
        cues.append({"label": label, "t0": (t_base + t0) % fsc.WRAP_S, "t1": (t_base + t - 0.02) % fsc.WRAP_S})
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return {"distance_m": DIST, "cues": cues}


def _run(tmp_path, **kw):
    cues = _build(tmp_path / "f.csv", **kw)
    return fsc.analyze(fsc.load_csv(tmp_path / "f.csv"), cues)


def test_signs_as_assumed_are_reported_ok_with_scale_one(tmp_path) -> None:
    r = _run(tmp_path)
    assert r["axes"]["x"]["status"] == "OK" and r["axes"]["y"]["status"] == "OK"
    assert r["axes"]["x"]["scale"] == pytest.approx(1.0, abs=0.08) and r["axes"]["y"]["scale"] == pytest.approx(1.0, abs=0.08)
    assert r["flow_signs_suggested"] == [1, 1] and r["still_drift_m"] < 0.01


@pytest.mark.parametrize("sign", [(-1, 1), (1, -1), (-1, -1)])
def test_inverted_axes_are_detected_independently(tmp_path, sign) -> None:
    r = _run(tmp_path, sign=sign)
    assert r["flow_signs_suggested"] == list(sign)
    assert [r["axes"]["x"]["status"], r["axes"]["y"]["status"]] == [("OK" if s > 0 else "FLIPPED") for s in sign]


def test_swapped_axes_are_not_called_a_sign_problem(tmp_path) -> None:
    r = _run(tmp_path, swap=True)
    assert r["axes"]["x"]["status"] == "SWAPPED" and r["axes"]["y"]["status"] == "SWAPPED"
    assert r["axes"]["x"]["sign"] is None


def test_scale_is_reported_and_flagged_when_far_off(tmp_path) -> None:
    r = _run(tmp_path, scale=0.5)
    assert r["axes"]["x"]["scale"] == pytest.approx(0.5, abs=0.06)
    assert any("поза 0.7…1.4" in line for line in fsc.report(r))
    assert not any("поза 0.7…1.4" in line for line in fsc.report(_run(tmp_path)))


def test_no_motion_response_is_not_a_sign(tmp_path) -> None:
    r = _run(tmp_path, scale=0.0)
    assert r["axes"]["x"]["status"] == "NO_RESPONSE" and r["axes"]["y"]["status"] == "NO_RESPONSE"
    assert r["flow_signs_suggested"] == [1, 1]                                            # no evidence -> keep the assumption, say so in the report
    assert any("відгуку на рух нема" in line for line in fsc.report(r))


def test_repeated_frames_are_not_counted_twice(tmp_path) -> None:
    once = _run(tmp_path, repeat_frames=True)
    d = fsc.load_csv(tmp_path / "f.csv")
    assert 0.45 < sum(d["new"]) / len(d["new"]) < 0.55                                    # every second frame is a repeat
    assert once["axes"]["x"]["scale"] == pytest.approx(1.0, abs=0.08)                    # not 2.0


def test_low_quality_samples_are_ignored(tmp_path) -> None:
    r = _run(tmp_path, squal=10)
    assert r["axes"]["x"]["status"] == "NO_RESPONSE"


def test_wrapped_host_clock_still_selects_the_windows(tmp_path) -> None:
    r = _run(tmp_path, t_base=fsc.WRAP_S - 1.75)                                          # the 32-bit microsecond counter wraps in the middle of the 'forward' window
    assert r["axes"]["x"]["status"] == "OK" and r["axes"]["x"]["scale"] == pytest.approx(1.0, abs=0.08)


def test_still_windows_expose_a_biased_sensor(tmp_path) -> None:
    cues = _build(tmp_path / "f.csv")
    d = fsc.load_csv(tmp_path / "f.csv")
    for i in range(len(d["flow_dx"])):
        d["flow_dx"][i] += 2 if d["new"][i] else 0                                        # constant offset: looks like drift while standing still
    res = fsc.analyze(d, cues)
    assert res["still_drift_m"] > 0.02


def test_height_is_part_of_the_scale(tmp_path) -> None:
    cues = _build(tmp_path / "f.csv", h=0.2)
    d = fsc.load_csv(tmp_path / "f.csv")
    d["alt_height_m"] = [0.4] * len(d["alt_height_m"])                                    # the altimeter claims twice the height -> twice the shift
    assert fsc.analyze(d, cues)["axes"]["x"]["scale"] == pytest.approx(2.0, abs=0.15)


def test_cli_prints_a_report_and_writes_json(tmp_path, capsys) -> None:
    cues = _build(tmp_path / "f.csv", sign=(1, -1))
    (tmp_path / "cues.json").write_text(json.dumps(cues))
    assert fsc.main(["--csv", str(tmp_path / "f.csv"), "--cues", str(tmp_path / "cues.json"), "--json", str(tmp_path / "o.json")]) == 0
    out = capsys.readouterr().out
    assert "вісь Y (вліво): знак ІНВЕРТОВАНИЙ" in out and "(1, -1)" in out
    assert json.loads((tmp_path / "o.json").read_text())["flow_signs_suggested"] == [1, -1]


def test_csv_without_flow_columns_is_refused(tmp_path) -> None:
    (tmp_path / "bad.csv").write_text("a,b\n" + "1,2\n" * 20)
    with pytest.raises(SystemExit, match="нема стовпців"):
        fsc.load_csv(tmp_path / "bad.csv")


def test_a_lost_telemetry_frame_does_not_make_the_held_sample_look_new() -> None:
    # frame 0 shows a 5 ms old sample; frame 1 (20 ms later) the same one (age 25); a frame is lost; frame 2 (40 ms after frame 1) still the same (age 65);
    # frame 3 (20 ms later) shows a genuinely new sample (age 8).
    d = {"host_ts_s": [0.0, 0.02, 0.06, 0.08], "esp_ts_us": [0.0, 20000.0, 60000.0, 80000.0], "flow_age_ms": [5.0, 25.0, 65.0, 8.0]}
    assert fsc.new_sample_mask(d) == [True, False, False, True]


def test_every_frame_fresh_means_every_frame_counts(tmp_path) -> None:
    cues = _build(tmp_path / "f.csv", repeat_frames=False)
    d = fsc.load_csv(tmp_path / "f.csv")
    assert all(d["new"])
    assert fsc.analyze(d, cues)["axes"]["x"]["scale"] == pytest.approx(1.0, abs=0.08)


def test_samples_below_the_sensor_working_height_are_ignored(tmp_path) -> None:
    cues = _build(tmp_path / "f.csv")
    d = fsc.load_csv(tmp_path / "f.csv")
    fwd = next(c for c in cues["cues"] if c["label"] == "forward")
    hit = 0
    for i, t in enumerate(d["host_ts_s"]):
        if fsc.in_window(t, fwd["t0"], fwd["t1"]) and hit < 20:
            d["alt_height_m"][i], d["flow_dx"][i], hit = 0.03, 500, hit + 1                # the drone touches the carpet: the sensor reports garbage
    assert hit == 20
    assert fsc.analyze(d, cues)["axes"]["x"]["scale"] == pytest.approx(1.0, abs=0.25)
