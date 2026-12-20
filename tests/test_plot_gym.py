"""tools/bench/plot_gym.py: CSV + cfraw loading, brain-to-frame time mapping, mode segments, PNG and a short MP4 (synthetic data)."""
from __future__ import annotations

import csv
import gzip
import json
import math
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools" / "bench"))
import plot_gym  # noqa: E402

pytest.importorskip("matplotlib")

ARMED, TAKEOFF = 1, 1 << 14


def _make_csv(path: Path, *, tof: bool = False, m5: bool = False) -> None:
    """6 s at 50 Hz: disarmed 1 s -> armed M3 -> TAKEOFF from 2.0 s -> M1 from 3.5 s; KILL never.
    tof: adds the ToF columns (centre window 1.4 m, whole matrix 0.9 m). m5: 3.6..4.0 s M2 + AUTO_LEASE_EXPIRED, then M5 (a lease) 4.0..5.0 s with
    a one-tick hole at 4.5 s (a flickering lease must be merged), then M1 again."""
    cols = ["host_ts_s", "seq", "mode", "mode_id", "reason", "status_flags", "hover_cal_pwm", "target_height_mm", "alt_age_ms",
            "flow_age_ms", "tof_age_ms", "alt_height_m", "crsf_r", "crsf_p", "crsf_t", "crsf_y", "gp_thr_us", "rc_gap_ms", "max_rc_gap_1s_ms"]
    if tof:
        cols += ["tof_min_m", "tof_center_min_m"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for i in range(300):
            t = i * 0.02
            m, reason, flags = (3, "BOOT", 0) if t < 1.0 else (3, "USER_REQ", ARMED)
            if 2.0 <= t < 3.5:
                reason, flags = ("TAKEOFF_START" if t < 3.0 else "TAKEOFF_START"), ARMED | TAKEOFF
            if t >= 3.5:
                m, reason, flags = 1, "TAKEOFF_COMPLETE", ARMED
            if m5 and 3.6 <= t < 4.0:
                m, reason = 2, "AUTO_LEASE_EXPIRED"
            if m5 and 4.0 <= t < 5.0:
                m, reason = (2, "AUTO_LEASE_EXPIRED") if abs(t - 4.5) < 0.005 else (5, "USER_REQ")
            extra = dict(tof_min_m=0.9, tof_center_min_m=1.4) if tof else {}
            w.writerow(dict(**extra, host_ts_s=1000.0 + t, seq=500 + i, mode=f"M{m}_X", mode_id=m, reason=reason, status_flags=flags,
                            hover_cal_pwm=0 if t < 3.5 else 1560, target_height_mm=400, alt_age_ms=10, flow_age_ms=15, tof_age_ms=30,
                            alt_height_m=0.058 if t < 2.4 else min(0.4, 0.058 + (t - 2.4) * 0.3), crsf_r=1500, crsf_p=1500,
                            crsf_t=1000 if t < 2 else 1090 + (t - 2) * 300, crsf_y=1500, gp_thr_us=1000, rc_gap_ms=20, max_rc_gap_1s_ms=22))


def _setpoint(echo: int, r: int, p: int, y: int, valid: bool = True, break_crc: bool = False) -> bytes:
    body = struct.pack("<HIH4HB", plot_gym.AUTO_MAGIC, echo, 40, 1500, r, p, y, 1 if valid else 0)
    x = 0
    for b in body:
        x ^= b
    return body + bytes([x ^ 0xFF if break_crc else x])


def _make_cfraw(path: Path, with_garbage_tail: bool = False) -> None:
    out = bytearray(plot_gym.RAW_MAGIC)
    def rec(t, direction, data):
        out.extend(plot_gym.RAW_RECORD.pack(t, direction, len(data)) + data)
    rec(10.0, 0, b"\x52\xcf" + b"\0" * 280)                       # an rx telemetry datagram: ignored
    rec(10.1, 1, _setpoint(500 + 200, 1520, 1480, 1510))          # answers frame seq 700 (t = 4.0 s)
    rec(10.2, 1, _setpoint(500 + 210, 1530, 1470, 1500, valid=False))
    rec(10.3, 1, _setpoint(99999, 1500, 1500, 1500))              # no such frame in the CSV
    rec(10.4, 1, _setpoint(500 + 220, 1500, 1500, 1500, break_crc=True))
    if with_garbage_tail:
        out.extend(b"\x01\x02\x03")                               # a truncated record header (runner killed mid-write)
    path.write_bytes(bytes(out))


def test_load_csv_decodes_flags_and_time_base(tmp_path: Path) -> None:
    _make_csv(tmp_path / "f.csv")
    d = plot_gym.load_csv(tmp_path / "f.csv")
    assert d["n"] == 300 and d["t"][0] == 0.0 and d["t"][100] == pytest.approx(2.0)
    assert not d["armed"][10] and d["armed"][60] and d["takeoff"][110] and not d["takeoff"][200]


def test_brain_setpoints_are_placed_at_the_frame_they_answer(tmp_path: Path) -> None:
    _make_csv(tmp_path / "f.csv")
    _make_cfraw(tmp_path / "s.cfraw", with_garbage_tail=True)
    d = plot_gym.load_csv(tmp_path / "f.csv")
    b = plot_gym.load_brain(tmp_path / "s.cfraw", d)
    assert b["sent"] == 3 and b["bad"] == 1 and b["unmatched"] == 1          # 3 good CRCs: one has no frame; 1 bad CRC; rx ignored
    assert b["t"] == [pytest.approx(4.0), pytest.approx(4.2)]
    assert b["valid"] == [True, False] and b["r"] == [1520, 1530] and b["p"] == [1480, 1470] and b["y"] == [1510, 1500]


def test_segments_and_reason_events(tmp_path: Path) -> None:
    _make_csv(tmp_path / "f.csv")
    d = plot_gym.load_csv(tmp_path / "f.csv")
    segs = plot_gym.segments(d)
    assert [s[2] for s in segs] == ["DISARM", "M3", "TAKEOFF", "M1 HOVER"]
    assert segs[2][0] == pytest.approx(2.0) and segs[2][1] == pytest.approx(3.5)
    ev = plot_gym.reason_events(d)
    assert [r for _, r in ev] == ["TAKEOFF_START", "TAKEOFF_COMPLETE"] and ev[0][0] == pytest.approx(2.0)
    assert any("TAKEOFF_COMPLETE" in line for line in plot_gym.summary(d, None))


def test_png_with_and_without_the_brain(tmp_path: Path) -> None:
    _make_csv(tmp_path / "f.csv")
    _make_cfraw(tmp_path / "s.cfraw")
    for link in (None, tmp_path / "s.cfraw"):
        out = tmp_path / ("with.png" if link else "without.png")
        assert plot_gym.main(["--csv", str(tmp_path / "f.csv"), *(["--link", str(link)] if link else []), "--out", str(out.with_suffix(""))]) == 0
        png = Path(str(out.with_suffix("")) + "_gym.png")
        assert png.exists() and png.stat().st_size > 20_000 and png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg + ffprobe")
def test_mp4_has_the_requested_frames(tmp_path: Path) -> None:
    _make_csv(tmp_path / "f.csv")
    _make_cfraw(tmp_path / "s.cfraw")
    out = tmp_path / "v"
    assert plot_gym.main(["--csv", str(tmp_path / "f.csv"), "--link", str(tmp_path / "s.cfraw"), "--out", str(out), "--no-png", "--mp4",
                          "--t0", "2.0", "--t1", "3.0", "--fps", "5", "--window", "4"]) == 0
    mp4 = Path(str(out) + "_gym.mp4")
    assert mp4.exists() and mp4.stat().st_size > 2_000
    r = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames",
                        "-of", "default=nw=1:nk=1", str(mp4)], capture_output=True, text=True, timeout=60)
    assert int(r.stdout.strip()) == 6                                         # 1 s * 5 fps + the closing frame


def test_hud_text_shows_mode_reason_height_and_throttle(tmp_path: Path) -> None:
    _make_csv(tmp_path / "f.csv")
    d = plot_gym.load_csv(tmp_path / "f.csv")
    line = plot_gym.hud_text(d, 130)                                           # t = 2.6 s: TAKEOFF
    assert line.startswith("TAKEOFF") and "TAKEOFF_START" in line and "z=0.118" in line.replace(" ", "") or "z=0.1" in line
    assert plot_gym.hud_text(d, 5).startswith("DISARM") and plot_gym.hud_text(d, 250).startswith("M1_X")


# ----------------------------------------------------------------------------------- panels "ToF ahead" and "brain R/P/Y", lease marks
def _make_journal(path: Path, *, gz: bool = True) -> None:
    """A runner journal (session.json[.gz]): frames answering CSV seq 600..649 (t = 2.0..2.98 s); ticks 620..639 ask for AUTO, 630..639 hold a lease,
    one frame has no command (a skipped tick), one answers a seq that is not in the CSV."""
    frames = []
    for k in range(50):
        seq = 600 + k
        trace = None if k == 5 else {"supervised_pwm": [1213.0, 1500.0 + k, 1500.0 - k, 1500.0 + 2 * k],
                                     "issued_pwm": [1213.0, 1500.0 + k, 1500.0 - k, 1500.0 + 2 * k] if 30 <= k < 40 else None}
        frames.append({"time_s": 2.0 + 0.02 * k, "request": "AUTO" if 20 <= k < 40 else "SHADOW", "reason": "ready", "trace": trace,
                       "esp": {"seq": seq}})
    frames.append({"time_s": 9.9, "request": "SHADOW", "reason": "x", "trace": None, "esp": {"seq": 99999}})
    payload = json.dumps({"schema": "x", "frames": frames}).encode()
    path.write_bytes(gzip.compress(payload) if gz else payload)


def test_resolve_link_takes_a_directory_a_cfraw_or_the_journal(tmp_path: Path) -> None:
    _make_cfraw(tmp_path / "session.cfraw")
    assert plot_gym.resolve_link(tmp_path) == (tmp_path / "session.cfraw", None)
    assert plot_gym.resolve_link(tmp_path / "session.cfraw") == (tmp_path / "session.cfraw", None)
    _make_journal(tmp_path / "session.json.gz")
    assert plot_gym.resolve_link(tmp_path) == (tmp_path / "session.cfraw", tmp_path / "session.json.gz")
    assert plot_gym.resolve_link(tmp_path / "session.cfraw") == (tmp_path / "session.cfraw", tmp_path / "session.json.gz")
    assert plot_gym.resolve_link(tmp_path / "session.json.gz") == (tmp_path / "session.cfraw", tmp_path / "session.json.gz")
    (tmp_path / "session.cfraw").unlink()
    assert plot_gym.resolve_link(tmp_path) == (None, tmp_path / "session.json.gz")


@pytest.mark.parametrize("gz", [True, False])
def test_journal_preview_is_placed_at_the_frame_it_answers(tmp_path: Path, gz: bool) -> None:
    _make_csv(tmp_path / "f.csv")
    jpath = tmp_path / ("session.json.gz" if gz else "session.json")
    _make_journal(jpath, gz=gz)
    d = plot_gym.load_csv(tmp_path / "f.csv")
    j = plot_gym.load_journal(jpath, d)
    assert j["frames"] == 51 and j["unmatched"] == 1 and j["no_command"] == 1 and len(j["t"]) == 50
    assert j["t"][0] == pytest.approx(2.0) and j["t"][49] == pytest.approx(2.98)
    assert (j["r"][10], j["p"][10], j["y"][10]) == (1510.0, 1490.0, 1520.0)           # TRPY: index 0 (throttle) is not plotted
    assert math.isnan(j["r"][5]) and math.isnan(j["y"][5])
    assert [i for i, v in enumerate(j["auto"]) if v] == list(range(20, 40)) and [i for i, v in enumerate(j["lease"]) if v] == list(range(30, 40))


def test_spans_merge_short_gaps_and_lease_events_come_from_the_esp_in_m5(tmp_path: Path) -> None:
    assert plot_gym.spans([0.0, 0.02, 0.04, 0.5, 0.52], [True, True, False, True, True], 0.15) == [(0.0, 0.02), (0.5, 0.52)]
    assert plot_gym.spans([0.0, 0.02, 0.06, 0.08], [True, False, True, True], 0.15) == [(0.0, 0.08)]
    _make_csv(tmp_path / "f.csv", m5=True)
    d = plot_gym.load_csv(tmp_path / "f.csv")
    ev = plot_gym.lease_events(d)
    assert [lab for _, lab in ev] == ["LEASE+", "LEASE-"]                                # the one-tick hole at 4.5 s is merged
    assert ev[0][0] == pytest.approx(4.0) and ev[1][0] == pytest.approx(4.98, abs=0.021)
    assert ("AUTO_LEASE_EXPIRED" in [r for _, r in plot_gym.reason_events(d)])           # the other mark the request asks for
    lines = plot_gym.summary(d, None)
    assert any("LEASE+" in line for line in lines) and any("AUTO_LEASE_EXPIRED" in line for line in lines)


def test_panels_follow_the_data(tmp_path: Path) -> None:
    _make_csv(tmp_path / "plain.csv")
    _make_csv(tmp_path / "tof.csv", tof=True)
    _make_journal(tmp_path / "session.json.gz")
    plain, tof = plot_gym.load_csv(tmp_path / "plain.csv"), plot_gym.load_csv(tmp_path / "tof.csv")
    names = lambda d, brain: plot_gym.build_figure(d, brain, dark=False)[2]["names"]
    assert names(plain, None) == ["h", "m", "t", "c", "s", "l"]                           # old CSV, no brain: the six original panels
    assert names(tof, None) == ["h", "m", "t", "c", "tof", "s", "l"]
    brain = plot_gym.load_link(tmp_path, tof)
    assert brain["journal"] is not None
    assert names(tof, brain) == ["h", "m", "t", "c", "tof", "b", "s", "l"]
    only_cfraw = {"t": [], "thr": [], "r": [], "p": [], "y": [], "valid": [], "unmatched": 0, "bad": 0, "sent": 0, "journal": None}
    assert names(tof, only_cfraw) == ["h", "m", "t", "c", "tof", "s", "l"]               # no journal: no brain panel


def test_png_and_mp4_with_the_new_panels(tmp_path: Path) -> None:
    _make_csv(tmp_path / "f.csv", tof=True, m5=True)
    _make_cfraw(tmp_path / "session.cfraw")
    _make_journal(tmp_path / "session.json.gz")
    out = tmp_path / "o"
    assert plot_gym.main(["--csv", str(tmp_path / "f.csv"), "--link", str(tmp_path), "--out", str(out)]) == 0
    png = Path(str(out) + "_gym.png")
    assert png.exists() and png.stat().st_size > 20_000
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        assert plot_gym.main(["--csv", str(tmp_path / "f.csv"), "--link", str(tmp_path), "--out", str(out), "--no-png", "--mp4",
                              "--t0", "3.5", "--t1", "4.5", "--fps", "5", "--window", "4"]) == 0
        assert Path(str(out) + "_gym.mp4").stat().st_size > 2_000


def test_summary_says_when_the_runner_journal_is_missing_and_counts_ticks_when_it_is_there(tmp_path: Path, capsys) -> None:
    _make_csv(tmp_path / "f.csv", tof=True)
    _make_cfraw(tmp_path / "session.cfraw")
    d = plot_gym.load_csv(tmp_path / "f.csv")
    assert any("журналу runner" in line and "нема" in line for line in plot_gym.summary(d, plot_gym.load_link(tmp_path, d)))
    _make_journal(tmp_path / "session.json.gz")
    lines = plot_gym.summary(d, plot_gym.load_link(tmp_path, d))
    assert any("запит AUTO 20 тиків, lease видано 10, перший lease t=2.60 с" in line for line in lines)
    assert any("ToF спереду" in line and "мін 1.40 м" in line for line in lines)


def test_hud_shows_the_front_tof(tmp_path: Path) -> None:
    _make_csv(tmp_path / "a.csv")
    _make_csv(tmp_path / "b.csv", tof=True)
    assert "ToF" not in plot_gym.hud_text(plot_gym.load_csv(tmp_path / "a.csv"), 250)
    assert "ToF=1.40 м" in plot_gym.hud_text(plot_gym.load_csv(tmp_path / "b.csv"), 250)


def test_a_disarmed_m5_is_not_a_lease() -> None:
    d = {"t": [0.0, 0.02, 0.04], "mode_id": [5.0, 5.0, math.nan], "armed": [False, False, True]}
    assert plot_gym.lease_events(d) == []


def test_a_journal_frame_without_an_esp_seq_is_not_glued_to_csv_seq_zero(tmp_path: Path) -> None:
    # the 16-bit seq wraps to 0 about every 22 minutes: a frame that carries no seq must stay unmatched, not land on that CSV row
    d = {"seq": [0.0, 1.0, 2.0], "t": [10.0, 10.02, 10.04]}
    frames = [{"request": "SHADOW", "reason": "x", "trace": {"supervised_pwm": [1200.0, 1500.0, 1500.0, 1500.0]}},
              {"esp": {"seq": 1}, "request": "SHADOW", "reason": "x", "trace": {"supervised_pwm": [1200.0, 1501.0, 1502.0, 1503.0]}}]
    (tmp_path / "session.json").write_text(json.dumps({"frames": frames}))
    j = plot_gym.load_journal(tmp_path / "session.json", d)
    assert j["unmatched"] == 1 and j["t"] == [10.02] and j["r"] == [1501.0]
