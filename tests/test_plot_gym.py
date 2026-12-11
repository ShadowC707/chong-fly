"""tools/bench/plot_gym.py: CSV + cfraw loading, brain-to-frame time mapping, mode segments, PNG and a short MP4 (synthetic data)."""
from __future__ import annotations

import csv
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


def _make_csv(path: Path) -> None:
    """6 s at 50 Hz: disarmed 1 s -> armed M3 -> TAKEOFF from 2.0 s -> M1 from 3.5 s; KILL never."""
    cols = ["host_ts_s", "seq", "mode", "mode_id", "reason", "status_flags", "hover_cal_pwm", "target_height_mm", "alt_age_ms",
            "flow_age_ms", "tof_age_ms", "alt_height_m", "crsf_r", "crsf_p", "crsf_t", "crsf_y", "gp_thr_us", "rc_gap_ms", "max_rc_gap_1s_ms"]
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
            w.writerow(dict(host_ts_s=1000.0 + t, seq=500 + i, mode=f"M{m}_X", mode_id=m, reason=reason, status_flags=flags,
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
