"""--throttle-rate of gpw70_udp_sender.py: the left stick CHANGES the throttle (rate), keys w/s/W/S step it.

Pure units (stick->rate map, RateThrottle, reset decision, big-digit HUD) plus the REAL sender in a pty:
keys come through the pty, the gamepad is a FIFO that carries Linux js_event frames, the "ESP" is a localhost
UDP socket (optionally answering with 282-byte telemetry). The tests read the throttle channel of every
0xCF54 packet the sender transmits.
"""
from __future__ import annotations

import contextlib
import errno
import io
import os
import pty
import socket
import struct
import subprocess
import sys
import threading
import time
import types
from collections import deque, namedtuple
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SENDER_DIR = REPO_ROOT / "edge" / "embedded" / "esp32_flight"
SENDER = SENDER_DIR / "gpw70_udp_sender.py"
for _p in (SENDER_DIR, REPO_ROOT / "tools" / "bench"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import flight_logger  # noqa: E402
import gpw70_udp_sender as sender  # noqa: E402

linux_only = pytest.mark.skipif(sys.platform != "linux", reason="pty/FIFO-based, Linux bench laptop only")


# --- pure units ----------------------------------------------------------------------------------------

def test_stick_to_rate_deadband_and_scale() -> None:
    f = sender.throttle_stick_to_rate_us_s
    assert f(0) == 0.0
    assert f(-int(0.10 * 32767)) == 0.0 and f(int(0.10 * 32767)) == 0.0        # |stick| <= 10 % holds
    assert f(-32767) == pytest.approx(300.0) and f(32767) == pytest.approx(-300.0)   # up = more, down = less
    assert f(-32768) == pytest.approx(300.0)                                    # raw -32768 is clamped
    assert f(-int(0.55 * 32767)) == pytest.approx(150.0, abs=0.5)               # proportional: (0.55-0.10)/0.90 = 0.5
    assert f(-int(0.1011 * 32767)) == pytest.approx(0.37, abs=0.1)              # continuous at the deadband edge
    assert f(-int(0.55 * 32767), invert=False) == pytest.approx(-150.0, abs=0.5)
    rates = [f(-r) for r in range(0, 32768, 512)]
    assert rates == sorted(rates)                                               # monotonic


def test_rate_throttle_integrates_and_clamps() -> None:
    t = sender.RateThrottle()
    assert t.value() == 1000
    for _ in range(50):                                                         # 1 s at +300 us/s, 20 ms ticks
        t.integrate(300.0, 0.02)
    assert t.value() == 1300
    for _ in range(100):                                                        # 2 s of +300 -> clamped at 1850
        t.integrate(300.0, 0.02)
    assert t.value() == 1850 and t.target <= 1850.0
    for _ in range(300):
        t.integrate(-300.0, 0.02)
    assert t.value() == 1000 and t.target >= 1000.0                             # floor
    t.integrate(300.0, 5.0)                                                     # a 5 s laptop stall is cut to 100 ms
    assert t.value() == 1030
    t.integrate(300.0, -1.0)                                                    # a clock step back changes nothing
    assert t.value() == 1030
    t.reset()
    assert t.value() == 1000 and t.target == 1000.0
    for _ in range(100):                                                        # small deflection accumulates in the float
        t.integrate(0.37, 0.02)
    assert t.target == pytest.approx(1000.74, abs=0.01) and t.value() == 1001


def test_step_keys_limiter_and_clamp() -> None:
    assert sender.THR_STEP_KEYS == {"w": 10, "s": -10, "W": 50, "S": -50}
    assert sender.THR_STEP_MIN_INTERVAL_S == 0.1
    t = sender.RateThrottle()
    # times are exact binary fractions (8.0625 = 8 + 1/16 ...), so the 100 ms comparison has no float noise
    assert t.step(10, 8.0) and t.value() == 1010
    assert not t.step(10, 8.0625) and t.value() == 1010                         # 62 ms: dropped
    assert not t.step(50, 8.09375) and t.value() == 1010                        # 94 ms, other key: one shared limiter
    assert t.step(50, 8.125) and t.value() == 1060                              # 125 ms: accepted
    assert not t.step(-10, 8.125 + 0.0625) and t.value() == 1060                # a dropped press does not restart the clock
    assert t.step(-10, 8.25) and t.value() == 1050
    assert t.step(-50, 8.5) and t.value() == 1000
    assert t.step(-50, 8.75) and t.value() == 1000                              # floor
    t.target = 1830.0
    assert t.step(50, 9.0) and t.value() == 1850                                # ceiling
    assert t.step(50, 9.25) and t.value() == 1850


def _telem(status_flags: int = 0, crsf_t: int = 1000, mode_id: int = 3) -> dict:
    return {"status_flags": status_flags, "crsf_t": crsf_t, "mode_id": mode_id}


def test_freeze_reasons_are_levels_not_resets() -> None:
    f = sender.throttle_rate_freeze_reason
    S = sender
    assert f(True, None, 99.0) is None                                          # no telemetry: nothing to react to
    assert f(False, None, 0.0) == "TX ERR"
    assert f(False, _telem(S.STATUS_RC_HOLD), 0.0) == "TX ERR"
    assert f(True, _telem(S.STATUS_RC_HOLD | S.STATUS_ARMED), 0.1) == "RC HOLD"
    assert f(True, _telem(S.STATUS_ARMED | S.STATUS_LINK_OK), 0.1) is None
    assert f(True, _telem(S.STATUS_RC_HOLD), S.TELEM_FRESH_S) is None           # stale telemetry is not evidence


def test_esp_m3_expo_matches_the_firmware_and_the_bench_data() -> None:
    fwd = sender.esp_m3_throttle_us
    # exact (sender throttle, ESP crsf_t) pairs measured on the 05.12 stand (logs/flight_2026-12-05_220105.csv)
    for thr, crsf in ((1000, 1000), (1134, 1117), (1155, 1135), (1175, 1153), (1278, 1248), (1351, 1317)):
        assert fwd(thr) == pytest.approx(crsf, abs=0.5), (thr, fwd(thr))
    assert fwd(900) == 1000.0 and fwd(2500) == 2000.0                           # clamped like the firmware
    for c in range(1000, 2001, 7):                                              # the inverse really inverts it
        assert fwd(sender.sender_thr_for_esp_output(c, 3)) == pytest.approx(c, abs=1e-6)
    assert sender.sender_thr_for_esp_output(1317, 3) == pytest.approx(1351, abs=0.8)
    # copying crsf_t as it is would drop the throttle: this is what the inverse prevents
    assert fwd(1317) < 1317 - 25 and fwd(1463) < 1463 - 30
    for mode in (1, 2, 4, 5):                                                   # not M3: taken 1:1
        assert sender.sender_thr_for_esp_output(1234, mode) == 1234


def test_sync_target_needs_fresh_telemetry() -> None:
    f = sender.throttle_rate_sync_target
    assert f(None, 0.0) is None
    assert f(_telem(crsf_t=1317), sender.TELEM_FRESH_S) is None                 # stale
    assert f(_telem(crsf_t=1317), 0.1) == pytest.approx(1351, abs=0.8)
    assert f(_telem(crsf_t=1317, mode_id=4), 0.1) == 1317


def test_rearm_guard_needed() -> None:
    g = sender.rearm_guard_needed
    assert sender.TX_OUTAGE_REARM_GUARD_S == 0.8 and sender.ESP_ARM_THR_LIMIT_US == 1050
    assert g(armed=True, link_ok=False, tx_age_s=0.8, thr_us=1000)               # ESP has disarmed itself and would re-arm
    assert g(armed=True, link_ok=False, tx_age_s=5.0, thr_us=1049)
    assert not g(armed=True, link_ok=False, tx_age_s=0.79, thr_us=1000)         # ESP still in RC HOLD, not disarmed yet
    assert not g(armed=True, link_ok=False, tx_age_s=2.0, thr_us=1050)          # the ESP refuses to arm at >= 1050: in flight
    assert not g(armed=True, link_ok=False, tx_age_s=2.0, thr_us=1300)          # never fires (and never disarms) in flight
    assert not g(armed=True, link_ok=True, tx_age_s=2.0, thr_us=1000)           # sends work: no outage
    assert not g(armed=False, link_ok=False, tx_age_s=2.0, thr_us=1000)         # nothing to hold back


def _tick(t: sender.RateThrottle, **kw) -> str | None:
    args = dict(dt_s=0.02, stick_rate_us_s=0.0, reset=False, freeze_cause=None, link_loss_event=False, sync_us=None)
    args.update(kw)
    return t.tick(**args)


def test_freeze_follows_the_esp_and_ignores_stick_and_keys() -> None:
    t = sender.RateThrottle()
    t.target = 1300.0
    assert _tick(t, stick_rate_us_s=300.0) is None and t.value() == 1306        # normal: the stick integrates
    assert _tick(t, freeze_cause="RC HOLD", stick_rate_us_s=300.0, sync_us=1290.0) == "frozen"
    assert t.frozen and t.target == 1290.0                                      # frozen = follows the ESP, not reset to 1000
    for esp_out in (1280.0, 1270.0, 1260.0, 1250.0):                            # the ESP slides down, the target goes with it
        assert _tick(t, freeze_cause="RC HOLD", stick_rate_us_s=300.0, sync_us=esp_out) is None
        assert t.target == esp_out                                              # stick ignored
    assert not t.step(50, 99.0) and t.target == 1250.0                          # keys ignored
    t.integrate(300.0, 0.02)                                                    # the object itself also refuses a stick while frozen
    assert t.target == 1250.0
    assert _tick(t, freeze_cause="RC HOLD", sync_us=None) is None and t.target == 1250.0   # no fresh telemetry: hold the value
    assert _tick(t, sync_us=1246.0) == "synced"                                 # over: one last sync, then control is back
    assert not t.frozen and t.target == 1246.0
    assert t.step(10, 100.0) and t.value() == 1256
    assert _tick(t, freeze_cause="TX ERR") == "frozen" and t.target == 1256.0   # TX error without telemetry: frozen value
    assert _tick(t, sync_us=None) == "kept" and t.value() == 1256 and not t.frozen


def test_link_loss_event_is_a_one_tick_freeze_and_never_a_reset() -> None:
    t = sender.RateThrottle()
    t.target = 1200.0
    assert _tick(t, link_loss_event=True, sync_us=1180.0) == "synced"           # short gap, flag never seen
    assert t.target == 1180.0 and not t.frozen                                  # synced, NOT 1000
    assert _tick(t, link_loss_event=True, sync_us=None) == "kept" and t.target == 1180.0
    assert _tick(t, link_loss_event=True, freeze_cause="RC HOLD", sync_us=1170.0) == "frozen"   # event + flag: stays frozen
    assert t.frozen and t.target == 1170.0


def test_reset_beats_a_freeze_and_thaws() -> None:
    t = sender.RateThrottle()
    t.target = 1400.0
    _tick(t, freeze_cause="RC HOLD")
    assert t.frozen
    assert _tick(t, reset=True, freeze_cause="RC HOLD", link_loss_event=True, sync_us=1390.0) == "reset"
    assert t.value() == 1000 and not t.frozen                                   # KILL / disarm while frozen
    assert _tick(t, stick_rate_us_s=300.0) is None and t.value() == 1006        # control is back


def test_sync_target_is_clamped_to_the_range() -> None:
    t = sender.RateThrottle()
    _tick(t, link_loss_event=True, sync_us=1990.0)
    assert t.value() == 1850
    _tick(t, link_loss_event=True, sync_us=800.0)
    assert t.value() == 1000


def test_big_digits_and_hud_block() -> None:
    glyphs = {d: tuple(sender.render_big_number(d)) for d in "0123456789-"}
    assert len(set(glyphs.values())) == len(glyphs)                             # every glyph is different
    for g in glyphs.values():
        assert len(g) == sender.BIG_ROWS and {len(r) for r in g} == {sender.BIG_DIGIT_CELLS}
    num = sender.render_big_number("1850")
    assert {len(r) for r in num} == {4 * sender.BIG_DIGIT_CELLS + 3 * sender.BIG_GAP_CELLS}

    lines = sender.render_throttle_hud(1230, 1310, armed=True)
    assert len(lines) == 1 + sender.BIG_ROWS
    plain = [sender._ANSI_RE.sub("", ln) for ln in lines]
    assert "THR RATE" in plain[0] and "hEst" in plain[0]
    assert plain[0].index("hEst") == plain[1].index(sender.render_big_number("1310")[0])   # label sits above the hEst digits
    for r in range(sender.BIG_ROWS):
        assert sender.render_big_number("1230")[r] in plain[1 + r]
        assert sender.render_big_number("1310")[r] in plain[1 + r]
    for unknown in (0, None):                                                   # no estimate -> dashes, not "0000"
        dash = [sender._ANSI_RE.sub("", ln) for ln in sender.render_throttle_hud(1000, unknown, armed=False)]
        assert all(sender.render_big_number("----")[r] in dash[1 + r] for r in range(sender.BIG_ROWS))


def test_hud_frame_moves_up_over_the_previous_frame() -> None:
    lines = ["\033[1;32mA\033[0m" + "x" * 99, "b" * 40]                           # 100 visible cells + 40
    text, rows = sender.compose_hud_frame(lines, prev_rows=0, cols=100)
    assert rows == 2 and not text.startswith("\033[") and text.startswith("\r") and text.endswith("\033[J")
    text2, rows2 = sender.compose_hud_frame(lines, prev_rows=rows, cols=100)
    assert text2.startswith("\033[1A\r")                                        # previous frame had 2 rows -> up by 1
    assert sender.hud_rows("y" * 250, 100) == 3 and sender.hud_rows("", 100) == 1
    _, rows3 = sender.compose_hud_frame(["z" * 250, "w"], prev_rows=rows2, cols=100)
    assert rows3 == 4                                                           # a wrapping line counts all its rows


# --- the real sender in a pty ----------------------------------------------------------------------------

Pkt = namedtuple("Pkt", "t seq thr aux1 flags roll pitch yaw target req", defaults=(None,))   # req = the requested mode byte
AX_THR, AX_RT = 1, 4
FULL_UP = -32767


def js_axis(num: int, value: int) -> bytes:
    return struct.pack(sender.JS_EVENT_FMT, 0, value, sender.JS_EVENT_AXIS, num)


def rt_pulse(t: float) -> list[tuple[float, str, object]]:
    """RT trigger pressed and released: one ARM toggle (rising edge above 16000)."""
    return [(t, "js", js_axis(AX_RT, 32767)), (t + 0.05, "js", js_axis(AX_RT, -32767))]


class FakeEsp:
    """Answers every RC packet with a 282-byte telemetry packet; the test flips its fields from the timeline."""

    def __init__(self) -> None:
        self.rc_hold = False
        self.link_loss_total = 0
        self.report_disarmed = False       # ESP refuses / drops ARM although the sender sends aux1 = 1900
        self.hover_est = 1310
        self.crsf_override: int | None = None   # e.g. the throttle the ESP slid down to during RC HOLD
        self.mode_id = 3
        self.reason = 1                    # the ModeReason code in the telemetry (1 = USER_REQ)
        self.takeoff = False               # STATUS_TAKEOFF in the telemetry
        self.autocal = False               # STATUS_AUTOCAL in the telemetry (set together with takeoff by the calibration)
        self.armed = False                 # the ESP's own state, armed like flight_modes.hpp: ARM >= 1700 and throttle < 1050
        self.arm_events = 0                # how many times it armed (a re-arm after a link-loss disarm shows up here)
        self._last_rx: float | None = None
        self._seq = 0

    def reply(self, aux1: int, thr: int) -> bytes:
        now = time.monotonic()
        if self._last_rx is not None and now - self._last_rx > 0.8:
            self.armed = False             # STAGE2: DISARM after 800 ms of silence
        self._last_rx = now
        if aux1 < 1700:
            self.armed = False
        elif not self.armed and thr < 1050:
            self.armed = True              # level-triggered: no ARM edge needed
            self.arm_events += 1
        # without an override the ESP outputs what its M3 expo makes of the sender's throttle (settled slew)
        crsf_t = self.crsf_override if self.crsf_override is not None else int(round(sender.esp_m3_throttle_us(thr)))
        flags = sender.STATUS_LINK_OK
        if self.armed and not self.report_disarmed:
            flags |= sender.STATUS_ARMED
        if self.rc_hold:
            flags |= sender.STATUS_RC_HOLD
        if self.takeoff:
            flags |= sender.STATUS_TAKEOFF
        if self.autocal:
            flags |= sender.STATUS_AUTOCAL
        self._seq += 1
        fields = [
            flight_logger.FLIGHT_TELEM_MAGIC, self._seq, 1_000_000, 0, 20000, 0,
            self.mode_id, 0, self.reason, flags, 0, self.hover_est, 25, 500, 4, 5, 12, 15, 45, 0, 0, 0, 0, 0, 2048, 0, 0, 0,
            1500, 1500, crsf_t, 1500, 1500, 1500, 1500, 1000, 1900,
            1000, 1000, 1000, 1000, 0, 0, 0, 0, 0, 0, 0, 0,
            1245, 340, 85, 482, 500, 5, 100, 0, 0, 0, 0, 110, 50, *([1200] * 64),
            self._seq * 20, 7, 1, -48, self.link_loss_total, 0, 20, 21, 24, 0,
        ]
        raw = flight_logger.FLIGHT_TELEM_STRUCT.pack(*fields)
        return raw[:-2] + struct.pack("<H", flight_logger.crc16_ccitt(raw[:-2]))


def _run(timeline, duration: float, tmp_path: Path, extra: list[str] | None = None, gamepad: bool = True,
         esp: FakeEsp | None = None, stdout_path: Path | None = None) -> list[Pkt]:
    """Run the sender; fire `timeline` items (t_after_first_packet, kind, payload) with kind in key / js / call.
    Returns every 0xCF54 packet the "ESP" socket received."""
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(0.2)
    port = rx.getsockname()[1]
    got: list[tuple[float, tuple]] = []
    stop = threading.Event()

    def collect() -> None:
        while not stop.is_set():
            try:
                data, addr = rx.recvfrom(256)
            except socket.timeout:
                continue
            except OSError:
                return
            if len(data) == sender.FLIGHT_RC_STRUCT.size:
                f = sender.FLIGHT_RC_STRUCT.unpack(data)
                got.append((time.monotonic(), f))
                if esp is not None:
                    try:
                        rx.sendto(esp.reply_rc(f) if hasattr(esp, "reply_rc") else esp.reply(f[7], f[5]), addr)
                    except OSError:
                        return

    th = threading.Thread(target=collect, daemon=True)
    th.start()
    cmd = [sys.executable, str(SENDER), "--ip", "127.0.0.1", "--port", str(port), "--duration", str(duration),
           *(extra or [])]
    fifo_w = None
    if gamepad:
        fifo = tmp_path / "js0"
        os.mkfifo(fifo)
        fifo_w = os.open(fifo, os.O_RDWR)       # O_RDWR never blocks and never fails with ENXIO
        cmd += ["--js", str(fifo)]
    else:
        cmd += ["--no-gamepad"]
    master, slave = pty.openpty()
    out = open(stdout_path, "wb") if stdout_path else None
    proc = subprocess.Popen(cmd, stdin=slave, stdout=out or subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            cwd=str(SENDER_DIR))
    os.close(slave)
    try:
        deadline = time.monotonic() + 15.0
        while not got and time.monotonic() < deadline:
            time.sleep(0.01)
        assert got, "sender never started sending"
        t0 = got[0][0]
        for at, kind, payload in sorted(timeline, key=lambda x: x[0]):
            time.sleep(max(0.0, t0 + at - time.monotonic()))
            if kind == "key":
                os.write(master, payload)
            elif kind == "js":
                os.write(fifo_w, payload)
            elif kind == "js_close":      # the gamepad vanishes: the last writer closes, the sender's read() returns EOF
                os.close(fifo_w)
                fifo_w = None
            elif kind == "js_open":       # the gamepad is back: a writer appears again (the sender re-opens within 1 s)
                fifo_w = os.open(fifo, os.O_RDWR)
            else:
                payload()
        proc.wait(timeout=duration + 15)
    finally:
        if proc.poll() is None:
            proc.kill()
        stop.set()
        th.join(timeout=2)
        os.close(master)
        if fifo_w is not None:
            os.close(fifo_w)
        if out:
            out.close()
        rx.close()
    assert proc.returncode == 0
    assert len(got) > 20
    return [Pkt(t - t0, f[1], f[5], f[7], f[12], f[3], f[4], f[6], f[14], f[11]) for t, f in got]


def at(pkts: list[Pkt], t: float) -> Pkt:
    """The last packet sent at or before t."""
    return [p for p in pkts if p.t <= t][-1]


def window(pkts: list[Pkt], t0: float, t1: float) -> list[Pkt]:
    w = [p for p in pkts if t0 <= p.t <= t1]
    assert len(w) > 5, (t0, t1, len(w))
    return w


def slope(pkts: list[Pkt], t0: float, t1: float) -> float:
    """Least-squares slope of the throttle channel, us/s."""
    w = window(pkts, t0, t1)
    mt = sum(p.t for p in w) / len(w)
    mv = sum(p.thr for p in w) / len(w)
    return sum((p.t - mt) * (p.thr - mv) for p in w) / sum((p.t - mt) ** 2 for p in w)


ARM_SEQ = [(0.10, "js", js_axis(AX_THR, 0)), (0.20, "key", b"3"), *rt_pulse(0.40)]   # M3, centred stick, ARM


@linux_only
def test_centre_holds_the_throttle(tmp_path: Path) -> None:
    timeline = [*ARM_SEQ, (0.80, "key", b"W"), (1.00, "key", b"W")]
    pkts = _run(timeline, 3.0, tmp_path, ["--throttle-rate"], esp=FakeEsp())
    assert at(pkts, 0.7).thr == 1000 and at(pkts, 0.7).aux1 == 1900             # armed, starts from 1000
    hold = window(pkts, 1.15, 2.8)
    assert {p.thr for p in hold} == {1100}, sorted({p.thr for p in hold})     # centre: nothing drifts for 1.6 s
    assert {p.aux1 for p in hold} == {1900}


@linux_only
def test_stick_changes_the_throttle_at_the_right_rate(tmp_path: Path) -> None:
    half_up = js_axis(AX_THR, -int(0.55 * 32767))
    deadband = js_axis(AX_THR, -int(0.09 * 32767))
    timeline = [
        (0.10, "js", js_axis(AX_THR, 0)),
        (0.40, "js", js_axis(AX_THR, FULL_UP)), (1.40, "js", js_axis(AX_THR, 0)),     # +300 us/s for 1 s
        (2.10, "js", half_up), (3.10, "js", js_axis(AX_THR, 0)),                      # +150 us/s for 1 s
        (3.30, "js", deadband),                                                       # inside the deadband: hold
        (4.00, "js", js_axis(AX_THR, 32767)), (5.00, "js", js_axis(AX_THR, 0)),       # -300 us/s for 1 s
    ]
    pkts = _run(timeline, 5.6, tmp_path, ["--throttle-rate"])
    assert at(pkts, 0.35).thr == 1000
    assert slope(pkts, 0.55, 1.25) == pytest.approx(300.0, abs=25.0)
    assert at(pkts, 1.9).thr == pytest.approx(1300, abs=20)
    assert {p.thr for p in window(pkts, 1.55, 2.05)} == {at(pkts, 1.6).thr}       # centre holds
    assert slope(pkts, 2.25, 2.95) == pytest.approx(150.0, abs=20.0)
    assert at(pkts, 3.25).thr == pytest.approx(1450, abs=30)
    flat = window(pkts, 3.35, 3.95)                                               # 9 % stick: no drift at all
    assert max(p.thr for p in flat) - min(p.thr for p in flat) <= 1
    assert slope(pkts, 4.15, 4.85) == pytest.approx(-300.0, abs=25.0)
    assert at(pkts, 5.4).thr == pytest.approx(1150, abs=35)


@linux_only
def test_rate_throttle_is_limited_to_1000_1850(tmp_path: Path) -> None:
    timeline = [
        (0.10, "js", js_axis(AX_THR, 0)),
        (0.30, "js", js_axis(AX_THR, 32767)), (0.90, "js", js_axis(AX_THR, 0)),      # stick down at 1000: stays 1000
        (1.10, "js", js_axis(AX_THR, FULL_UP)),                                      # 850 us at 300 us/s = 2.83 s
    ]
    pkts = _run(timeline, 4.5, tmp_path, ["--throttle-rate"])
    assert min(p.thr for p in pkts) == 1000
    assert max(p.thr for p in pkts) == 1850
    assert {p.thr for p in window(pkts, 4.1, 4.4)} == {1850}


@linux_only
def test_step_keys_and_the_100ms_limit(tmp_path: Path) -> None:
    timeline = [
        (0.30, "key", b"w"), (0.50, "key", b"w"), (0.70, "key", b"W"),               # 1010, 1020, 1070
        (0.90, "key", b"s"), (1.10, "key", b"S"), (1.30, "key", b"S"),               # 1060, 1010, 1000 (floor)
        (1.60, "key", b"www"),                                                       # one write: only the first counts
        (2.00, "key", b"wW"),                                                        # shared limiter: W is dropped
    ]
    pkts = _run(timeline, 2.6, tmp_path, ["--throttle-rate"], gamepad=False)
    seen = [at(pkts, t).thr for t in (0.45, 0.65, 0.85, 1.05, 1.25, 1.50, 1.90, 2.40)]
    assert seen == [1010, 1020, 1070, 1060, 1010, 1000, 1010, 1020], seen


@linux_only
def test_kill_and_disarm_reset_the_target_to_1000(tmp_path: Path) -> None:
    timeline = [
        *ARM_SEQ, (0.80, "key", b"W"), (1.00, "key", b"W"),                          # armed at 1100
        (1.50, "key", b" "),                                                         # KILL
        (1.70, "key", b"r"),                                                         # KILL reset: must not bring 1100 back
        *rt_pulse(2.40), (2.70, "key", b"W"), (2.90, "key", b"W"),                   # arm again, 1100
        *rt_pulse(3.20),                                                             # RT again = disarm
    ]
    pkts = _run(timeline, 4.2, tmp_path, ["--throttle-rate"], esp=FakeEsp())
    assert at(pkts, 1.45).thr == 1100 and at(pkts, 1.45).aux1 == 1900
    k = at(pkts, 1.62)
    assert k.thr == 1000 and k.aux1 == 1000 and k.flags & sender.RC_FLAG_KILL
    after = window(pkts, 1.80, 2.30)
    assert {p.thr for p in after} == {1000} and {p.aux1 for p in after} == {1000}
    assert not any(p.flags & sender.RC_FLAG_KILL for p in after)
    assert at(pkts, 3.05).thr == 1100 and at(pkts, 3.05).aux1 == 1900              # armed in flight again
    gone = window(pkts, 3.40, 4.0)
    assert {p.thr for p in gone} == {1000} and {p.aux1 for p in gone} == {1000}    # disarm -> 1000


@linux_only
def test_kill_resets_a_raised_target_even_when_disarmed(tmp_path: Path) -> None:
    timeline = [
        (0.10, "js", js_axis(AX_THR, 0)),
        (0.30, "key", b"W"),                                                         # disarmed, target 1050
        (0.60, "key", b" "), (0.90, "key", b"r"),                                    # KILL, then reset: 1050 must not come back
    ]
    pkts = _run(timeline, 2.2, tmp_path, ["--throttle-rate"])
    assert at(pkts, 0.5).thr == 1050 and at(pkts, 0.5).aux1 == 1000
    assert at(pkts, 0.7).thr == 1000 and at(pkts, 0.7).flags & sender.RC_FLAG_KILL
    after = window(pkts, 1.0, 2.0)
    assert {p.thr for p in after} == {1000} and not any(p.flags & sender.RC_FLAG_KILL for p in after)


@linux_only
def test_arm_is_refused_while_the_throttle_target_is_above_1000(tmp_path: Path) -> None:
    timeline = [
        (0.10, "js", js_axis(AX_THR, 0)), (0.20, "key", b"3"),
        (0.40, "key", b"w"), *rt_pulse(0.60),                                        # target 1010: ARM must be refused
        (1.40, "key", b"s"), *rt_pulse(1.70),                                        # target 1000: ARM accepted
        *rt_pulse(2.50),                                                             # disarm
        (2.90, "js", js_axis(AX_THR, -int(0.1011 * 32767))), *rt_pulse(3.10),        # stick just beyond the deadband: refused
        (3.80, "js", js_axis(AX_THR, 0)), *rt_pulse(4.00),                           # released: accepted
    ]
    pkts = _run(timeline, 5.0, tmp_path, ["--throttle-rate"], esp=FakeEsp())
    assert at(pkts, 0.55).thr == 1010
    assert {p.aux1 for p in window(pkts, 0.60, 1.35)} == {1000}                  # refused (target > 1000)
    assert at(pkts, 1.95).aux1 == 1900 and at(pkts, 1.95).thr == 1000            # accepted at exactly 1000
    assert {p.aux1 for p in window(pkts, 2.70, 3.05)} == {1000}                  # disarmed
    assert {p.aux1 for p in window(pkts, 3.15, 3.75)} == {1000}                  # refused (stick pushed up)
    assert at(pkts, 4.30).aux1 == 1900


def _fwd(thr: float) -> float:
    """The firmware's M3 expo written out again in the test (not imported from the sender)."""
    r = min(1.0, max(0.0, (thr - 1000.0) / 1000.0))
    return 1000.0 + 1000.0 * (0.85 * r + 0.15 * r * r)


@linux_only
def test_rc_hold_follows_the_esp_throttle_so_nothing_jumps_when_rc_returns(tmp_path: Path) -> None:
    esp = FakeEsp()

    def hold_starts() -> None:
        esp.rc_hold = True
        esp.crsf_override = 1060          # the ESP slid its output down during the hold

    def hold_ends() -> None:
        esp.rc_hold = False

    timeline = [
        *ARM_SEQ, (0.80, "key", b"W"), (1.00, "key", b"W"),                          # armed at 1100 (ESP outputs ~1086)
        (1.30, "call", hold_starts),
        (1.60, "key", b"W"),                                                         # keys ...
        (1.65, "js", js_axis(AX_THR, FULL_UP)), (1.90, "js", js_axis(AX_THR, 0)),    # ... and the stick: both ignored
        (2.00, "call", hold_ends),
        (2.30, "key", b"W"),                                                         # control is back
    ]
    out = tmp_path / "hud.txt"
    pkts = _run(timeline, 3.0, tmp_path, ["--throttle-rate"], esp=esp, stdout_path=out)
    assert at(pkts, 1.25).thr == 1100 and at(pkts, 1.25).aux1 == 1900
    follow = window(pkts, 1.45, 2.28)                                            # from the first tick after the hold started ...
    assert {p.thr for p in follow} <= {1069, 1070, 1071}, sorted({p.thr for p in follow})   # ... right through the end of it:
    assert all(abs(_fwd(p.thr) - 1060) < 1.5 for p in follow)                    # the wire value is the one that keeps the ESP at 1060
    assert {p.aux1 for p in follow} == {1900}                                    # and still armed
    assert max(p.thr for p in window(pkts, 1.3, 2.28)) <= 1100                   # nothing ever above the old value
    assert at(pkts, 2.55).thr in range(1119, 1122)                               # +50 from the followed value: keys work again
    hud = out.read_bytes().decode("utf-8", "replace")
    assert "THR RATE FROZEN" in hud and sender.render_big_number("1100")[0] in hud
    assert sender.render_big_number("1310")[2] in hud                            # hEst from the telemetry


@linux_only
def test_link_loss_without_a_disarm_does_not_reset_the_target(tmp_path: Path) -> None:
    esp = FakeEsp()

    def loss(crsf: int | None) -> None:
        esp.crsf_override = crsf
        esp.link_loss_total += 1

    timeline = [
        *ARM_SEQ, (0.80, "key", b"W"), (1.00, "key", b"W"),                          # 1100, ESP outputs ~1086
        (1.30, "call", lambda: loss(None)),                                          # a gap the ESP counted; its output is unchanged
        (2.00, "call", lambda: loss(1060)),                                          # a gap after which the ESP outputs 1060
        (2.50, "key", b"W"),
    ]
    pkts = _run(timeline, 3.0, tmp_path, ["--throttle-rate"], esp=esp)
    assert {p.aux1 for p in window(pkts, 0.6, 2.9)} == {1900}                    # armed all the time
    same = window(pkts, 1.40, 1.95)
    assert all(1098 <= p.thr <= 1101 for p in same), sorted({p.thr for p in same})   # not 1000, no jump
    after = window(pkts, 2.15, 2.45)
    assert {p.thr for p in after} <= {1069, 1070, 1071}                          # synced to what the ESP outputs now (1060)
    assert min(p.thr for p in pkts if p.t > 1.15) >= 1069                         # never anywhere near 1000
    assert at(pkts, 2.8).thr in range(1119, 1122)                                # keys work after the sync


@linux_only
def test_disarm_from_the_esp_resets_to_1000_even_while_frozen(tmp_path: Path) -> None:
    esp = FakeEsp()

    def stage2() -> None:                 # STAGE2: the ESP disarms, the HOLD flag goes with it
        esp.report_disarmed = True
        esp.rc_hold = False

    timeline = [
        *ARM_SEQ, (0.80, "key", b"W"),                                               # 1050
        (1.20, "call", lambda: setattr(esp, "rc_hold", True)),                       # frozen at 1050
        (1.60, "call", stage2),                                                      # LINK_LOSS_DISARM
        (2.10, "call", lambda: setattr(esp, "report_disarmed", False)),
        *rt_pulse(2.40),                                                             # arm again: allowed, the target is 1000
        (2.80, "key", b"W"),                                                         # and the control is not frozen any more
    ]
    pkts = _run(timeline, 3.4, tmp_path, ["--throttle-rate"], esp=esp)
    assert {p.thr for p in window(pkts, 1.3, 1.55)} == {1050}                    # frozen, not reset
    gone = window(pkts, 1.80, 2.30)
    assert {p.thr for p in gone} == {1000} and {p.aux1 for p in gone} == {1000}  # disarm -> 1000
    assert at(pkts, 2.70).aux1 == 1900 and at(pkts, 2.70).thr == 1000
    assert at(pkts, 3.10).thr == 1050


@linux_only
def test_arm_rejected_resets_the_target(tmp_path: Path) -> None:
    esp = FakeEsp()
    esp.report_disarmed = True            # the ESP never reports ARMED
    timeline = [*ARM_SEQ, (0.52, "key", b"W")]                                       # raised while the ARM request is pending
    pkts = _run(timeline, 1.8, tmp_path, ["--throttle-rate"], esp=esp)
    assert at(pkts, 0.6).thr == 1050 and at(pkts, 0.6).aux1 == 1900
    gone = window(pkts, 0.95, 1.7)
    assert {p.thr for p in gone} == {1000} and {p.aux1 for p in gone} == {1000}  # ARM REJECTED -> disarmed -> 1000


@linux_only
def test_without_the_flag_nothing_changes(tmp_path: Path) -> None:
    timeline = [
        (0.10, "js", js_axis(AX_THR, 0)),
        (0.30, "key", b"w"), (0.50, "key", b"W"), (0.70, "key", b"S"),
        (1.00, "js", js_axis(AX_THR, -16384)),                                       # stick half up: positional throttle
    ]
    out = tmp_path / "hud.txt"
    pkts = _run(timeline, 1.8, tmp_path, [], stdout_path=out)
    assert {p.thr for p in window(pkts, 0.15, 0.95)} == {1000}                   # w/W/S do nothing
    assert at(pkts, 1.40).thr == pytest.approx(1500, abs=2)                      # old behaviour: stick position = throttle
    assert "THR RATE" not in out.read_bytes().decode("utf-8", "replace")


# --- a TX error (sendto() raising OSError) cannot be provoked with a real socket, so main() runs in-process with a
# --- fake UDP socket whose sendto() fails on demand, a FIFO gamepad and the FakeEsp answering through the socket ------

def js_button(num: int, value: int) -> bytes:
    return struct.pack(sender.JS_EVENT_FMT, 0, value, sender.JS_EVENT_BUTTON, num)


BTN_M3, BTN_KILL = 3, 10


class FakeSock:
    def __init__(self, esp: FakeEsp) -> None:
        self.esp = esp
        self.fail = False
        self.sent: list[tuple[float, tuple]] = []
        self.attempts: list[tuple[float, bool]] = []
        self.rxq: deque[bytes] = deque()

    def setblocking(self, flag: bool) -> None:
        pass

    def sendto(self, data: bytes, addr: tuple) -> int:
        now = time.monotonic()
        self.attempts.append((now, self.fail))
        if self.fail:
            raise OSError(errno.ENETUNREACH, "Network is unreachable")
        f = sender.FLIGHT_RC_STRUCT.unpack(data)
        self.sent.append((now, f))
        self.rxq.append(self.esp.reply(f[7], f[5]))            # the ESP answers only what it received
        return len(data)

    def recvfrom(self, n: int):
        if not self.rxq:
            raise BlockingIOError()
        return self.rxq.popleft(), ("127.0.0.1", 4210)

    def close(self) -> None:
        pass


InProc = namedtuple("InProc", "pkts fake esp hud t0")


def _run_inproc(monkeypatch, tmp_path: Path, timeline, duration: float, esp: FakeEsp | None = None) -> InProc:
    esp = esp or FakeEsp()
    fake = FakeSock(esp)
    fifo = tmp_path / "js0"
    os.mkfifo(fifo)
    fifo_w = os.open(fifo, os.O_RDWR)
    shim = types.SimpleNamespace(socket=lambda *a, **k: fake, AF_INET=socket.AF_INET, SOCK_DGRAM=socket.SOCK_DGRAM)
    monkeypatch.setattr(sender, "socket", shim)
    monkeypatch.setattr(sys, "argv", ["gpw70_udp_sender.py", "--js", str(fifo), "--duration", str(duration), "--throttle-rate"])
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))            # not a tty: no raw-mode keyboard, no termios
    out, errors = io.StringIO(), []

    def runner() -> None:
        try:
            with contextlib.redirect_stdout(out):
                sender.main()
        except BaseException as exc:  # noqa: BLE001 - re-raised in the test thread
            errors.append(exc)

    th = threading.Thread(target=runner, daemon=True)
    th.start()
    try:
        deadline = time.monotonic() + 10.0
        while not fake.attempts and time.monotonic() < deadline:
            time.sleep(0.005)
        assert fake.attempts, "sender never tried to send"
        t0 = fake.attempts[0][0]
        for at_s, kind, payload in sorted(timeline, key=lambda x: x[0]):
            time.sleep(max(0.0, t0 + at_s - time.monotonic()))
            if kind == "js":
                os.write(fifo_w, payload)
            else:
                payload(fake)                                         # "call": a function of the FakeSock
        th.join(timeout=duration + 10)
    finally:
        os.close(fifo_w)
    assert not th.is_alive() and not errors, errors
    pkts = [Pkt(t - t0, f[1], f[5], f[7], f[12], f[3], f[4], f[6], f[14]) for t, f in fake.sent]
    return InProc(pkts, fake, esp, out.getvalue(), t0)


def first_after(pkts: list[Pkt], t: float) -> Pkt:
    return [p for p in pkts if p.t > t][0]


def tx_fail(value: bool):
    return lambda fake: setattr(fake, "fail", value)


def inproc_arm_sequence() -> list[tuple[float, str, object]]:
    """M3 by the gamepad button, centred stick, RT pulse = ARM."""
    return [(0.10, "js", js_axis(AX_THR, 0)), (0.15, "js", js_button(BTN_M3, 1)), (0.20, "js", js_button(BTN_M3, 0)),
            *rt_pulse(0.30)]


RAISE_TO_1150 = [(0.50, "js", js_axis(AX_THR, FULL_UP)), (1.00, "js", js_axis(AX_THR, 0))]   # +150 us: well above 1050


@linux_only
def test_tx_error_keeps_armed_and_the_throttle_and_the_sender_keeps_trying(monkeypatch, tmp_path: Path) -> None:
    timeline = [*inproc_arm_sequence(), *RAISE_TO_1150, (1.50, "call", tx_fail(True)), (1.90, "call", tx_fail(False))]
    run = _run_inproc(monkeypatch, tmp_path, timeline, 2.7)                      # a 0.4 s outage in flight
    before = at(run.pkts, 1.45)
    assert before.aux1 == 1900 and 1100 < before.thr < 1200
    assert len([a for a in run.fake.attempts if a[1]]) >= 15                     # it kept trying, every 20 ms
    assert not [p for p in run.pkts if 1.51 < p.t < 1.89]                        # and nothing went out in the outage
    after = [p for p in run.pkts if p.t > 1.9]
    assert after[0].aux1 == 1900 and {p.aux1 for p in after} == {1900}           # `armed` was NOT cleared by the errors
    assert all(abs(p.thr - before.thr) <= 2 for p in after), (before.thr, sorted({p.thr for p in after}))   # throttle unchanged
    assert run.esp.arm_events == 1 and run.esp.armed
    assert "TX ERR" in run.hud and "ESP DISARMED" not in run.hud and "TX OUTAGE" not in run.hud


@linux_only
def test_long_tx_outage_in_flight_the_esp_disarms_and_the_sender_follows_the_telemetry(monkeypatch, tmp_path: Path) -> None:
    timeline = [*inproc_arm_sequence(), *RAISE_TO_1150, (1.50, "call", tx_fail(True)), (2.70, "call", tx_fail(False))]
    run = _run_inproc(monkeypatch, tmp_path, timeline, 3.6)                      # 1.2 s outage: the ESP is in STAGE2
    first = first_after(run.pkts, 2.7)
    assert first.aux1 == 1900 and first.thr > 1100                               # in flight the guard stays out of it
    assert run.esp.arm_events == 1                                               # the ESP (throttle >= 1050) did NOT re-arm
    later = [p for p in run.pkts if p.t > 3.0]
    assert later and {p.aux1 for p in later} == {1000} and {p.thr for p in later} == {1000}   # ESP disarmed -> armed False, 1000
    assert "ESP DISARMED" in run.hud and "TX OUTAGE" not in run.hud


@linux_only
def test_long_tx_outage_on_the_ground_must_not_re_arm_the_esp(monkeypatch, tmp_path: Path) -> None:
    timeline = [*inproc_arm_sequence(), (1.00, "call", tx_fail(True)), (2.20, "call", tx_fail(False)),
                *rt_pulse(3.20)]                                                 # armed at idle (throttle 1000) the whole time
    run = _run_inproc(monkeypatch, tmp_path, timeline, 4.2)
    assert at(run.pkts, 0.9).aux1 == 1900 and run.esp.arm_events >= 1
    first = first_after(run.pkts, 2.2)
    assert first.aux1 == 1000 and first.thr == 1000                              # ARM held low although `armed` is still True
    assert run.esp.arm_events == 2, run.esp.arm_events                            # initial arm + the pilot's own RT at 3.2 s only
    quiet = window(run.pkts, 2.4, 3.1)
    assert {p.aux1 for p in quiet} == {1000}                                     # ESP stays disarmed, sender armed=False
    assert "TX OUTAGE" in run.hud and "ESP DISARMED" in run.hud
    assert at(run.pkts, 3.9).aux1 == 1900 and run.esp.armed                      # the guard is lifted: the pilot can arm again


@linux_only
def test_short_tx_outage_on_the_ground_keeps_arm_high(monkeypatch, tmp_path: Path) -> None:
    timeline = [*inproc_arm_sequence(), (1.00, "call", tx_fail(True)), (1.40, "call", tx_fail(False))]
    run = _run_inproc(monkeypatch, tmp_path, timeline, 2.4)                      # 0.4 s < 0.8 s: the ESP is still armed (HOLD)
    after = [p for p in run.pkts if p.t > 1.4]
    assert {p.aux1 for p in after} == {1900} and run.esp.arm_events == 1 and run.esp.armed
    assert "TX OUTAGE" not in run.hud


@linux_only
def test_arm_is_still_refused_while_the_link_is_down_and_kill_stays_instant(monkeypatch, tmp_path: Path) -> None:
    timeline = [
        (0.10, "js", js_axis(AX_THR, 0)), (0.15, "js", js_button(BTN_M3, 1)), (0.20, "js", js_button(BTN_M3, 0)),
        (0.30, "call", tx_fail(True)), *rt_pulse(0.60),                          # RT while sendto() fails: refused (old behaviour)
        (0.90, "js", js_button(BTN_KILL, 1)), (0.95, "js", js_button(BTN_KILL, 0)),   # KILL during the outage
        (1.10, "call", tx_fail(False)),
        *rt_pulse(1.70),                                                         # link is back, KILL still latched: no arm either
    ]
    run = _run_inproc(monkeypatch, tmp_path, timeline, 2.4)
    first = first_after(run.pkts, 1.1)
    assert first.flags & sender.RC_FLAG_KILL and first.thr == 1000 and first.aux1 == 1000   # KILL is the first thing the ESP hears
    assert {p.aux1 for p in run.pkts} == {1000}                                  # never armed: refused down, KILL latched up
    assert run.esp.arm_events == 0
