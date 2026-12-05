"""--throttle-rate of gpw70_udp_sender.py: the left stick CHANGES the throttle (rate), keys w/s/W/S step it.

Pure units (stick->rate map, RateThrottle, reset decision, big-digit HUD) plus the REAL sender in a pty:
keys come through the pty, the gamepad is a FIFO that carries Linux js_event frames, the "ESP" is a localhost
UDP socket (optionally answering with 282-byte telemetry). The tests read the throttle channel of every
0xCF54 packet the sender transmits.
"""
from __future__ import annotations

import os
import pty
import socket
import struct
import subprocess
import sys
import threading
import time
from collections import namedtuple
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


def _telem(status_flags: int) -> dict:
    return {"status_flags": status_flags}


def test_forced_reset_reasons() -> None:
    f = sender.throttle_rate_forced_reason
    S = sender
    assert f(False, True, None, 99.0) is None                                   # no telemetry: nothing to react to
    assert f(True, True, _telem(0), 0.0) == "KILL"
    assert f(True, False, _telem(S.STATUS_RC_HOLD), 0.0) == "KILL"             # KILL wins
    assert f(False, False, None, 0.0) == "TX ERR"
    assert f(False, True, _telem(S.STATUS_RC_HOLD | S.STATUS_ARMED), 0.1) == "RC HOLD"
    assert f(False, True, _telem(S.STATUS_ARMED | S.STATUS_LINK_OK), 0.1) is None
    assert f(False, True, _telem(S.STATUS_RC_HOLD), S.TELEM_FRESH_S) is None    # stale telemetry is not evidence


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

Pkt = namedtuple("Pkt", "t seq thr aux1 flags")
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
        self._seq = 0

    def reply(self, aux1: int) -> bytes:
        flags = sender.STATUS_LINK_OK
        if aux1 >= 1500 and not self.report_disarmed:
            flags |= sender.STATUS_ARMED
        if self.rc_hold:
            flags |= sender.STATUS_RC_HOLD
        self._seq += 1
        fields = [
            flight_logger.FLIGHT_TELEM_MAGIC, self._seq, 1_000_000, 0, 20000, 0,
            3, 0, 1, flags, 0, self.hover_est, 25, 500, 4, 5, 12, 15, 45, 0, 0, 0, 0, 0, 2048, 0, 0, 0,
            1500, 1500, 1000, 1500, 1500, 1500, 1500, 1000, 1900,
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
                        rx.sendto(esp.reply(f[7]), addr)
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
    return [Pkt(t - t0, f[1], f[5], f[7], f[12]) for t, f in got]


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
    pkts = _run(timeline, 3.0, tmp_path, ["--throttle-rate"])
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
    pkts = _run(timeline, 4.2, tmp_path, ["--throttle-rate"])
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
    pkts = _run(timeline, 5.0, tmp_path, ["--throttle-rate"])
    assert at(pkts, 0.55).thr == 1010
    assert {p.aux1 for p in window(pkts, 0.60, 1.35)} == {1000}                  # refused (target > 1000)
    assert at(pkts, 1.95).aux1 == 1900 and at(pkts, 1.95).thr == 1000            # accepted at exactly 1000
    assert {p.aux1 for p in window(pkts, 2.70, 3.05)} == {1000}                  # disarmed
    assert {p.aux1 for p in window(pkts, 3.15, 3.75)} == {1000}                  # refused (stick pushed up)
    assert at(pkts, 4.30).aux1 == 1900


@linux_only
def test_telemetry_events_reset_the_target(tmp_path: Path) -> None:
    esp = FakeEsp()

    def hold(v: bool):
        return lambda: setattr(esp, "rc_hold", v)

    def loss():
        esp.link_loss_total += 1

    timeline = [
        *ARM_SEQ, (0.80, "key", b"W"), (1.00, "key", b"W"),                          # armed at 1100
        (1.30, "call", hold(True)), (1.50, "key", b"W"), (1.80, "call", hold(False)),   # RC HOLD: forced 1000, keys ignored
        (2.10, "key", b"W"), (2.30, "key", b"W"),                                    # free again: 1050, 1100
        (2.60, "call", loss),                                                        # ESP counted a link loss: back to 1000
        (2.90, "key", b"W"),                                                         # 1050
        (3.20, "call", lambda: setattr(esp, "report_disarmed", True)),               # ESP drops ARM: sender disarms
    ]
    out = tmp_path / "hud.txt"
    pkts = _run(timeline, 3.9, tmp_path, ["--throttle-rate"], esp=esp, stdout_path=out)
    assert at(pkts, 1.25).thr == 1100 and at(pkts, 1.25).aux1 == 1900
    assert {p.thr for p in window(pkts, 1.45, 1.75)} == {1000}                   # level reason: the W at 1.5 s is ignored
    assert at(pkts, 1.75).aux1 == 1900                                           # still armed (RC HOLD freezes ARM)
    assert {p.thr for p in window(pkts, 1.90, 2.05)} == {1000}                   # nothing jumps back when RC HOLD ends
    assert at(pkts, 2.20).thr == 1050 and at(pkts, 2.55).thr == 1100
    assert at(pkts, 2.75).thr == 1000 and at(pkts, 2.75).aux1 == 1900            # link-loss edge, ARM kept
    assert at(pkts, 3.10).thr == 1050
    gone = window(pkts, 3.50, 3.85)
    assert {p.thr for p in gone} == {1000} and {p.aux1 for p in gone} == {1000}  # ESP DISARMED -> disarm edge
    hud = out.read_bytes().decode("utf-8", "replace")
    assert "THR RATE" in hud
    assert sender.render_big_number("1100")[0] in hud                            # big target digits were drawn
    assert sender.render_big_number("1310")[2] in hud                            # ... and hEst from the telemetry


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
