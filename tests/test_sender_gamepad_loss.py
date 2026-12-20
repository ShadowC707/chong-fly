"""gpw70_udp_sender.py when the gamepad disappears mid-flight (ENODEV / EIO / EOF on the joystick node).

The sender must NOT exit: it keeps sending, centres roll/pitch/yaw, slides the throttle down 150 us/s (rate mode: the
RateThrottle target, absolute mode: from the last sent value), keeps the keyboard alive, shows "GAMEPAD LOST" and re-opens the
device once per second. On return the INIT replay (JS_EVENT_INIT) only updates state; rate mode continues from the slid
value, absolute mode drops ARM (the stick would make the throttle jump) and arming works again with the stick at the bottom.

Units (GamepadLink with a scripted `os`), the REAL sender in a pty with a FIFO gamepad that closes mid-flight, and
main() in-process with a `sender.os` shim whose read()/open() fail with ENODEV / EIO / EOF on demand.
"""
from __future__ import annotations

import csv
import errno
import io
import os
import struct
import sys
import threading
import time
from collections import deque, namedtuple
from pathlib import Path

import pytest

from tests.test_sender_throttle_rate import (
    AX_RT, AX_THR, FULL_UP, ARM_SEQ, FakeEsp, FakeSock, Pkt, at, js_axis, js_button, linux_only, rt_pulse, sender,
    slope, window, _run,
)

import contextlib
import types

AX_ROLL, AX_PITCH, AX_YAW = 2, 3, 0
BTN_KILL = 10
BOTTOM = 32767                      # absolute throttle stick at the bottom = 1000 us


def js_init(ev_type: int, num: int, value: int) -> bytes:
    """What joydev replays right after open(): the current state of every axis / button, flagged JS_EVENT_INIT."""
    return struct.pack(sender.JS_EVENT_FMT, 0, value, ev_type | sender.JS_EVENT_INIT, num)


def init_axis(num: int, value: int) -> bytes:
    return js_init(sender.JS_EVENT_AXIS, num, value)


def init_button(num: int, value: int) -> bytes:
    return js_init(sender.JS_EVENT_BUTTON, num, value)


# =============================================================== units: slide + GamepadLink ====================

def test_slide_throttle_down() -> None:
    f = sender.slide_throttle_down
    assert sender.GAMEPAD_LOST_SLIDE_US_S == 150.0
    assert f(1300.0, 0.02) == pytest.approx(1297.0)             # 150 us/s * 20 ms
    assert f(1001.0, 0.02) == 1000.0 and f(1000.0, 0.02) == 1000.0   # floor
    assert f(1300.0, 5.0) == pytest.approx(1300.0 - 15.0)       # a laptop stall counts for at most 100 ms
    assert f(1300.0, -1.0) == 1300.0                            # never up


class ScriptedOs:
    """`os` for GamepadLink: scripted open() / read() results, everything else is the real os."""

    def __init__(self) -> None:
        self.open_results: deque = deque()
        self.reads: deque = deque()
        self.opened: list[int] = []
        self.closed: list[int] = []
        self.open_calls = 0

    def __getattr__(self, name: str):
        return getattr(os, name)

    def open(self, path, flags):
        self.open_calls += 1
        r = self.open_results.popleft() if self.open_results else FileNotFoundError(errno.ENOENT, "no such device")
        if isinstance(r, BaseException):
            raise r
        self.opened.append(r)
        return r

    def read(self, fd, n):
        r = self.reads.popleft() if self.reads else BlockingIOError(errno.EAGAIN, "empty")
        if isinstance(r, BaseException):
            raise r
        return r

    def close(self, fd):
        self.closed.append(fd)


def _frame(ev_type: int, num: int, value: int) -> bytes:
    return struct.pack(sender.JS_EVENT_FMT, 0, value, ev_type, num)


def _link(monkeypatch) -> tuple[sender.GamepadLink, ScriptedOs]:
    fake = ScriptedOs()
    monkeypatch.setattr(sender, "os", fake)
    fake.open_results.append(7)
    link = sender.GamepadLink("/dev/input/js0")
    link.open()
    return link, fake


@pytest.mark.parametrize("failure", [OSError(errno.ENODEV, "No such device"), OSError(errno.EIO, "I/O error"), b""],
                         ids=["ENODEV", "EIO", "EOF"])
def test_gamepad_link_lost_on_enodev_eio_and_eof(monkeypatch, failure) -> None:
    link, fake = _link(monkeypatch)
    fake.reads.extend([_frame(sender.JS_EVENT_AXIS, 2, 1234), failure])
    events, change = link.poll(10.0)
    assert events == [(1234, sender.JS_EVENT_AXIS, 2)]           # what was read before the failure is still delivered
    assert change == "lost" and link.lost and link.fd is None and fake.closed == [7]
    events, change = link.poll(10.1)                              # lost: no reads, no re-open before the retry time
    assert (events, change) == ([], None) and fake.open_calls == 1


def test_gamepad_link_other_errors_are_not_swallowed(monkeypatch) -> None:
    link, fake = _link(monkeypatch)
    fake.reads.append(OSError(errno.EINVAL, "bug"))
    with pytest.raises(OSError):
        link.poll(1.0)
    link2, fake2 = _link(monkeypatch)
    fake2.reads.append(b"\x00\x01")                               # a short read is not EOF, not a loss
    assert link2.poll(1.0) == ([], None) and not link2.lost


def test_gamepad_link_reopens_once_per_second_and_needs_a_probe(monkeypatch) -> None:
    link, fake = _link(monkeypatch)
    fake.reads.append(OSError(errno.ENODEV, "gone"))
    assert link.poll(10.0)[1] == "lost"
    for t in (10.2, 10.5, 10.99):
        assert link.poll(t) == ([], None)
    assert fake.open_calls == 1                                   # nothing before the 1 s retry time
    assert link.poll(11.0) == ([], None) and fake.open_calls == 2 and link.lost   # open() failed (no node): still lost
    assert link.poll(11.5) == ([], None) and fake.open_calls == 2
    fake.open_results.append(8)                                   # the node exists again, but nobody writes: probe = EOF
    fake.reads.append(b"")
    assert link.poll(12.0) == ([], None) and fake.open_calls == 3 and link.lost and fake.closed[-1] == 8   # FIFO trap
    fake.open_results.append(9)                                   # the probe fails with EIO: still lost
    fake.reads.append(OSError(errno.EIO, "io"))
    assert link.poll(13.0) == ([], None) and link.lost and fake.closed[-1] == 9
    fake.open_results.append(10)                                  # alive but silent: EAGAIN on the probe
    assert link.poll(14.0) == ([], "regained") and not link.lost and link.fd == 10
    assert fake.open_calls == 5                                   # initial + 11.0, 12.0, 13.0, 14.0


def test_gamepad_link_probe_event_is_not_lost_and_net_lost_wins(monkeypatch) -> None:
    link, fake = _link(monkeypatch)
    fake.reads.append(b"")
    assert link.poll(1.0)[1] == "lost"
    fake.open_results.append(8)
    fake.reads.extend([_frame(sender.JS_EVENT_AXIS | sender.JS_EVENT_INIT, 1, -5), _frame(sender.JS_EVENT_AXIS | sender.JS_EVENT_INIT, 2, 7)])
    events, change = link.poll(2.0)                               # the probe consumed the first INIT event: it must come back
    assert change == "regained"
    assert events == [(-5, sender.JS_EVENT_AXIS | sender.JS_EVENT_INIT, 1), (7, sender.JS_EVENT_AXIS | sender.JS_EVENT_INIT, 2)]
    fake.reads.append(OSError(errno.ENODEV, "gone again"))
    assert link.poll(3.0)[1] == "lost"
    fake.open_results.append(9)
    fake.reads.extend([_frame(sender.JS_EVENT_AXIS | sender.JS_EVENT_INIT, 1, 3), OSError(errno.ENODEV, "gone again")])
    events, change = link.poll(4.0)                               # regained, then lost within the same poll
    assert change == "lost" and events == [(3, sender.JS_EVENT_AXIS | sender.JS_EVENT_INIT, 1)] and link.lost


# =============================================================== the real sender in a pty ======================

def _deflect_sticks() -> list[tuple[float, str, object]]:
    return [(1.70, "js", js_axis(AX_ROLL, 20000)), (1.72, "js", js_axis(AX_PITCH, -15000)), (1.74, "js", js_axis(AX_YAW, 12000))]


RATE_FLIGHT = [*ARM_SEQ,
               (0.60, "js", js_axis(AX_THR, FULL_UP)), (1.60, "js", js_axis(AX_THR, 0)),   # target ~1300 (+300 us/s for 1 s)
               *_deflect_sticks()]


@linux_only
def test_rate_mode_gamepad_loss_centres_sticks_slides_throttle_and_keeps_flying(tmp_path: Path) -> None:
    hud = tmp_path / "hud.txt"
    timeline = [*RATE_FLIGHT, (2.00, "js_close", None), (2.60, "key", b"w")]
    pkts = _run(timeline, 4.6, tmp_path, ["--throttle-rate"], stdout_path=hud, esp=FakeEsp())     # _run also asserts exit code 0
    before = at(pkts, 1.95)
    assert 1285 <= before.thr <= 1305 and before.aux1 == 1900
    assert before.roll != 1500 and before.pitch != 1500 and before.yaw != 1500      # the deflection was real
    lost = [p for p in pkts if p.t > 2.08]
    assert {(p.roll, p.pitch, p.yaw) for p in lost} == {(1500, 1500, 1500)}          # sticks centred
    assert {p.aux1 for p in lost} == {1900} and not any(p.flags & sender.RC_FLAG_KILL for p in lost)   # still armed, no KILL
    assert -158 <= slope(pkts, 2.10, 2.55) <= -142                                   # 150 us/s down
    assert -158 <= slope(pkts, 2.75, 3.60) <= -142
    deltas = [b.thr - a.thr for a, b in zip(window(pkts, 2.45, 2.80), window(pkts, 2.45, 2.80)[1:])]
    assert 5 <= max(deltas) <= 9                                                     # the keyboard `w` (+10) still works
    assert at(pkts, 4.5).thr == 1000 and at(pkts, 4.5).aux1 == 1900                  # the floor; still armed
    text = hud.read_bytes().decode("utf-8", "replace")
    assert "GAMEPAD LOST" in text                                                    # visible although there is no telemetry
    assert "\x1b[1;41m GAMEPAD LOST \x1b[0m" in text                                 # the persistent red banner, not only the 5 s notice


@linux_only
def test_keyboard_kill_works_while_the_gamepad_is_lost(tmp_path: Path) -> None:
    timeline = [*RATE_FLIGHT, (2.00, "js_close", None), (2.60, "key", b"k")]
    pkts = _run(timeline, 3.4, tmp_path, ["--throttle-rate"])
    after = [p for p in pkts if p.t > 2.75]
    assert after and all(p.flags & sender.RC_FLAG_KILL and p.thr == 1000 and p.aux1 == 1000 for p in after)


@linux_only
def test_rate_mode_regain_continues_from_the_slid_value_and_init_events_fire_no_actions(tmp_path: Path) -> None:
    init = [init_axis(AX_THR, 0), init_axis(AX_ROLL, 20000), init_axis(AX_PITCH, 0), init_axis(AX_YAW, 0),
            init_axis(AX_RT, 32767),                    # RT HELD when the gamepad comes back: must not toggle ARM
            init_button(BTN_KILL, 1)]                   # Back (KILL) held: must not latch KILL
    timeline = [*RATE_FLIGHT, (2.00, "js_close", None), (3.00, "js_open", None),
                *[(3.02 + 0.005 * i, "js", f) for i, f in enumerate(init)]]
    pkts = _run(timeline, 6.0, tmp_path, ["--throttle-rate"], esp=FakeEsp())
    rest = [p for p in pkts if p.t > 2.08]
    assert {p.aux1 for p in rest} == {1900}                                          # no ARM toggle, ever
    assert not any(p.flags & sender.RC_FLAG_KILL for p in pkts)                      # no KILL latch from the INIT replay
    w = window(pkts, 2.0, 6.0)
    assert max(abs(b.thr - a.thr) for a, b in zip(w, w[1:])) <= 4                    # no throttle jump anywhere
    regained = [p for p in pkts if p.t > 4.3 and p.roll != 1500]
    assert regained and abs(regained[-1].roll - sender.axis_to_us(20000, deadband=0.04)) <= 1   # the sticks work again
    held = window(pkts, 4.4, 5.9)                                                    # stick centred again: the target HOLDS
    assert max(p.thr for p in held) - min(p.thr for p in held) <= 1 and 1000 < held[0].thr <= 1155   # slid for 1..2 s first


@linux_only
def test_rate_mode_after_the_regain_a_real_rt_edge_still_toggles_arm(tmp_path: Path) -> None:
    timeline = [*RATE_FLIGHT, (2.00, "js_close", None), (3.00, "js_open", None), (3.02, "js", init_axis(AX_RT, 32767)),
                (4.50, "js", js_axis(AX_RT, -32767)),    # released ...
                *rt_pulse(4.80)]                         # ... and a real press: toggles (disarm)
    pkts = _run(timeline, 6.0, tmp_path, ["--throttle-rate"], esp=FakeEsp())
    assert at(pkts, 4.4).aux1 == 1900 and at(pkts, 4.7).aux1 == 1900
    assert at(pkts, 5.5).aux1 == 1000


@linux_only
def test_init_events_at_startup_fire_no_actions(tmp_path: Path) -> None:
    pkts = _run([(0.05, "js", init_button(BTN_KILL, 1)), (0.06, "js", init_axis(AX_RT, 32767))], 1.2, tmp_path)
    assert not any(p.flags & sender.RC_FLAG_KILL for p in pkts)


ABS_STICK_UP = -10000                                # throttle_axis_to_us(-10000) = 1305
ABS_FLIGHT = [(0.10, "js", js_axis(AX_THR, BOTTOM)), (0.20, "key", b"3"), *rt_pulse(0.40),
              (0.90, "js", js_axis(AX_THR, ABS_STICK_UP)), *_deflect_sticks()]


@linux_only
def test_absolute_mode_gamepad_loss_slides_from_the_last_value_and_regain_drops_arm(tmp_path: Path) -> None:
    thr_up = sender.throttle_axis_to_us(ABS_STICK_UP)
    timeline = [*ABS_FLIGHT, (2.00, "js_close", None), (3.20, "js_open", None),
                (3.22, "js", init_axis(AX_THR, ABS_STICK_UP)), (3.23, "js", init_axis(AX_RT, -32767)),
                (4.50, "js", js_axis(AX_THR, BOTTOM)),    # stick down ...
                *rt_pulse(5.00)]                           # ... re-arm works
    pkts = _run(timeline, 6.2, tmp_path, esp=FakeEsp())
    before = at(pkts, 1.95)
    assert before.thr == thr_up and before.aux1 == 1900 and before.roll != 1500
    lost = window(pkts, 2.10, 3.10)
    assert {(p.roll, p.pitch, p.yaw) for p in lost} == {(1500, 1500, 1500)} and {p.aux1 for p in lost} == {1900}
    assert -158 <= slope(pkts, 2.10, 3.10) <= -142                                  # the same 150 us/s as in rate mode
    assert thr_up - 175 <= at(pkts, 3.15).thr <= thr_up - 160 + 5                   # slid from the last sent value, no step
    # after the regain (INIT events at 3.22 s restore the stick position) ARM is DROPPED: aux1 = 1000 and the throttle channel shows the
    # stick again (thr_up). Nothing re-arms by itself while the stick is up and RT is not pressed (4.9 s). At 4.5 s the stick goes to the
    # bottom, at 5.0 s a real RT press arms again (aux1 = 1900 afterwards).
    assert at(pkts, 4.4).aux1 == 1000 and at(pkts, 4.4).thr == thr_up
    assert at(pkts, 4.9).aux1 == 1000
    assert at(pkts, 5.9).aux1 == 1900


@linux_only
def test_absolute_mode_keeps_the_target_height_and_the_keyboard_kill_and_reset_work_while_lost(tmp_path: Path) -> None:
    # M1/M2 take the target height from the throttle stick: a lost gamepad must neither step it down to the bottom value
    # nor leave a stale stick that blocks the keyboard's KILL reset ([r] needs the throttle below 1050)
    timeline = [*ABS_FLIGHT, (2.00, "js_close", None), (2.60, "key", b"k"), (3.00, "key", b"r")]
    pkts = _run(timeline, 4.0, tmp_path)
    up_mm = sender.throttle_axis_to_target_mm(ABS_STICK_UP)
    assert at(pkts, 1.95).target == up_mm and up_mm != sender.throttle_axis_to_target_mm(BOTTOM)
    assert {p.target for p in window(pkts, 2.10, 2.55)} == {up_mm}                  # held, not stepped to the bottom value
    killed = window(pkts, 2.75, 2.95)
    assert all(p.flags & sender.RC_FLAG_KILL and p.thr == 1000 and p.aux1 == 1000 for p in killed)
    reset = [p for p in pkts if p.t > 3.2]
    assert reset and not any(p.flags & sender.RC_FLAG_KILL for p in reset)           # [r] works: the stale stick was cleared


@linux_only
def test_absolute_mode_arm_is_refused_with_the_stick_up_after_the_regain(tmp_path: Path) -> None:
    timeline = [*ABS_FLIGHT, (2.00, "js_close", None), (3.00, "js_open", None),
                (3.02, "js", init_axis(AX_THR, ABS_STICK_UP)), (3.03, "js", init_axis(AX_RT, -32767)),
                *rt_pulse(4.60)]                          # stick still up: refused
    pkts = _run(timeline, 5.6, tmp_path)
    assert at(pkts, 4.4).aux1 == 1000 and at(pkts, 5.5).aux1 == 1000


@linux_only
def test_rc_hold_has_priority_over_the_gamepad_slide_in_rate_mode(tmp_path: Path) -> None:
    esp = FakeEsp()
    esp_out = 1100

    def hold_on() -> None:
        esp.rc_hold = True
        esp.crsf_override = esp_out

    def hold_off() -> None:
        esp.rc_hold = False
        esp.crsf_override = None

    csv_path = tmp_path / "flight.csv"
    timeline = [*RATE_FLIGHT, (2.00, "js_close", None), (2.50, "call", hold_on), (3.30, "call", hold_off)]
    pkts = _run(timeline, 4.4, tmp_path, ["--throttle-rate", "--log", "--log-out", str(csv_path)], esp=esp)
    follow = window(pkts, 2.75, 3.25)                                                # frozen by RC HOLD: follows the ESP
    want = sender.sender_thr_for_esp_output(esp_out, 3)
    assert all(abs(p.thr - want) <= 1.5 for p in follow), (want, sorted({p.thr for p in follow}))
    assert -158 <= slope(pkts, 3.60, 4.20) <= -142                                    # hold over: the slide resumes from there
    ramp = window(pkts, 3.20, 3.60)
    assert max(abs(b.thr - a.thr) for a, b in zip(ramp, ramp[1:])) <= 4              # no jump when RC HOLD ends
    assert want - 45 <= at(pkts, 3.55).thr <= want                                   # slid on from the followed value, not from the old target
    rows = list(csv.DictReader(csv_path.open()))
    flags = [r["gp_lost"] for r in rows]
    assert "gp_lost" in rows[0] and flags[0] == "0" and flags[-1] == "1"


# =============================================================== in-process, `sender.os` shim: ENODEV / EIO / EOF ==

class JsShim:
    """`sender.os` with a scriptable joystick: frames to deliver and a failure mode for read() / open()."""

    def __init__(self) -> None:
        self.frames: deque[bytes] = deque()
        self.read_fail: object = None            # None | errno | "EOF"
        self.open_fail: int | None = None
        self.opens: list[float] = []
        self.fds: set[int] = set()

    def __getattr__(self, name: str):
        return getattr(os, name)

    def open(self, path, flags):
        self.opens.append(time.monotonic())
        if self.open_fail is not None:
            raise OSError(self.open_fail, "open failed")
        fd = 900 + len(self.opens)
        self.fds.add(fd)
        return fd

    def read(self, fd, n):
        if fd not in self.fds:
            return os.read(fd, n)
        if self.read_fail == "EOF":
            return b""
        if self.read_fail is not None:
            raise OSError(self.read_fail, "read failed")
        if self.frames:
            return self.frames.popleft()
        raise BlockingIOError(errno.EAGAIN, "empty")

    def close(self, fd):
        if fd in self.fds:
            self.fds.discard(fd)
        else:
            os.close(fd)


ShimRun = namedtuple("ShimRun", "pkts shim fake hud")


def _run_shim(monkeypatch, tmp_path: Path, timeline, duration: float, extra: list[str] | None = None) -> ShimRun:
    shim = JsShim()
    fake = FakeSock(FakeEsp())
    node = tmp_path / "js0"
    node.write_text("")                                                              # os.path.exists() at startup
    sock_shim = types.SimpleNamespace(socket=lambda *a, **k: fake, AF_INET=sender.socket.AF_INET, SOCK_DGRAM=sender.socket.SOCK_DGRAM)
    monkeypatch.setattr(sender, "socket", sock_shim)
    monkeypatch.setattr(sender, "os", shim)
    monkeypatch.setattr(sys, "argv", ["gpw70_udp_sender.py", "--js", str(node), "--duration", str(duration), "--throttle-rate", *(extra or [])])
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    out, errors = io.StringIO(), []

    def runner() -> None:
        try:
            with contextlib.redirect_stdout(out):
                sender.main()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    th = threading.Thread(target=runner, daemon=True)
    th.start()
    deadline = time.monotonic() + 10.0
    while not fake.attempts and time.monotonic() < deadline:
        time.sleep(0.005)
    assert fake.attempts, "sender never tried to send"
    t0 = fake.attempts[0][0]
    for at_s, kind, payload in sorted(timeline, key=lambda x: x[0]):
        time.sleep(max(0.0, t0 + at_s - time.monotonic()))
        if kind == "js":
            shim.frames.append(payload)
        else:
            payload(shim)
    th.join(timeout=duration + 10)
    assert not th.is_alive() and not errors, errors
    pkts = [Pkt(t - t0, f[1], f[5], f[7], f[12], f[3], f[4], f[6], f[14]) for t, f in fake.sent]
    shim.opens = [t - t0 for t in shim.opens]
    return ShimRun(pkts, shim, fake, out.getvalue())


def _gone(how):
    def f(shim: JsShim) -> None:
        shim.read_fail = "EOF" if how == "EOF" else how
        shim.open_fail = errno.ENOENT if how == errno.ENODEV else None      # an unplugged joydev has no node; a FIFO / EIO does
    return f


def _back(shim: JsShim) -> None:
    shim.read_fail = None
    shim.open_fail = None
    shim.frames.extend([init_axis(AX_THR, 0), init_axis(AX_RT, 32767)])


SHIM_ARM = [(0.10, "js", js_axis(AX_THR, 0)), (0.15, "js", js_button(3, 1)), (0.20, "js", js_button(3, 0)), *rt_pulse(0.30),
            (0.50, "js", js_axis(AX_THR, FULL_UP)), (1.00, "js", js_axis(AX_THR, 0)),
            (1.20, "js", js_axis(AX_ROLL, 20000))]


@linux_only
@pytest.mark.parametrize("how", [errno.ENODEV, errno.EIO, "EOF"], ids=["ENODEV", "EIO", "EOF"])
def test_enodev_eio_eof_do_not_stop_the_sender_and_it_reopens_every_second(monkeypatch, tmp_path: Path, how) -> None:
    timeline = [*SHIM_ARM, (1.50, "call", _gone(how)), (3.60, "call", _back)]
    run = _run_shim(monkeypatch, tmp_path, timeline, 5.2)
    assert not run.shim.fds                                                   # every fd it opened was closed again (no leak)
    w = window(run.pkts, 0.4, 5.0)
    assert max(b.t - a.t for a, b in zip(w, w[1:])) < 0.08                    # it never stalled or exited: packets every ~20 ms
    assert {p.aux1 for p in run.pkts if p.t > 0.5} == {1900}                  # armed throughout, RT held at the INIT did not toggle
    lost = [p for p in run.pkts if 1.60 < p.t < 3.5]
    assert {(p.roll, p.pitch, p.yaw) for p in lost} == {(1500, 1500, 1500)}
    assert -158 <= slope(run.pkts, 1.65, 2.40) <= -142                         # ~1150 at the loss -> the floor at ~2.5 s
    assert at(run.pkts, 3.0).thr == 1000 and at(run.pkts, 3.0).aux1 == 1900
    tries = [t for t in run.shim.opens if 1.5 < t < 3.7]
    assert 1 <= len(tries) <= 3, tries                                        # about once per second, not every tick
    assert all(b - a >= 0.95 for a, b in zip(tries, tries[1:]))
    assert "GAMEPAD LOST" in run.hud
    assert any(t > 3.6 for t in run.shim.opens) or run.shim.fds                # it got a live fd back
    after = [p for p in run.pkts if p.t > 4.9]
    assert after and all(abs(b.thr - a.thr) <= 4 for a, b in zip(after, after[1:]))   # no jump on the way back
