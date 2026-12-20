"""Sender side of the auto take-off (11.12): the `t` key / --btn-takeoff, the RC flag, the HUD notices and the throttle that
follows the ESP while it runs the ramp.

The ESP here is `TakeoffEsp`, a SMALL MODEL OF THE CONTRACT (which RC packet starts / aborts a take-off), not the firmware: the
firmware itself is tested in edge/embedded/esp32_flight/tests/test_flight_modes_host.cpp (tests 34-42). The contract the two sides
share: the flag acts on its rising edge; roll / pitch / yaw off centre or req_mode == M3 abort it; the THROTTLE channel is not an
abort criterion (the rate-mode sender sends the ramp value back to the ESP while it runs).
"""
from __future__ import annotations

import re
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_sender_throttle_rate import (  # noqa: E402  (also fixes sys.path)
    ARM_SEQ, AX_THR, FULL_UP, FakeEsp, SENDER, _run, at, js_axis, linux_only, sender, window, flight_logger,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HPP = REPO_ROOT / "edge/embedded/esp32_flight/include/flight_protocol.hpp"

REASON_CODES = {name: code for name, code in (
    ("TAKEOFF_START", 13), ("TAKEOFF_COMPLETE", 14), ("TAKEOFF_TIMEOUT", 15), ("TAKEOFF_ABORT_STICKS", 16),
    ("TAKEOFF_ABORT_TILT", 17), ("TAKEOFF_ABORT_ALT_LOST", 18), ("DENY_TAKEOFF", 19), ("TAKEOFF_ABORT_USER", 20),
    ("TAKEOFF_ABORT_RC_HOLD", 21), ("CAL_START", 22), ("CAL_COMPLETE", 23), ("CAL_TIMEOUT", 24), ("CAL_ABORT_HIGH", 25),
    ("CAL_RESULT_BAD", 26))}


# --- the C++ header and the Python tables must agree -------------------------------------------------------------

def _hpp_enum() -> dict[str, int]:
    body = re.search(r"enum class ModeReason : uint8_t \{(.*?)\};", HPP.read_text(), re.S).group(1)
    return {m.group(1): int(m.group(2)) for m in re.finditer(r"^\s*([A-Z0-9_]+)\s*=\s*(\d+)", body, re.M)}


def test_reason_codes_match_the_cpp_enum_in_logger_and_sender() -> None:
    cpp = _hpp_enum()
    assert {k: cpp[k] for k in REASON_CODES} == REASON_CODES
    assert {v: k for k, v in cpp.items()} == flight_logger.REASON_NAMES        # every code, same names, nothing missing
    assert set(sender.REASON_SHORT) == set(cpp)                                # the HUD has a short name for every reason
    assert set(sender.TAKEOFF_NOTICES) <= set(cpp) and set(sender.TAKEOFF_END_REASONS) <= set(cpp)


def test_flag_and_status_bit_match_the_cpp_header() -> None:
    text = HPP.read_text()
    assert int(re.search(r"kRcFlagTakeoff\s*=\s*(0x[0-9A-Fa-f]+)", text).group(1), 16) == sender.RC_FLAG_TAKEOFF == 0x40
    assert int(re.search(r"kStatusTakeoff\s*=\s*\(1u << (\d+)\)", text).group(1)) == 14
    assert sender.STATUS_TAKEOFF == 1 << 14
    taken = {int(m.group(1), 16) for m in re.finditer(r"kRcFlag\w+\s*=\s*(0x[0-9A-Fa-f]+)", text)}
    assert len(taken) == len(re.findall(r"kRcFlag\w+\s*=", text))              # no two flags share a bit


def test_autocal_flag_and_status_bit_match_the_cpp_header() -> None:
    text = HPP.read_text()
    assert int(re.search(r"kRcFlagAutoCal\s*=\s*(0x[0-9A-Fa-f]+)", text).group(1), 16) == sender.RC_FLAG_AUTOCAL == 0x80
    assert int(re.search(r"kStatusAutoCal\s*=\s*\(1u << (\d+)\)", text).group(1)) == 15 and sender.STATUS_AUTOCAL == 1 << 15
    assert flight_logger.decode_telem is not None


def test_decode_telem_reports_the_autocal_bit() -> None:
    esp = FakeEsp()
    esp.takeoff, esp.autocal, esp.reason = True, True, 22
    row = flight_logger.decode_telem(esp.reply(1900, 1000), 1_000_000)
    assert row["autocal"] == 1 and row["takeoff"] == 1 and row["reason"] == "CAL_START"
    esp.takeoff, esp.autocal, esp.reason = True, False, 13
    row = flight_logger.decode_telem(esp.reply(1900, 1000), 1_000_000)
    assert row["autocal"] == 0 and row["takeoff"] == 1                         # a plain take-off is not a calibration


def test_decode_telem_reports_the_takeoff_bit_and_the_new_reasons() -> None:
    esp = FakeEsp()
    esp.takeoff, esp.reason = True, 13
    row = flight_logger.decode_telem(esp.reply(1900, 1000), 1_000_000)
    assert row["takeoff"] == 1 and row["reason"] == "TAKEOFF_START"
    esp.takeoff, esp.reason = False, 15
    row = flight_logger.decode_telem(esp.reply(1900, 1000), 1_000_000)
    assert row["takeoff"] == 0 and row["reason"] == "TAKEOFF_TIMEOUT"


# --- pure units ------------------------------------------------------------------------------------------------

def _telem(armed: bool = True, mode_id: int = 3, flags: int = 0) -> dict:
    return {"status_flags": (sender.STATUS_ARMED if armed else 0) | flags, "mode_id": mode_id}


@pytest.mark.parametrize("telem,age,kill,lost,thr,expect", [
    (_telem(), 0.1, False, False, 1000, None),
    (_telem(), 0.1, False, False, 1049, None),
    (_telem(), 0.1, False, False, 1050, "throttle"),
    (_telem(), 0.1, True, False, 1000, "KILL"),
    (_telem(), 0.1, False, True, 1000, "gamepad"),
    (None, 0.0, False, False, 1000, "telemetry"),
    (_telem(), 0.6, False, False, 1000, "telemetry"),
    (_telem(armed=False), 0.1, False, False, 1000, "not armed"),
    (_telem(flags=sender.STATUS_TAKEOFF), 0.1, False, False, 1000, "already running"),
    (_telem(flags=sender.STATUS_RC_HOLD), 0.1, False, False, 1000, "RC HOLD"),
    (_telem(mode_id=1), 0.1, False, False, 1000, "M1"),
    (_telem(mode_id=2), 0.1, False, False, 1000, "M2"),
    (_telem(mode_id=5), 0.1, False, False, 1000, "M5"),
])
def test_takeoff_block_reason(telem, age, kill, lost, thr, expect) -> None:
    got = sender.takeoff_block_reason(telem, age, kill, lost, thr)
    if expect is None:
        assert got is None
    else:
        assert got is not None and got.startswith("t refused") and expect in got


def test_rate_throttle_follows_the_esp_during_the_takeoff_and_syncs_once_at_the_end() -> None:
    f = sender.throttle_rate_freeze_reason
    t = _telem(flags=sender.STATUS_TAKEOFF)
    assert f(True, t, 0.1) == "TAKEOFF"
    assert f(True, _telem(), 0.1) is None
    assert f(True, t, 0.6) is None                                              # stale telemetry: nothing to follow
    assert f(False, t, 0.1) == "TX ERR"                                         # link problems win ...
    assert f(True, _telem(flags=sender.STATUS_TAKEOFF | sender.STATUS_RC_HOLD), 0.1) == "RC HOLD"   # ... both of them
    r = sender.RateThrottle()
    assert r.tick(dt_s=0.02, stick_rate_us_s=300.0, reset=False, freeze_cause="TAKEOFF", link_loss_event=False, sync_us=1200.0) == "frozen"
    for esp_out in (1212.0, 1224.0, 1236.0):
        r.tick(dt_s=0.02, stick_rate_us_s=300.0, reset=False, freeze_cause="TAKEOFF", link_loss_event=False, sync_us=esp_out)
        assert r.target == esp_out                                              # the stick (+300 us/s) is ignored
    assert r.tick(dt_s=0.02, stick_rate_us_s=0.0, reset=False, freeze_cause=None, link_loss_event=False, sync_us=1240.0) == "synced"
    assert r.target == 1240.0 and not r.frozen


def test_block_reason_names_the_key_and_the_autocal_status_follows_the_esp_like_the_takeoff() -> None:
    assert sender.takeoff_block_reason(_telem(), 0.1, False, False, 1000, key="p") is None
    got = sender.takeoff_block_reason(_telem(armed=False), 0.1, False, False, 1000, key="p")
    assert got is not None and got.startswith("p refused") and "not armed" in got
    got = sender.takeoff_block_reason(_telem(flags=sender.STATUS_TAKEOFF | sender.STATUS_AUTOCAL), 0.1, False, False, 1000, key="p")
    assert got is not None and got.startswith("p refused") and "already running" in got       # no second request over a running one
    f = sender.throttle_rate_freeze_reason
    assert f(True, _telem(flags=sender.STATUS_TAKEOFF | sender.STATUS_AUTOCAL), 0.1) == "TAKEOFF"   # the same follow cause as the take-off
    assert f(True, _telem(flags=sender.STATUS_TAKEOFF), 0.1) == "TAKEOFF"
    assert f(True, _telem(flags=sender.STATUS_TAKEOFF | sender.STATUS_AUTOCAL | sender.STATUS_RC_HOLD), 0.1) == "RC HOLD"


def test_cal_end_reasons_are_handled_like_the_emergency_take_off_aborts() -> None:
    for why in ("CAL_TIMEOUT", "CAL_ABORT_HIGH", "CAL_RESULT_BAD"):
        assert why in sender.TAKEOFF_END_REASONS and why in sender.TAKEOFF_LAND_REASONS and why in sender.TAKEOFF_NOTICES
    assert "CAL_COMPLETE" in sender.TAKEOFF_NOTICES and "CAL_COMPLETE" not in sender.TAKEOFF_END_REASONS
    assert "CAL_START" in sender.TAKEOFF_NOTICES


# --- command line ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("taken", ["--kill-btn", "--arm-btn", "--btn-m0", "--btn-m1", "--btn-m2", "--btn-m3", "--btn-m4",
                                   "--btn-combo", "--btn-hover"])
def test_btn_takeoff_refuses_a_button_that_is_already_bound(taken: str) -> None:
    r = subprocess.run([sys.executable, str(SENDER), taken, "7", "--btn-takeoff", "7", "--no-gamepad", "--duration", "0.1"],
                       capture_output=True, text=True, timeout=20)
    assert r.returncode == 2 and "--btn-takeoff 7 is already bound" in r.stderr and taken in r.stderr


def test_btn_takeoff_default_clash_with_m1_and_a_free_button_is_accepted() -> None:
    def run(*argv: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(SENDER), *argv, "--no-gamepad", "--duration", "0.1"],
                              capture_output=True, text=True, timeout=20)
    r = run("--btn-takeoff", "0")
    assert r.returncode == 2 and "--btn-takeoff 0 is already bound to --btn-m1" in r.stderr
    r = run("--btn-hover", "8", "--btn-takeoff", "8")
    assert r.returncode == 2 and "--btn-takeoff 8 is already bound to --btn-hover" in r.stderr
    r = run("--btn-takeoff", "7", "--btn-hover", "8")
    assert r.returncode == 0, r.stderr
    assert sender.argparse is not None and run().returncode == 0               # default (-1): off, nothing refused


# --- the real sender in a pty against the contract model --------------------------------------------------------

class TakeoffEsp(FakeEsp):
    """FakeEsp + the take-off contract. `ramp_ticks` RC packets after the start the model completes the take-off (M1)."""

    def __init__(self, ramp_ticks: int = 60, on_floor: bool = True) -> None:
        super().__init__()
        self.ramp_ticks = ramp_ticks
        self.on_floor = on_floor
        self.ramp = 0.0
        self.ticks = 0
        self.prev_flag = False
        self.starts = 0
        self.aborts: list[str] = []
        self.completes = 0
        self.rc_seen: list[tuple[int, int, int, int, int]] = []     # (thr, req, flags, roll, yaw) as received

    def abort(self, why: str) -> None:
        self.aborts.append(why)
        self.takeoff = False
        self.mode_id = 3
        self.reason = REASON_CODES[why]
        self.crsf_override = None

    def reply_rc(self, f) -> bytes:
        thr, aux1, req, flags = f[5], f[7], f[11], f[12]
        roll, pitch, yaw = f[3], f[4], f[6]
        self.rc_seen.append((thr, req, flags, roll, yaw))
        flag = bool(flags & sender.RC_FLAG_TAKEOFF)
        edge = flag and not self.prev_flag
        self.prev_flag = flag
        if self.takeoff:
            if any(abs(v - 1500) > 45 for v in (roll, pitch, yaw)):
                self.abort("TAKEOFF_ABORT_STICKS")
            elif req == 3:
                self.abort("TAKEOFF_ABORT_USER")
            else:
                self.ticks += 1
                self.ramp += 12.0
                self.crsf_override = int(1090 + self.ramp)
                if self.ticks >= self.ramp_ticks:
                    self.takeoff = False
                    self.mode_id = 1
                    self.reason = REASON_CODES["TAKEOFF_COMPLETE"]
                    self.crsf_override = int(1090 + self.ramp)           # M1 output, raw
                    self.completes += 1
        elif edge and self.armed and self.mode_id == 3 and thr < 1050:
            if self.on_floor:
                self.takeoff, self.ramp, self.ticks = True, 0.0, 0
                self.reason = REASON_CODES["TAKEOFF_START"]
                self.crsf_override = 1090
                self.starts += 1
            else:
                self.reason = REASON_CODES["DENY_TAKEOFF"]
        return self.reply(aux1, thr)


def _flagged(pkts):
    return [p for p in pkts if p.flags & sender.RC_FLAG_TAKEOFF]


@linux_only
def test_t_key_sends_the_flag_for_10_frames_with_the_m1_request_and_follows_the_ramp(tmp_path: Path) -> None:
    esp = TakeoffEsp(ramp_ticks=60)
    half_up = js_axis(AX_THR, FULL_UP)
    timeline = [*ARM_SEQ, (0.90, "key", b"t"),
                (1.30, "js", half_up), (1.80, "js", js_axis(AX_THR, 0))]     # throttle stick pushed fully up DURING the ramp
    out = tmp_path / "hud.txt"
    pkts = _run(timeline, 4.0, tmp_path, ["--throttle-rate"], esp=esp, stdout_path=out)
    fl = _flagged(pkts)
    assert len(fl) == sender.TAKEOFF_FLAG_FRAMES == 10, [round(p.t, 2) for p in fl]
    assert fl[-1].t - fl[0].t == pytest.approx(0.18, abs=0.06)                   # contiguous (50 Hz)
    assert all(p.req == 1 for p in fl) and at(pkts, 0.85).req == 3             # M1 requested WITH the flag, not before
    assert esp.starts == 1 and esp.completes == 1 and esp.aborts == []         # the ramp ran to the hand-off, nothing aborted it
    assert all(p.req == 1 for p in pkts if p.t > fl[0].t)                      # M1 stays requested through and after the take-off
    # the throttle sent while the ESP ramps FOLLOWS it (so an abort / hand-off to M3 does not jump) and ignores the stick
    ramp_pkts = window(pkts, fl[0].t + 0.30, fl[0].t + 0.85)
    ups = [p.thr for p in ramp_pkts]
    assert ups == sorted(ups) and ups[-1] - ups[0] > 100, ups[:3] + ups[-3:]
    for p in ramp_pkts:
        assert abs(sender.esp_m3_throttle_us(p.thr) - (1090 + 12.0 * ((p.t - fl[0].t) / 0.02))) < 80
    # (the loop above also covers the 0.5 s with the throttle stick fully up: integrating +300 us/s on top would show as +135 us there)
    hud = out.read_bytes().decode(errors="replace")
    assert esp.aborts == [] and "TAKEOFF: ramp started" in hud and "TAKEOFF DONE" in hud    # the ESP's replies reach the pilot
    assert "THR RATE FOLLOW" in hud and "TAKEOFF" in re.sub(r"\x1b\[[0-9;]*m", "", hud)      # HUD: the throttle follows the ESP


@linux_only
@pytest.mark.parametrize("case", ["disarmed", "no_telemetry", "throttle_not_low", "esp_in_m1"])
def test_t_key_is_refused_and_nothing_is_sent(case: str, tmp_path: Path) -> None:
    esp: TakeoffEsp | None = TakeoffEsp()
    timeline = [*ARM_SEQ, (0.90, "key", b"t")]
    if case == "disarmed":
        timeline = [(0.10, "js", js_axis(AX_THR, 0)), (0.20, "key", b"3"), (0.90, "key", b"t")]
    elif case == "no_telemetry":
        esp = None
    elif case == "throttle_not_low":
        timeline = [*ARM_SEQ, (0.70, "key", b"W"), (0.90, "key", b"W"), (1.10, "key", b"t")]
    elif case == "esp_in_m1":
        esp.mode_id = 1
    out = tmp_path / "hud.txt"
    pkts = _run(timeline, 2.2, tmp_path, ["--throttle-rate"], esp=esp, stdout_path=out)
    assert _flagged(pkts) == []                                                 # no flag, ever
    assert all(p.req != 1 for p in pkts) or case == "esp_in_m1"                 # and no M1 request caused by the key
    assert "t refused" in out.read_bytes().decode(errors="replace")             # the pilot is told why
    if esp is not None:
        assert esp.starts == 0


@linux_only
def test_kill_right_after_t_cancels_the_remaining_flag_frames(tmp_path: Path) -> None:
    esp = TakeoffEsp(ramp_ticks=500)
    timeline = [*ARM_SEQ, (0.90, "key", b"t"), (0.93, "key", b" "),
                (1.05, "js", js_axis(AX_THR, 32767)), (1.10, "key", b"r")]      # KILL, then the pilot resets it (stick down, [r])
    pkts = _run(timeline, 2.4, tmp_path, ["--throttle-rate"], esp=esp)
    killed = [p for p in pkts if 0.98 < p.t < 1.08]
    assert killed and all(p.flags & sender.RC_FLAG_KILL and not p.flags & sender.RC_FLAG_TAKEOFF for p in killed)
    assert all(p.thr == 1000 and p.aux1 == 1000 for p in killed)
    after_reset = [p for p in pkts if p.t > 1.13]                                # the frames that were still pending would go out right here
    assert after_reset and not [p for p in after_reset if p.flags & (sender.RC_FLAG_TAKEOFF | sender.RC_FLAG_KILL)]   # no leftover frames resume


@linux_only
def test_an_abort_returns_the_request_to_m3_once_and_a_new_t_needs_a_low_throttle(tmp_path: Path) -> None:
    esp = TakeoffEsp(ramp_ticks=2000)                                           # never completes by itself
    roll_off = js_axis(2, 12000)
    stick_down = js_axis(AX_THR, 32767)                                         # throttle RATE stick down: -300 us/s
    timeline = [*ARM_SEQ, (0.90, "key", b"t"),
                (1.60, "js", roll_off), (1.70, "js", js_axis(2, 0)),            # roll stick -> the contract aborts the take-off
                (2.00, "key", b"t"),                                            # the throttle (followed from the ramp) is still high: refused
                (2.20, "js", stick_down), (4.40, "js", js_axis(AX_THR, 0)),     # the pilot brings the throttle down ...
                (4.70, "key", b"t")]                                            # ... and may start again
    out = tmp_path / "hud.txt"
    pkts = _run(timeline, 6.5, tmp_path, ["--throttle-rate"], esp=esp, stdout_path=out)
    assert esp.aborts and esp.aborts[0] == "TAKEOFF_ABORT_STICKS"
    assert at(pkts, 1.55).req == 1                                              # before: still M1
    assert at(pkts, 1.55).thr > 1200                                            # the throttle target followed the ramp
    assert at(pkts, 1.9).thr > 1200                                             # ... and a STICK abort keeps it: the pilot takes over at that throttle
    for t0 in (1.9, 2.5, 3.5, 4.5):                                             # the abort reason stays in telemetry: edge only, no flapping
        assert at(pkts, t0).req == 3
    assert not [p for p in pkts if 1.9 < p.t < 4.6 and p.flags & sender.RC_FLAG_TAKEOFF]   # the key at 2.0 s sent nothing
    assert at(pkts, 4.6).thr == 1000
    assert esp.starts == 2 and esp.takeoff                                      # the key at 4.7 s starts a new take-off, and it keeps running
    assert esp.aborts == ["TAKEOFF_ABORT_STICKS"]                               # (a stale abort frame must not cancel the new request)
    assert len(_flagged(pkts)) == 2 * sender.TAKEOFF_FLAG_FRAMES
    hud = out.read_bytes().decode(errors="replace")
    assert "TAKEOFF ABORTED by the roll/pitch/yaw stick" in hud and "t refused: throttle" in hud


@linux_only
@pytest.mark.parametrize("why,target_goes_to_1000", [("TAKEOFF_TIMEOUT", True), ("TAKEOFF_ABORT_ALT_LOST", True),
                                                    ("TAKEOFF_ABORT_TILT", True), ("TAKEOFF_ABORT_USER", False),
                                                    ("TAKEOFF_ABORT_STICKS", False)])
def test_emergency_aborts_put_the_rate_target_to_1000_so_the_esp_slide_is_not_cancelled(why: str, target_goes_to_1000: bool, tmp_path: Path) -> None:
    esp = TakeoffEsp(ramp_ticks=2000)
    timeline = [*ARM_SEQ, (0.90, "key", b"t"), (1.60, "call", lambda: esp.abort(why))]
    pkts = _run(timeline, 2.6, tmp_path, ["--throttle-rate"], esp=esp)
    assert at(pkts, 1.55).thr > 1200                                            # followed the ramp
    if target_goes_to_1000:
        assert at(pkts, 1.9).thr == 1000                                        # the held value would have cancelled the ESP's slide-down
    else:
        assert at(pkts, 1.9).thr > 1200                                         # synced and kept: manual takeover at that throttle


@linux_only
def test_a_refusal_from_the_esp_is_shown_and_does_not_change_the_request_to_m3(tmp_path: Path) -> None:
    esp = TakeoffEsp(on_floor=False)                                            # the craft is "in the air": DENY_TAKEOFF
    out = tmp_path / "hud.txt"
    pkts = _run([*ARM_SEQ, (0.90, "key", b"t")], 2.0, tmp_path, ["--throttle-rate"], esp=esp, stdout_path=out)
    assert esp.starts == 0 and len(_flagged(pkts)) == sender.TAKEOFF_FLAG_FRAMES
    assert "TAKEOFF REFUSED by the ESP" in out.read_bytes().decode(errors="replace")


def js_button(num: int, value: int) -> bytes:
    return struct.pack(sender.JS_EVENT_FMT, 0, value, sender.JS_EVENT_BUTTON, num)


@linux_only
def test_btn_takeoff_button_does_what_the_t_key_does(tmp_path: Path) -> None:
    esp = TakeoffEsp(ramp_ticks=40)
    timeline = [*ARM_SEQ, (0.90, "js", js_button(7, 1)), (0.95, "js", js_button(7, 0))]
    pkts = _run(timeline, 3.0, tmp_path, ["--throttle-rate", "--btn-takeoff", "7"], esp=esp)
    fl = _flagged(pkts)
    assert len(fl) == sender.TAKEOFF_FLAG_FRAMES and all(p.req == 1 for p in fl) and esp.starts == 1 and esp.completes == 1
    # without --btn-takeoff the button does nothing (a few likely "default" numbers are pressed too)
    esp2 = TakeoffEsp()
    (tmp_path / "second").mkdir()
    timeline2 = [*ARM_SEQ, *[(0.9 + 0.1 * k, "js", js_button(b, 1)) for k, b in enumerate((5, 6, 7, 8))]]
    pkts2 = _run(timeline2, 2.0, tmp_path / "second", ["--throttle-rate"], esp=esp2)
    assert _flagged(pkts2) == [] and esp2.starts == 0


# --- the `p` key (automatic hover calibration) ------------------------------------------------------------------------

class CalEsp(TakeoffEsp):
    """TakeoffEsp + the AUTOCAL contract: RC_FLAG_AUTOCAL (rising edge, armed M3, throttle low) starts it, STATUS_AUTOCAL rides with
    STATUS_TAKEOFF; the same aborts; `ramp_ticks` RC packets later it ends with CAL_COMPLETE and M1."""

    def __init__(self, ramp_ticks: int = 60, on_floor: bool = True) -> None:
        super().__init__(ramp_ticks, on_floor)
        self.prev_cal = False
        self.cal_starts = 0
        self.cal_completes = 0
        self.cal_flag_with_takeoff_flag = 0

    def abort(self, why: str) -> None:
        super().abort(why)
        self.autocal = False

    def reply_rc(self, f) -> bytes:
        thr, aux1, req, flags = f[5], f[7], f[11], f[12]
        roll, pitch, yaw = f[3], f[4], f[6]
        self.rc_seen.append((thr, req, flags, roll, yaw))
        flag = bool(flags & sender.RC_FLAG_AUTOCAL)
        if flag and (flags & sender.RC_FLAG_TAKEOFF):
            self.cal_flag_with_takeoff_flag += 1
        edge = flag and not self.prev_cal
        self.prev_cal = flag
        if self.takeoff:
            if any(abs(v - 1500) > 45 for v in (roll, pitch, yaw)):
                self.abort("TAKEOFF_ABORT_STICKS")
            elif req == 3:
                self.abort("TAKEOFF_ABORT_USER")
            else:
                self.ticks += 1
                self.ramp += 12.0
                self.crsf_override = int(1090 + self.ramp)
                if self.ticks >= self.ramp_ticks:
                    self.takeoff = self.autocal = False
                    self.mode_id = 1
                    self.reason = REASON_CODES["CAL_COMPLETE"]
                    self.cal_completes += 1
        elif edge and self.armed and self.mode_id == 3 and thr < 1050:
            if self.on_floor:
                self.takeoff = self.autocal = True
                self.ramp, self.ticks = 0.0, 0
                self.reason = REASON_CODES["CAL_START"]
                self.crsf_override = 1090
                self.cal_starts += 1
            else:
                self.reason = REASON_CODES["DENY_TAKEOFF"]
        return self.reply(aux1, thr)


def _cal_flagged(pkts):
    return [p for p in pkts if p.flags & sender.RC_FLAG_AUTOCAL]


@linux_only
def test_p_key_sends_the_autocal_flag_for_10_frames_with_the_m1_request_and_follows_the_esp(tmp_path: Path) -> None:
    esp = CalEsp(ramp_ticks=60)
    timeline = [*ARM_SEQ, (0.90, "key", b"p"), (1.30, "js", js_axis(AX_THR, FULL_UP)), (1.80, "js", js_axis(AX_THR, 0))]
    out = tmp_path / "hud.txt"
    pkts = _run(timeline, 4.0, tmp_path, ["--throttle-rate"], esp=esp, stdout_path=out)
    fl = _cal_flagged(pkts)
    assert len(fl) == sender.TAKEOFF_FLAG_FRAMES == 10, [round(p.t, 2) for p in fl]
    assert fl[-1].t - fl[0].t == pytest.approx(0.18, abs=0.06)                   # contiguous (50 Hz)
    assert all(p.req == 1 for p in fl) and at(pkts, 0.85).req == 3              # M1 requested WITH the flag, not before
    assert not [p for p in pkts if p.flags & sender.RC_FLAG_TAKEOFF] and esp.cal_flag_with_takeoff_flag == 0   # only AUTOCAL, never both
    assert esp.cal_starts == 1 and esp.cal_completes == 1 and esp.aborts == []
    assert all(p.req == 1 for p in pkts if p.t > fl[0].t)                       # M1 stays requested through and after
    ramp_pkts = window(pkts, fl[0].t + 0.30, fl[0].t + 0.85)
    ups = [p.thr for p in ramp_pkts]
    assert ups == sorted(ups) and ups[-1] - ups[0] > 100                        # followed the ESP's throttle, the stick (full up) is ignored
    hud = out.read_bytes().decode(errors="replace")
    plain = re.sub(r"\x1b\[[0-9;]*m", "", hud)
    assert "AUTOCAL: ramp, then climb to 0.40 m" in hud and "AUTOCAL DONE" in hud
    assert "AUTOCAL" in plain and "THR RATE FOLLOW" in hud                      # HUD status AUTOCAL, throttle following the ESP


@linux_only
@pytest.mark.parametrize("case", ["disarmed", "no_telemetry", "throttle_not_low", "esp_in_m1", "already_running"])
def test_p_key_is_refused_and_nothing_is_sent(case: str, tmp_path: Path) -> None:
    esp: CalEsp | None = CalEsp(ramp_ticks=2000)
    timeline = [*ARM_SEQ, (0.90, "key", b"p")]
    if case == "disarmed":
        timeline = [(0.10, "js", js_axis(AX_THR, 0)), (0.20, "key", b"3"), (0.90, "key", b"p")]
    elif case == "no_telemetry":
        esp = None
    elif case == "throttle_not_low":
        timeline = [*ARM_SEQ, (0.70, "key", b"W"), (0.90, "key", b"W"), (1.10, "key", b"p")]
    elif case == "esp_in_m1":
        esp.mode_id = 1
    elif case == "already_running":
        timeline = [*ARM_SEQ, (0.90, "key", b"p"), (1.60, "key", b"p")]            # the second one is refused: a calibration is running
    out = tmp_path / "hud.txt"
    pkts = _run(timeline, 2.4, tmp_path, ["--throttle-rate"], esp=esp, stdout_path=out)
    if case == "already_running":
        assert len(_cal_flagged(pkts)) == sender.TAKEOFF_FLAG_FRAMES            # one request, not two
        assert esp.cal_starts == 1
    else:
        assert _cal_flagged(pkts) == []
        assert all(p.req != 1 for p in pkts) or case == "esp_in_m1"
        if esp is not None:
            assert esp.cal_starts == 0
    assert "p refused" in out.read_bytes().decode(errors="replace")


@linux_only
def test_kill_right_after_p_cancels_the_remaining_autocal_frames(tmp_path: Path) -> None:
    esp = CalEsp(ramp_ticks=500)
    timeline = [*ARM_SEQ, (0.90, "key", b"p"), (0.93, "key", b" "), (1.05, "js", js_axis(AX_THR, 32767)), (1.10, "key", b"r")]
    pkts = _run(timeline, 2.4, tmp_path, ["--throttle-rate"], esp=esp)
    killed = [p for p in pkts if 0.98 < p.t < 1.08]
    assert killed and all(p.flags & sender.RC_FLAG_KILL and not p.flags & sender.RC_FLAG_AUTOCAL for p in killed)
    after_reset = [p for p in pkts if p.t > 1.13]
    assert after_reset and not [p for p in after_reset if p.flags & (sender.RC_FLAG_AUTOCAL | sender.RC_FLAG_KILL)]


@linux_only
@pytest.mark.parametrize("why", ["CAL_TIMEOUT", "CAL_ABORT_HIGH", "CAL_RESULT_BAD"])
def test_cal_failures_put_the_target_to_1000_and_return_the_request_to_m3(why: str, tmp_path: Path) -> None:
    esp = CalEsp(ramp_ticks=2000)
    timeline = [*ARM_SEQ, (0.90, "key", b"p"), (1.60, "call", lambda: esp.abort(why))]
    out = tmp_path / "hud.txt"
    pkts = _run(timeline, 2.6, tmp_path, ["--throttle-rate"], esp=esp, stdout_path=out)
    assert at(pkts, 1.55).thr > 1200 and at(pkts, 1.55).req == 1                # followed the ESP, M1 requested
    assert at(pkts, 1.9).thr == 1000                                            # the held value would have cancelled the ESP's slide-down
    assert at(pkts, 2.3).req == 3                                               # the request is back at the ESP's M3, flags stopped
    assert not [p for p in pkts if p.t > 1.65 and p.flags & sender.RC_FLAG_AUTOCAL]
    assert "AUTOCAL" in out.read_bytes().decode(errors="replace")


@linux_only
def test_p_key_works_after_a_stick_abort_with_a_low_throttle(tmp_path: Path) -> None:
    esp = CalEsp(ramp_ticks=2000)
    timeline = [*ARM_SEQ, (0.90, "key", b"p"), (1.60, "js", js_axis(2, 12000)), (1.70, "js", js_axis(2, 0)),
                (2.20, "js", js_axis(AX_THR, 32767)), (4.40, "js", js_axis(AX_THR, 0)), (4.70, "key", b"p")]
    pkts = _run(timeline, 6.5, tmp_path, ["--throttle-rate"], esp=esp)
    assert esp.aborts == ["TAKEOFF_ABORT_STICKS"] and esp.cal_starts == 2 and esp.takeoff and esp.autocal
    assert len(_cal_flagged(pkts)) == 2 * sender.TAKEOFF_FLAG_FRAMES

