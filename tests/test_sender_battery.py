"""Battery ladders, beeper and the ESP power alarm of gpw70_udp_sender.py.

Units: battery_monitor.assess_battery / CellLatch / Beeper (injected clock, popen, which).
Integration: the REAL sender in a pty against a fake ESP whose telemetry carries vbat / amps / mah / boot_count /
reset_reason / uptime, with a fake `paplay` first on PATH that logs its invocations.
"""
from __future__ import annotations

import os
import stat
import struct
from pathlib import Path

import pytest

from tests.test_sender_throttle_rate import (  # noqa: E402  (also fixes sys.path)
    ARM_SEQ, AX_THR, FakeEsp, flight_logger, js_axis, js_button, linux_only, rt_pulse, sender, _run)

import battery_monitor as bm  # noqa: E402

# indices in the telemetry struct (tools/bench/flight_logger.decode_telem)
F_VBAT, F_AMPS, F_MAH = 49, 50, 51
F_UPTIME_MS, F_BOOT, F_RESET = 126, 127, 128
F_FLAGS = 9                                          # status_flags
BROWNOUT, POWERON = 9, 1


# --- assess_battery -------------------------------------------------------------------------------------

def a(vbat=12.0, amps=0.0, mah=100, cells=3, cap=550, r=60.0):
    return bm.assess_battery(vbat, amps, mah, cells, cap, r)


def flags(s: bm.BatteryStatus) -> tuple[bool, bool, bool]:
    return (s.warn, s.land, s.no_arm)


def test_healthy_pack_has_no_alarm() -> None:
    s = a()
    assert flags(s) == (False, False, False) and s.reasons == ()
    assert s.cells == 3 and s.vcell == pytest.approx(4.0) and s.mah_pct == pytest.approx(100 * 100 / 550)


@pytest.mark.parametrize("mah, expect", [
    (329, (False, False, False)),       # 59.8 %
    (330, (True, False, False)),        # 60 %  -> yellow
    (384, (True, False, False)),
    (385, (True, True, False)),         # 70 %  -> LAND
    (439, (True, True, False)),
    (440, (True, True, True)),          # 80 %  -> arming blocked (LAND and warn stay on)
    (600, (True, True, True)),
])
def test_mah_ladder_60_70_80_percent_of_550(mah, expect) -> None:
    assert flags(a(mah=mah)) == expect


def test_battery_mah_option_moves_the_ladder_and_zero_switches_it_off() -> None:
    assert flags(a(mah=270, cap=450)) == (True, False, False)       # 60 % of 450
    assert flags(a(mah=360, cap=450)) == (True, True, True)         # 80 % of 450
    s = a(mah=999, cap=0)
    assert s.mah_pct is None and flags(s) == (False, False, False)


@pytest.mark.parametrize("vcell, expect", [
    (3.65, (False, False, False)),
    (3.59, (True, False, False)),       # < 3.60 yellow
    (3.49, (True, False, True)),        # < 3.50 arming blocked
    (3.29, (True, True, True)),         # < 3.30 LAND
])
def test_voltage_ladder_3_6_3_5_3_3_at_rest(vcell, expect) -> None:
    assert flags(a(vbat=3 * vcell, amps=0.0, mah=0)) == expect


def test_sag_compensation_raises_the_estimate_by_I_times_R() -> None:
    s = a(vbat=9.5, amps=20.0, mah=0, r=60.0)                       # raw 3.17 V/c, + 20 A * 60 mOhm / 3 = +0.40 V/c
    assert s.vcell == pytest.approx(9.5 / 3) and s.vcell_rest == pytest.approx((9.5 + 1.2) / 3)
    assert flags(s) == (True, False, False)                         # compensated: only the yellow level
    raw = a(vbat=9.5, amps=0.0, mah=0)
    assert flags(raw) == (True, True, True)                         # the same voltage at rest is a LAND / no-arm pack


def test_negative_current_never_lowers_the_estimate_and_r_zero_is_raw() -> None:
    assert a(vbat=10.5, amps=-3.0).vcell_rest == pytest.approx(3.5)
    assert a(vbat=10.5, amps=30.0, r=0.0).vcell_rest == pytest.approx(3.5)


def test_a_lower_r_is_the_safe_side() -> None:
    """Raising R can only remove voltage alarms, never add one (so a too-high R delays them)."""
    for vbat in (8.4, 9.2, 9.9, 10.4, 10.9, 11.5):
        for amps in (0.0, 5.0, 15.0, 30.0):
            prev = None
            for r in (0.0, 20.0, 45.0, 60.0, 75.0, 120.0):
                f = flags(a(vbat=vbat, amps=amps, mah=0, r=r))
                if prev is not None:
                    assert all(now <= before for now, before in zip(f, prev)), (vbat, amps, r)
                prev = f


def test_reasons_name_the_active_steps() -> None:
    s = a(vbat=9.5, amps=0.0, mah=450)                              # 81.8 % and 3.17 V/c: one reason per ladder, the top step
    assert s.reasons == ("mAh 82% (>=80%)", "3.17 V/c rest (<3.30)")
    assert "mAh" in s.describe() and "V/c" in s.describe()
    assert a(mah=340).reasons == ("mAh 62% (>=60%)",) and a(mah=100).reasons == ()
    assert a(vbat=10.6, mah=0).reasons == ("3.53 V/c rest (<3.60)",)


# --- cell count -----------------------------------------------------------------------------------------

def test_per_frame_detection_flips_a_sagging_3s_pack_to_2s_but_the_latch_does_not() -> None:
    sag = [12.0, 11.0, 9.6, 8.9, 8.7, 8.63]
    assert [bm.detect_cells(v, 0) for v in sag][-1] == 2                  # the old per-frame behaviour: 8.63 V = "2S, 4.3 V/c"
    latch = bm.CellLatch()
    assert [latch.update(v) for v in sag] == [3] * 6
    s = bm.assess_battery(8.63, 0.0, 0, latch.count, 550, 60.0)
    assert s.cells == 3 and s.vcell == pytest.approx(2.877, abs=0.001) and flags(s) == (True, True, True)


def test_latch_only_goes_up_ignores_garbage_and_honours_forced() -> None:
    latch = bm.CellLatch()
    assert latch.update(0.0) == 0 and latch.update(1.0) == 0              # no reading yet: the voltage ladder stays off
    assert latch.update(12.4) == 3 and latch.update(4.0) == 3
    assert bm.CellLatch(4).update(9.0) == 4


# --- Beeper ---------------------------------------------------------------------------------------------

class FakeProc:
    def __init__(self) -> None:
        self.running = True
        self.terminated = False

    def poll(self):
        return None if self.running else 0

    def terminate(self) -> None:
        self.terminated = True
        self.running = False


class Rig:
    """A Beeper with a controllable clock, a recording popen, `which` and file existence."""

    def __init__(self, tools=("paplay",), files=("/usr/share/sounds/freedesktop/stereo/dialog-warning.oga",), audio=True,
                 sound=None, popen_error=False) -> None:
        self.out: list[str] = []
        self.now = 100.0
        self.calls: list[list[str]] = []
        self.procs: list[FakeProc] = []
        self.popen_error = popen_error

        def popen(cmd, **kw):
            if self.popen_error:
                raise FileNotFoundError("player gone")
            self.calls.append(list(cmd))
            self.procs.append(FakeProc())
            return self.procs[-1]

        self.beeper = bm.Beeper(self.out.append, audio=audio, sound=sound, clock=lambda: self.now, popen=popen,
                                which=lambda n: f"/usr/bin/{n}" if n in tools else None, exists=lambda p: p in files)


def test_pulse_period_is_per_key_and_silence_restarts_it() -> None:
    r = Rig()
    b = r.beeper
    assert b.pulse("bat", 5.0, now=0.0) is True
    assert b.pulse("bat", 5.0, now=4.9) is False
    assert b.pulse("esp", 1.0, now=4.9) is True                            # another alarm is not starved by "bat"
    assert b.pulse("bat", 5.0, now=5.0) is True
    b.silence("bat")
    assert b.pulse("bat", 5.0, now=5.1) is True                            # a new episode beeps at once
    assert r.out == ["\a"] * 4 and b.bells == 4


def test_player_choice_paplay_then_beep_then_none() -> None:
    assert Rig().beeper.player == ["/usr/bin/paplay", "/usr/share/sounds/freedesktop/stereo/dialog-warning.oga"]
    assert Rig(files=("/usr/share/sounds/freedesktop/stereo/bell.oga",)).beeper.player[1].endswith("bell.oga")
    assert Rig(sound="/x/my.oga", files=("/x/my.oga",)).beeper.player == ["/usr/bin/paplay", "/x/my.oga"]
    assert Rig(files=(), tools=("paplay", "beep")).beeper.player[0] == "/usr/bin/beep"   # paplay without a sound file
    assert Rig(tools=("beep",)).beeper.player[0] == "/usr/bin/beep"
    assert Rig(tools=()).beeper.player is None
    assert Rig(audio=False).beeper.player is None


def test_one_player_at_a_time_and_a_finished_one_is_reaped() -> None:
    r = Rig()
    r.beeper.beep()
    r.beeper.beep()                                                        # the first sound is still playing: bell only
    assert len(r.calls) == 1 and r.beeper.bells == 2
    r.procs[0].running = False
    r.beeper.beep()
    assert len(r.calls) == 2


def test_a_broken_player_degrades_to_the_bell_and_close_stops_the_sound() -> None:
    r = Rig(popen_error=True)
    r.beeper.beep()
    r.beeper.beep()
    assert r.out == ["\a", "\a"] and r.beeper.player is None
    r2 = Rig()
    r2.beeper.beep()
    r2.beeper.close()
    assert r2.procs[0].terminated


# --- the real sender in a pty ---------------------------------------------------------------------------

class BatEsp(FakeEsp):
    """FakeEsp whose telemetry carries the battery / reset fields the test sets."""

    def __init__(self, vbat=12.0, amps=2.0, mah=50, uptime_ms=None, boot=7, reset=POWERON) -> None:
        super().__init__()
        self.vbat, self.amps, self.mah = vbat, amps, mah
        self.uptime_ms, self.boot, self.reset = uptime_ms, boot, reset
        self.mute = False                                   # True: answer with a 1-byte junk datagram (no telemetry)
        self.extra_flags = 0                                # OR-ed into status_flags (e.g. STATUS_HOVER_CAL)

    def reply(self, aux1: int, thr: int) -> bytes:
        if self.mute:
            return b"\x00"
        f = list(flight_logger.FLIGHT_TELEM_STRUCT.unpack(super().reply(aux1, thr)))
        f[F_VBAT], f[F_AMPS], f[F_MAH] = int(round(self.vbat * 100)), int(round(self.amps * 100)), int(self.mah)
        f[F_BOOT], f[F_RESET] = self.boot, self.reset
        f[F_FLAGS] |= self.extra_flags
        if self.uptime_ms is not None:
            f[F_UPTIME_MS] = self.uptime_ms
        raw = flight_logger.FLIGHT_TELEM_STRUCT.pack(*f)
        return raw[:-2] + struct.pack("<H", flight_logger.crc16_ccitt(raw[:-2]))


@pytest.fixture
def fake_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A fake `paplay` first on PATH (logs one line per start) and a sound file; returns (extra args, log reader)."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "paplay.log"
    script = bindir / "paplay"
    script.write_text(f"#!/bin/sh\necho \"$1\" >> {log}\n")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    sound = tmp_path / "alert.oga"
    sound.write_bytes(b"x")
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    return ["--beep-sound", str(sound)], (lambda: len(log.read_text().splitlines()) if log.exists() else 0), str(sound)


def run_hud(tmp_path: Path, esp: BatEsp, duration: float, timeline=(), extra=(), gamepad=False):
    out = tmp_path / "stdout.bin"
    pkts = _run(list(timeline), duration, tmp_path, list(extra), gamepad=gamepad, esp=esp, stdout_path=out)
    return pkts, out.read_bytes()


@linux_only
def test_mah_warn_beeps_once_per_5_s_with_the_bell_and_paplay(tmp_path: Path, fake_audio) -> None:
    extra, spawned, sound = fake_audio
    _, out = run_hud(tmp_path, BatEsp(mah=280), 6.5, extra=extra)              # 62.2 % of the default 450
    text = out.decode(errors="replace")
    assert "LOW BAT" in text and "280mAh=62%" in text
    assert "СІДАЙ" not in text and "NO-ARM" not in text
    assert out.count(b"\a") == 2, out.count(b"\a")                              # t ~ 0 and t ~ 5 s
    assert spawned() == 2


@linux_only
def test_mah_land_beeps_continuously_only_while_armed(tmp_path: Path, fake_audio) -> None:
    extra, spawned, _ = fake_audio
    esp = BatEsp(mah=330)                                                       # 73.3 % of 450: LAND, not yet no-arm
    pkts, out = run_hud(tmp_path, esp, 4.2, timeline=ARM_SEQ, extra=extra, gamepad=True)
    text = out.decode(errors="replace")
    assert any(p.aux1 == 1900 for p in pkts) and esp.arm_events == 1             # 70 % does not block arming
    assert "СІДАЙ ЗАРАЗ" in text and "mAh 73% (>=70%)" in text
    assert out.count(b"\a") >= 5, out.count(b"\a")                              # every 0.6 s once armed (3.5 s)
    assert spawned() >= out.count(b"\a") - 2                                    # the player follows the bell


@linux_only
def test_mah_80_percent_blocks_arming(tmp_path: Path) -> None:
    esp = BatEsp(mah=365)                                                       # 81.1 % of 450
    pkts, out = run_hud(tmp_path, esp, 3.0, timeline=ARM_SEQ, extra=["--no-audio"], gamepad=True)
    assert not any(p.aux1 == 1900 for p in pkts) and esp.arm_events == 0
    text = out.decode(errors="replace")
    assert "ARM BLOCKED: battery" in text and "365mAh = 81%" in text


@linux_only
@pytest.mark.parametrize("amps, armed", [(20.0, True), (0.0, False)])
def test_voltage_gate_uses_the_sag_compensated_value(tmp_path: Path, amps: float, armed: bool) -> None:
    """9.5 V = 3.17 V/c raw. With 20 A the compensated 3.57 V/c is only 'low', so arming stays possible; at rest it is not."""
    esp = BatEsp(vbat=9.5, amps=amps, mah=10)
    pkts, out = run_hud(tmp_path, esp, 3.0, timeline=ARM_SEQ, extra=["--no-audio"], gamepad=True)
    assert any(p.aux1 == 1900 for p in pkts) is armed
    if not armed:
        assert "ARM BLOCKED: battery" in out.decode(errors="replace")


@linux_only
def test_cell_count_is_latched_while_the_pack_sags_below_8_8_v(tmp_path: Path) -> None:
    esp = BatEsp(vbat=12.0, mah=10)
    timeline = [(1.0, "call", lambda: setattr(esp, "vbat", 8.63))]
    _, out = run_hud(tmp_path, esp, 3.0, timeline=timeline, extra=["--no-audio", "--cells", "0"])   # auto-detect + latch
    text = out.decode(errors="replace")
    assert "8.63V(2.88V)" in text and "NO-ARM" in text                           # 3 cells, not "2 cells at 4.31 V"
    assert "8.63V(4.3" not in text


@linux_only
def test_brownout_boot_gives_a_red_banner_and_bounded_beeping(tmp_path: Path, fake_audio) -> None:
    extra, spawned, _ = fake_audio
    fresh = BatEsp(reset=BROWNOUT, uptime_ms=5_000)                              # booted 5 s ago after a BROWNOUT
    _, out = run_hud(tmp_path, fresh, 4.2, extra=extra)
    text = out.decode(errors="replace")
    assert "RST:BROWNOUT" in text and "\x1b[1;41m" in text
    assert 3 <= out.count(b"\a") <= 6, out.count(b"\a")                          # 1 per second while uptime < 30 s
    assert spawned() == out.count(b"\a")

    old = BatEsp(reset=BROWNOUT, uptime_ms=100_000)                              # same reason, but the boot is 100 s old
    (tmp_path / "b").mkdir()
    _, out2 = run_hud(tmp_path / "b", old, 3.0, extra=["--no-audio"])
    assert b"RST:BROWNOUT" in out2 and out2.count(b"\a") == 0                    # the banner stays, the beeping does not


@linux_only
def test_a_reboot_noticed_mid_session_alarms_whatever_the_reason(tmp_path: Path, fake_audio) -> None:
    """The 06.12 crash was a POWERON reset, not a BROWNOUT: the boot counter / uptime going backwards is what catches it."""
    extra, _, _ = fake_audio
    esp = BatEsp(reset=POWERON, boot=12, uptime_ms=60_000)

    def reboot() -> None:
        esp.boot, esp.uptime_ms = 13, 3_000

    _, out = run_hud(tmp_path, esp, 5.0, timeline=[(2.0, "call", reboot)], extra=extra)
    text = out.decode(errors="replace")
    before, bell, after = text.partition("\a")                                   # the first bell of the whole run
    assert bell and "up=60s" in before and "up=3s" not in before                 # healthy before the reboot: nothing beeped
    assert "ESP REBOOTED" in after and "rst=POWERON" in after and "\x1b[1;41m" in after
    assert out.count(b"\a") >= 3                                                 # the notice bell + 1/s beeping


@linux_only
def test_a_new_boot_at_startup_is_not_a_mid_session_reboot(tmp_path: Path) -> None:
    _, out = run_hud(tmp_path, BatEsp(reset=POWERON, boot=12, uptime_ms=60_000), 2.5, extra=["--no-audio"])
    assert b"ESP REBOOTED" not in out and out.count(b"\a") == 0


# --- h key: refused without a valid hover estimate -------------------------------------------------------

@linux_only
@pytest.mark.parametrize("est, accepted", [(0, False), (1310, True)])
def test_h_is_refused_in_the_hud_without_a_valid_hover_estimate(tmp_path: Path, est: int, accepted: bool) -> None:
    esp = BatEsp(mah=10)
    esp.hover_est = est                                                          # 0 = the firmware has no valid 2-s window
    timeline = [*ARM_SEQ, (1.5, "key", b"h")]
    pkts, out = run_hud(tmp_path, esp, 3.0, timeline=timeline, extra=["--no-audio"], gamepad=True)
    text = out.decode(errors="replace")
    set_hover = [p for p in pkts if p.flags & 0x04]                              # kRcFlagSetHoverPwm
    if accepted:
        assert set_hover and "Saved HOVER_PWM = 1310" in text and "h REFUSED" not in text
    else:
        assert not set_hover and "h REFUSED: no valid HOVER_EST" in text and "tether must be slack" in text


@linux_only
def test_land_level_is_only_a_continuous_alarm_while_armed(tmp_path: Path) -> None:
    """73.3 % consumed but DISARMED on the bench: the yellow warning (one beep per 5 s), not the in-flight СІДАЙ siren."""
    _, out = run_hud(tmp_path, BatEsp(mah=330), 6.5, extra=["--no-audio"])
    text = out.decode(errors="replace")
    assert "LOW BAT" in text and "СІДАЙ" not in text
    assert out.count(b"\a") == 2, out.count(b"\a")


@linux_only
def test_no_audio_option_keeps_the_player_away_but_not_the_bell(tmp_path: Path, fake_audio) -> None:
    extra, spawned, _ = fake_audio
    _, out = run_hud(tmp_path, BatEsp(mah=340), 2.5, extra=[*extra, "--no-audio"])
    assert out.count(b"\a") >= 1 and spawned() == 0


@linux_only
def test_an_uptime_that_goes_backwards_is_a_reboot_even_with_the_same_boot_counter(tmp_path: Path) -> None:
    esp = BatEsp(reset=POWERON, boot=12, uptime_ms=60_000)

    def reboot() -> None:
        esp.uptime_ms = 2_000                                                    # the NVS boot counter did not move

    _, out = run_hud(tmp_path, esp, 4.0, timeline=[(1.5, "call", reboot)], extra=["--no-audio"])
    assert b"ESP REBOOTED" in out


@linux_only
def test_a_boot_counter_step_alone_is_a_reboot_even_when_the_uptime_looks_larger(tmp_path: Path) -> None:
    """06.12: after the reset the laptop only came back 128 s later, so the new boot's uptime (127 s) was LARGER than before."""
    esp = BatEsp(reset=POWERON, boot=12, uptime_ms=60_000)

    def reboot_seen_late() -> None:
        esp.boot, esp.uptime_ms = 13, 200_000

    _, out = run_hud(tmp_path, esp, 4.0, timeline=[(1.5, "call", reboot_seen_late)], extra=["--no-audio"])
    assert b"ESP REBOOTED" in out


@linux_only
def test_battery_mah_default_is_450_and_the_option_overrides_it(tmp_path: Path) -> None:
    """290 mAh is 64 % of the default 450 (yellow) but 53 % of --battery-mah 550 (silent)."""
    _, out = run_hud(tmp_path, BatEsp(mah=290), 2.5, extra=["--no-audio"])
    text = out.decode(errors="replace")
    assert "290mAh=64%" in text and "LOW BAT" in text
    (tmp_path / "q").mkdir()
    _, quiet = run_hud(tmp_path / "q", BatEsp(mah=290), 2.5, extra=["--no-audio", "--battery-mah", "550"])
    assert b"290mAh=53%" in quiet and b"LOW BAT" not in quiet


@linux_only
def test_battery_r_option_reaches_the_arm_gate(tmp_path: Path) -> None:
    """The same 9.5 V at 20 A: armed with the default R (60 mOhm), refused with --battery-r-mohm 0 (raw 3.17 V/c)."""
    esp = BatEsp(vbat=9.5, amps=20.0, mah=10)
    pkts, out = run_hud(tmp_path, esp, 3.0, timeline=ARM_SEQ, extra=["--no-audio", "--battery-r-mohm", "0"], gamepad=True)
    assert not any(p.aux1 == 1900 for p in pkts) and b"ARM BLOCKED: battery" in out


@linux_only
@pytest.mark.parametrize("extra, armed", [([], False), (["--battery-mah", "550"], True)])
def test_battery_mah_reaches_the_arm_gate(tmp_path: Path, extra: list[str], armed: bool) -> None:
    """360 mAh = exactly 80 % of the default 450 (arming refused) but 65 % of --battery-mah 550 (arming allowed)."""
    esp = BatEsp(mah=360)
    pkts, out = run_hud(tmp_path, esp, 3.0, timeline=ARM_SEQ, extra=["--no-audio", *extra], gamepad=True)
    assert any(p.aux1 == 1900 for p in pkts) is armed
    assert (b"ARM BLOCKED: battery" in out) is (not armed)


def test_assess_battery_default_capacity_is_450() -> None:
    assert bm.DEFAULT_CAPACITY_MAH == 450
    s = bm.assess_battery(12.0, 0.0, 270, 3)                                     # no capacity given: 60 % of 450
    assert s.mah_pct == pytest.approx(60.0) and s.warn and not s.land


@linux_only
def test_cells_default_is_3_so_a_deeply_discharged_pack_is_not_read_as_2s(tmp_path: Path) -> None:
    """The sender is STARTED on an 8.63 V pack: auto-detect would say '2S at 4.31 V/c' and hide the alarm."""
    _, out = run_hud(tmp_path, BatEsp(vbat=8.63, mah=10), 2.5, extra=["--no-audio"])
    text = out.decode(errors="replace")
    assert "8.63V(2.88V)" in text and "NO-ARM" in text and "8.63V(4.3" not in text
    (tmp_path / "z").mkdir()
    _, auto = run_hud(tmp_path / "z", BatEsp(vbat=8.63, mah=10), 2.5, extra=["--no-audio", "--cells", "0"])
    auto_text = auto.decode(errors="replace")
    assert "8.63V(4.3" in auto_text and "8.63V(2.88V)" not in auto_text           # --cells 0 = the old auto-detect


# --- arming needs FRESH telemetry (< 0.5 s) -----------------------------------------------------------------

@linux_only
def test_arm_is_blocked_without_any_telemetry(tmp_path: Path) -> None:
    pkts = _run(list(ARM_SEQ), 2.0, tmp_path, ["--no-audio"], gamepad=True, esp=None, stdout_path=tmp_path / "o.bin")
    out = (tmp_path / "o.bin").read_bytes().decode(errors="replace")
    assert not any(p.aux1 == 1900 for p in pkts)
    assert "ARM BLOCKED: no telemetry" in out


@linux_only
def test_arm_is_blocked_on_stale_telemetry_and_works_again_when_it_is_fresh(tmp_path: Path) -> None:
    esp = BatEsp(mah=10)
    mute = lambda: setattr(esp, "mute", True)      # noqa: E731
    unmute = lambda: setattr(esp, "mute", False)   # noqa: E731
    timeline = [(0.05, "call", mute), (0.10, "js", js_axis(AX_THR, 0)), (0.20, "key", b"3"),
                *rt_pulse(1.2),                    # 1.1 s without telemetry: blocked
                (1.7, "call", unmute),
                *rt_pulse(2.4)]                    # fresh again: arms
    pkts, out = run_hud(tmp_path, esp, 3.5, timeline=timeline, extra=["--no-audio"], gamepad=True)
    text = out.decode(errors="replace")
    assert "ARM BLOCKED: no telemetry" in text
    armed_t = [p.t for p in pkts if p.aux1 == 1900]
    assert armed_t and min(armed_t) > 2.3, min(armed_t) if armed_t else None      # not at the first (blocked) pulse
    assert esp.arm_events == 1


@linux_only
def test_arm_is_blocked_while_the_esp_reports_a_latched_kill(tmp_path: Path) -> None:
    esp = BatEsp(mah=10)
    esp.extra_flags = sender.STATUS_KILL
    pkts, out = run_hud(tmp_path, esp, 2.0, timeline=ARM_SEQ, extra=["--no-audio"], gamepad=True)
    assert not any(p.aux1 == 1900 for p in pkts) and esp.arm_events == 0
    # the sender mirrors the ESP kill latch into its own kill_latched at once, so that (not the arm-gate check below it,
    # which is a belt-and-braces duplicate) is what refuses the ARM and shows in the HUD
    assert "ESP KILL LATCHED" in out.decode(errors="replace")


@linux_only
def test_arm_works_on_fresh_telemetry_within_half_a_second(tmp_path: Path) -> None:
    esp = BatEsp(mah=10)
    pkts, out = run_hud(tmp_path, esp, 2.0, timeline=ARM_SEQ, extra=["--no-audio"], gamepad=True)
    assert any(p.aux1 == 1900 for p in pkts) and esp.arm_events == 1
    assert b"ARM BLOCKED" not in out


# --- --btn-hover: the gamepad twin of the [h] key ------------------------------------------------------------

BTN_HOVER = 5


@linux_only
@pytest.mark.parametrize("est, accepted", [(0, False), (1310, True)])
def test_btn_hover_follows_the_rules_of_the_h_key(tmp_path: Path, est: int, accepted: bool) -> None:
    esp = BatEsp(mah=10)
    esp.hover_est = est
    timeline = [*ARM_SEQ, (1.5, "js", js_button(BTN_HOVER, 1)), (1.55, "js", js_button(BTN_HOVER, 0))]
    pkts, out = run_hud(tmp_path, esp, 3.0, timeline=timeline, extra=["--no-audio", "--btn-hover", str(BTN_HOVER)], gamepad=True)
    text = out.decode(errors="replace")
    set_hover = [p for p in pkts if p.flags & 0x04]
    if accepted:
        assert set_hover and "Saved HOVER_PWM = 1310" in text
    else:
        assert not set_hover and "h REFUSED: no valid HOVER_EST" in text


@linux_only
def test_btn_hover_works_on_button_0_when_m1_is_rebound(tmp_path: Path) -> None:
    """Button 0 is a valid number (-1 is the only 'off'); it just has to be free: M1 moved to button 7."""
    esp = BatEsp(mah=10)
    timeline = [*ARM_SEQ, (1.5, "js", js_button(0, 1)), (1.55, "js", js_button(0, 0))]
    pkts, out = run_hud(tmp_path, esp, 3.0, timeline=timeline, extra=["--no-audio", "--btn-m1", "7", "--btn-hover", "0"], gamepad=True)
    assert [p for p in pkts if p.flags & 0x04] and "Saved HOVER_PWM = 1310" in out.decode(errors="replace")


@linux_only
def test_btn_hover_is_off_by_default(tmp_path: Path) -> None:
    esp = BatEsp(mah=10)
    timeline = [*ARM_SEQ, (1.5, "js", js_button(BTN_HOVER, 1)), (1.55, "js", js_button(BTN_HOVER, 0))]
    pkts, out = run_hud(tmp_path, esp, 3.0, timeline=timeline, extra=["--no-audio"], gamepad=True)
    text = out.decode(errors="replace")
    assert not [p for p in pkts if p.flags & 0x04] and "Saved HOVER_PWM" not in text and "h REFUSED" not in text
    assert "HOVER-save=off" in text


@linux_only
def test_btn_hover_obeys_the_m1_arm_lock_like_the_key(tmp_path: Path) -> None:
    """Same rule as `h`: armed in M1 -> ignored (hover_cmd_block_reason), with the key and with the button alike."""
    esp = BatEsp(mah=10)
    esp.mode_id = 1
    esp.extra_flags = sender.STATUS_HOVER_CAL                     # M1 may only be armed with a calibrated hover
    timeline = [(0.10, "js", js_axis(AX_THR, 0)), (0.20, "key", b"1"), *rt_pulse(0.40),
                (1.5, "js", js_button(BTN_HOVER, 1)), (1.55, "js", js_button(BTN_HOVER, 0))]
    pkts, out = run_hud(tmp_path, esp, 3.0, timeline=timeline, extra=["--no-audio", "--btn-hover", str(BTN_HOVER)], gamepad=True)
    assert any(p.aux1 == 1900 for p in pkts) and esp.arm_events == 1          # really armed (not vacuous)
    assert not [p for p in pkts if p.flags & 0x04]
    assert "h ignored in M1" in out.decode(errors="replace")


@pytest.mark.parametrize("taken", ["--kill-btn", "--arm-btn", "--btn-m0", "--btn-m1", "--btn-m2", "--btn-m3", "--btn-m4", "--btn-combo"])
def test_btn_hover_refuses_a_button_that_is_already_bound(taken: str) -> None:
    import subprocess
    import sys
    sender = Path(__file__).resolve().parents[1] / "edge/embedded/esp32_flight/gpw70_udp_sender.py"
    r = subprocess.run([sys.executable, str(sender), taken, "7", "--btn-hover", "7", "--no-gamepad", "--duration", "0.1"],
                       capture_output=True, text=True, timeout=20)
    assert r.returncode == 2 and "--btn-hover 7 is already bound" in r.stderr and taken in r.stderr


def test_btn_hover_0_clashes_with_the_default_m1_button() -> None:
    import subprocess
    import sys
    sender_py = Path(__file__).resolve().parents[1] / "edge/embedded/esp32_flight/gpw70_udp_sender.py"
    r = subprocess.run([sys.executable, str(sender_py), "--btn-hover", "0", "--no-gamepad", "--duration", "0.1"],
                       capture_output=True, text=True, timeout=20)
    assert r.returncode == 2 and "--btn-hover 0 is already bound to --btn-m1" in r.stderr
