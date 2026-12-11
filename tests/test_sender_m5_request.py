"""The M5 request must SURVIVE the firmware's AUTO_LEASE_EXPIRED answer (found 11.12 while reading the flight_link code).

Firmware (flight_modes.hpp, M5 branch): M5 is requested but there is no valid lease -> in the SAME 20 ms step the ESP goes back to M2
with reason AUTO_LEASE_EXPIRED (prev_mode = M5). edge/flight_link only starts leasing after it sees exactly that frame
(`pilot_wants_auto`: M2 + prev M5 + AUTO_LEASE_EXPIRED). The old sender copied the ESP's mode into its own request on that reason, so the
M5 request was gone one frame later and M5 could never be held. Now the request stays 5 while the pilot has asked for 5; every other
sync (ALT_FAIL_FALLBACK_M3, STICK_OVERRIDE_TO_M2) is unchanged.
"""
from __future__ import annotations

from pathlib import Path

from tests.test_sender_throttle_rate import ARM_SEQ, FakeEsp, _run, at, linux_only, window  # noqa: E402


def _m5_run(tmp_path: Path, reason: int, timeline_extra: list, duration: float = 3.0):
    esp = FakeEsp()                                      # M3, USER_REQ until the pilot presses [5]; then what the firmware reports
    def after_the_press() -> None:                       # after M5 without a lease: M2 + the given reason, in every frame
        esp.mode_id, esp.reason = 2, reason
    pkts = _run([*ARM_SEQ, (0.90, "key", b"5"), (0.91, "call", after_the_press), *timeline_extra], duration, tmp_path,
                ["--enable-auto"], esp=esp)
    return esp, pkts


@linux_only
def test_m5_request_is_kept_while_the_esp_answers_auto_lease_expired(tmp_path: Path) -> None:
    esp, pkts = _m5_run(tmp_path, 12, [])               # 12 = AUTO_LEASE_EXPIRED, reported in every frame
    late = window(pkts, 1.0, 2.9)
    assert {p.req for p in late} == {5}, sorted({p.req for p in late})        # not flipped back to M2 by the sync
    assert at(pkts, 0.85).req == 3
    assert all(p.flags & 0x10 for p in late)                                   # ENABLE_AUTO flag stays on


@linux_only
def test_the_pilot_can_still_leave_m5_with_a_mode_key(tmp_path: Path) -> None:
    esp, pkts = _m5_run(tmp_path, 12, [(1.6, "key", b"2")])
    assert at(pkts, 1.5).req == 5 and at(pkts, 1.8).req == 2 and at(pkts, 2.8).req == 2


@linux_only
def test_stick_override_still_returns_the_request_to_the_esp_mode(tmp_path: Path) -> None:
    esp, pkts = _m5_run(tmp_path, 8, [])               # 8 = STICK_OVERRIDE_TO_M2: the pilot took over, the sender follows the ESP
    assert at(pkts, 1.5).req == 2 and at(pkts, 2.8).req == 2


@linux_only
def test_alt_fail_fallback_still_syncs_the_request(tmp_path: Path) -> None:
    esp = FakeEsp()
    esp.mode_id, esp.reason = 3, 7                      # 7 = ALT_FAIL_FALLBACK_M3
    pkts = _run([*ARM_SEQ, (0.90, "key", b"1")], 2.5, tmp_path, [], esp=esp)
    assert at(pkts, 2.0).req == 3
