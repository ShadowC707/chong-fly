"""Runner `--gym-profile`: bridge admission for M5 at 0.50 m, in memory only. Synthetic telemetry goes through FlightLinkCore in AUTO mode,
exactly as the runner drives it: the pilot is in M5 (the firmware reports M2 / prev M5 / AUTO_LEASE_EXPIRED because no lease exists yet),
the ESP's own throttle is ~1620 (NOT the simulator's 1213), and a lease is an `auto_setpoint` Outgoing."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from edge.flight_link import protocol as P
from edge.flight_link.core import CoreConfig, FlightLinkCore
from edge.flight_link.gym_profile import (GYM_HEIGHT_M, THROTTLE_DIFFERENCE_OFF_PWM, GymProfileSystemFactory, _clip_manual, describe as gym_describe)
from edge.flight_link.mock_esp import TelemetrySynth
from edge.flight_link.relaxed_budgets import RelaxedSystemFactory, relax_adapter_config
from edge.flight_link.runner import main
from simulation.altitude_control import AltitudeSample
from simulation.sensor_schedule import SampleSchedule

ROOT = Path(__file__).resolve().parents[1]
GATE_FILES = ('edge/sensors.py', 'edge/flight_bridge.py', 'edge/mvp_profile.py', 'edge/flight_link/core.py', 'edge/flight_link/sensors.py',
              'edge/runtime.py', 'edge/system.py', 'data/edge/k306_adaptive_tau_v1/altitude_control.py', 'data/edge/k306_adaptive_tau_v1/metadata.json')


def _digest():
    return {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in GATE_FILES}


def _stream(n, height_m, clear_m, *, thr=1620, k0=0, seq0=1000, heights=None, esp_boot_s=3.2, single_zone=False):
    """n telemetry frames at 50 Hz: the drone hovers at `height_m` (or `heights[i]`), a wall `clear_m` away fills the whole ToF matrix, sticks centred,
    the ESP reports its own AltitudeHold throttle `thr` and the M5-requested-but-no-lease signature.
    `single_zone`: only ONE zone sees something at `clear_m`, the rest is free at 2 m. A wall that fills all 64 zones at 0.6 m also moves the
    network's R/P/Y, so a refusal could come from the R/P agreement instead of the clearance clause; one zone keeps the network quiet."""
    synth, schedule = TelemetrySynth(esp_boot_s=esp_boot_s), SampleSchedule('multi')
    out = []
    for i in range(n):
        k = k0+i
        t = k*0.02
        h = height_m if heights is None else heights[i]
        tof = np.full(64, min(1.0, (2.0 if single_zone else clear_m)/3.5), np.float32)
        if single_zone: tof[27] = clear_m/3.5
        frame = schedule.frame(k, np.zeros(2, np.float32), tof, AltitudeSample(h-0.018, 0., 0., t, True))
        out.append((t, synth.build(seq=seq0+k, now_s=t, frame=frame, omega_pqr=(0, 0, 0), yaw_rad=0., active_mode=P.FlightMode.M2_CALM,
                                   prev_mode=P.FlightMode.M5_AUTO, mode_reason=P.ModeReason.AUTO_LEASE_EXPIRED,
                                   crsf_aetr=(1500, 1500, thr, 1500))))
    return out


def _drive(core, stream):
    outgoing = []
    for t, data in stream:
        outgoing += core.on_datagram(data, t+1000.0)
    return outgoing


def _leases(outgoing): return [o for o in outgoing if o.kind == 'auto_setpoint']


def _gym_core(*, relaxed=False):
    base = RelaxedSystemFactory() if relaxed else None
    return FlightLinkCore(CoreConfig(mode='AUTO'), adapter_config=relax_adapter_config() if relaxed else None,
                          system_factory=GymProfileSystemFactory(base=base))


def _plain_core():
    return FlightLinkCore(CoreConfig(mode='AUTO'))


# ---------------------------------------------------------------------------------------------------- the four cases of the request
def test_h_0_5_with_clear_space_gets_a_lease_even_with_the_real_esp_throttle():
    core = _gym_core()
    outgoing = _drive(core, _stream(150, 0.50, 1.5))
    leases = _leases(outgoing)
    assert leases, core.stats.counters
    assert core.stats.counters.get('bridge_faults', 0) == 0
    first = next(i for i, r in enumerate(core.records) if r.result and r.result['lease'] is not None)
    assert first >= 20                                              # the 0.5 s dwell (25 ticks) has to elapse first
    for lease in leases:                                            # the network's R/P/Y in a clear scene: within the bridge's own agreement limits
        _, roll, pitch, yaw = P.decode_auto_setpoint(lease.data).trpy_pwm
        assert abs(roll-1500) <= 35 and abs(pitch-1500) <= 35 and abs(yaw-1500) <= 20


def _assert_only_clearance_is_left_to_refuse(core):
    """The last ticks' preview R/P/Y agree with the (centred) manual sticks within the bridge's own limits, there is no fault, and height / flow / vz /
    tilt are clean by construction (the same scene with the obstacle away gets a lease): so the refusal can only be the clearance clause."""
    ticked = [r for r in core.records if r.result is not None and r.result.get('preview_pwm') is not None]
    assert len(ticked) > 100 and core.stats.counters.get('bridge_faults', 0) == 0
    for r in ticked[-50:]:
        _, roll, pitch, yaw = r.result['preview_pwm']
        assert abs(roll-1500) <= 35 and abs(pitch-1500) <= 35 and abs(yaw-1500) <= 20


def test_h_0_5_with_an_obstacle_at_0_6_m_gets_no_lease_and_no_fault():
    """NOT an isolated clearance test: at 0.6 m the network reacts strongly (no single zone keeps its R/P/Y inside the agreement limits), so the R/P/Y agreement clauses
    refuse as well (the net turns away: yaw ~+140 us). The clearance clause is isolated by test_clearance_clause_is_untouched_at_0_95_m (obstacle at 0.92 m, network quiet)."""
    for single_zone in (False, True):
        core = _gym_core()
        assert not _leases(_drive(core, _stream(200, 0.50, 0.6, single_zone=single_zone)))
        assert core.stats.counters.get('ticks', 0) > 100 and core.stats.counters.get('bridge_faults', 0) == 0
    outside = [r for r in core.records if r.result and r.result.get('preview_pwm') is not None and
               (max(abs(r.result['preview_pwm'][1]-1500), abs(r.result['preview_pwm'][2]-1500)) > 35 or abs(r.result['preview_pwm'][3]-1500) > 20)]
    assert outside      # the network does react (R/P beyond 35 us or yaw beyond 20 us from the centred sticks): why this case is not isolating


def test_h_0_8_gets_no_lease():
    core = _gym_core()
    outgoing = _drive(core, _stream(200, 0.80, 1.5))
    assert not _leases(outgoing)
    assert core.stats.counters.get('ticks', 0) > 100 and core.stats.counters.get('bridge_faults', 0) == 0


def test_without_the_flag_h_0_5_gets_no_lease():
    core = _plain_core()
    outgoing = _drive(core, _stream(200, 0.50, 1.5))
    assert not _leases(outgoing)
    assert core.stats.counters.get('ticks', 0) > 100 and core.stats.counters.get('bridge_faults', 0) == 0


# ---------------------------------------------------------------------------------------------------- the harness and the second throttle clause
def test_control_stock_bridge_leases_at_1_0_m_with_the_simulator_throttle_but_not_with_the_real_one():
    sim_scale = _plain_core()
    assert _leases(_drive(sim_scale, _stream(150, 1.00, 1.5, thr=1213))), 'the harness itself must be able to produce a lease'
    real_scale = _plain_core()
    assert not _leases(_drive(real_scale, _stream(150, 1.00, 1.5, thr=1620)))   # throttle clauses alone block it (manual 1620 outside 1100..1400)
    assert real_scale.stats.counters.get('bridge_faults', 0) == 0


def test_the_manual_throttle_range_clause_is_what_the_clip_removes():
    """Gym profile without the clip would still be refused (and would fault on engagement): prove it by removing only the clip."""
    core = _gym_core()
    bridge = core.system.bridge
    del bridge.tick                                                 # drop the instance wrapper, back to the class method
    outgoing = _drive(core, _stream(200, 0.50, 1.5, thr=1620))
    assert not _leases(outgoing)


def test_height_window_edges_are_0_40_to_0_60():
    for h, expected in ((0.42, True), (0.58, True), (0.37, False), (0.63, False)):
        core = _gym_core()
        assert bool(_leases(_drive(core, _stream(150, h, 1.5)))) is expected, h


def test_clearance_clause_is_untouched_at_0_95_m():
    for clear, expected in ((0.96, True), (0.92, False)):
        core = _gym_core()
        assert bool(_leases(_drive(core, _stream(150, 0.50, clear, single_zone=True)))) is expected, clear
        if not expected: _assert_only_clearance_is_left_to_refuse(core)


def test_once_in_auto_the_admission_is_not_checked_again_but_an_abrupt_range_jump_still_revokes():
    """The bridge only gates ENTRY ('AUTO reflexes remain allowed to exceed the envelope'): a lease goes on while the drone climbs out of 0.4..0.6 m.
    A 0.4 m jump inside one 20 ms tick is a different mechanism (the altitude controller's ABRUPT_RANGE_JUMP fault -> bridge FAULT -> revoke)."""
    for rate in (0.10, 0.30):                                       # m/s, after the lease has started (frame 80)
        core = _gym_core()
        heights = [0.50]*80+[min(1.3, 0.50+rate*0.02*(i+1)) for i in range(120)]
        outgoing = _drive(core, _stream(200, 0.0, 1.5, heights=heights))
        assert max(o.seq_echo for o in _leases(outgoing)) == 1000+199, rate
        assert not [o for o in outgoing if o.kind == 'revoke'] and core.system.bridge.fault is None
    core = _gym_core()
    outgoing = _drive(core, _stream(140, 0.0, 1.5, heights=[0.50]*80+[0.90]*60))
    assert max(o.seq_echo for o in _leases(outgoing)) < 1000+85
    assert [o for o in outgoing if o.kind == 'revoke'] or core.stats.counters.get('bridge_faults', 0) >= 1


# ---------------------------------------------------------------------------------------------------- survives resets, composes
def test_lease_is_issued_again_after_a_gap_reset():
    core = _gym_core()
    first = _drive(core, _stream(100, 0.50, 1.5))
    assert _leases(first)
    gap = _drive(core, _stream(120, 0.50, 1.5, k0=100+10))          # 10 frames (0.2 s) lost -> gap_reset and a new 0.5 s dwell
    assert core.stats.counters.get('gaps', 0) >= 1
    assert core.stats.counters.get('bridge_resets', 0) >= 1
    assert _leases(gap)
    assert core.system.bridge.target_height_m == GYM_HEIGHT_M


def test_lease_is_issued_again_after_a_system_rebuild():
    core = _gym_core()
    assert _leases(_drive(core, _stream(100, 0.50, 1.5)))
    old = core.system
    core._rebuild('esp_restart')
    assert core.system is not old
    assert core.system.bridge.target_height_m == GYM_HEIGHT_M and core.system.bridge.config.max_throttle_difference_pwm == THROTTLE_DIFFERENCE_OFF_PWM
    assert _leases(_drive(core, _stream(100, 0.50, 1.5, k0=100)))


def test_gym_profile_and_relaxed_budgets_compose_and_each_alone_does_what_it_says():
    both = _gym_core(relaxed=True)
    assert both.system.bridge.target_height_m == GYM_HEIGHT_M
    assert both.system.bridge.sensor_tracker.budgets.attitude_max_age_s == 0.06 and both.system.bridge.sensor_tracker.budgets.flow_max_age_s == 0.05
    assert _leases(_drive(both, _stream(150, 0.50, 1.5)))
    gym_only = _gym_core()
    assert gym_only.system.bridge.sensor_tracker.budgets.attitude_max_age_s == 0.04       # budgets are the relaxed flag's job
    relaxed_only = FlightLinkCore(CoreConfig(mode='AUTO'), adapter_config=relax_adapter_config(), system_factory=RelaxedSystemFactory())
    assert relaxed_only.system.bridge.target_height_m == 1.0                              # the window is the gym flag's job
    assert relaxed_only.system.bridge.config.max_throttle_difference_pwm == 15.0
    assert not _leases(_drive(relaxed_only, _stream(150, 0.50, 1.5)))


def test_patch_values_and_no_source_file_is_touched():
    before = _digest()
    stock = FlightLinkCore(CoreConfig()).system.bridge
    assert (stock.target_height_m, stock.config.max_throttle_difference_pwm, stock.config.height_tolerance_m, stock.config.clear_m) == (1.0, 15.0, 0.10, 0.95)
    bridge = FlightLinkCore(CoreConfig(), system_factory=GymProfileSystemFactory()).system.bridge
    c = bridge.config
    assert bridge.target_height_m == 0.50
    assert c.max_throttle_difference_pwm == THROTTLE_DIFFERENCE_OFF_PWM
    assert (c.height_tolerance_m, c.clear_m, c.max_flow, c.max_vertical_speed_mps, c.max_tilt_rad, c.ready_dwell_s) == \
           (stock.config.height_tolerance_m, stock.config.clear_m, stock.config.max_flow, stock.config.max_vertical_speed_mps,
            stock.config.max_tilt_rad, stock.config.ready_dwell_s)
    assert (c.max_attitude_difference_pwm, c.max_yaw_difference_pwm) == (stock.config.max_attitude_difference_pwm, stock.config.max_yaw_difference_pwm)
    assert bridge.runtime.altitude.config.target_height_m == stock.runtime.altitude.config.target_height_m == 1.0   # the runtime's own target is untouched
    assert (bridge.runtime.altitude.config.min_pwm, bridge.runtime.altitude.config.max_pwm) == (1100., 1400.)
    assert FlightLinkCore(CoreConfig()).system.bridge.target_height_m == 1.0               # a normal core is not affected by importing / using the module
    assert _digest() == before


def test_clip_manual_clips_only_the_throttle_and_leaves_malformed_input_to_the_bridge():
    bridge = FlightLinkCore(CoreConfig(), system_factory=GymProfileSystemFactory()).system.bridge
    assert _clip_manual(bridge, (1620.0, 1500.0, 1490.0, 1510.0)) == (1400.0, 1500.0, 1490.0, 1510.0)
    assert _clip_manual(bridge, (1050.0, 1500.0, 1500.0, 1500.0)) == (1100.0, 1500.0, 1500.0, 1500.0)
    assert _clip_manual(bridge, (1250.0, 1500.0, 1500.0, 1500.0)) == (1250.0, 1500.0, 1500.0, 1500.0)
    for bad in (None, (1, 2, 3), (float('nan'), 1500., 1500., 1500.), 'abc'):
        assert _clip_manual(bridge, bad) is bad or _clip_manual(bridge, bad) == bad


def test_describe_names_every_change_and_the_extra_one():
    factory = GymProfileSystemFactory()
    FlightLinkCore(CoreConfig(), system_factory=factory)
    lines = '\n'.join(gym_describe(factory))
    assert 'GYM PROFILE (in memory only; no file is changed)' in lines
    assert 'centre 1.00 m -> 0.50 m' in lines and '0.40..0.60 m' in lines
    assert '|T_target - T_manual| check: 15 us -> OFF' in lines and 'flight_modes.hpp:478' in lines
    assert 'clipped to 1100..1400 us' in lines and 'ADDED beyond the request' in lines
    assert 'UNCHANGED: ToF clearance >= 0.95 m' in lines and 'runtime altitude target stays 1.00 m' in lines
    assert 'UNCONFIRMED' in lines and 'not checked again' in lines and 'KILL' in lines


# ---------------------------------------------------------------------------------------------------- the runner
def test_cli_prints_the_gym_profile_after_the_relaxed_block_and_records_it(capsys, tmp_path):
    main(['--auto', '--relaxed-budgets', '--gym-profile', '--duration', '0.3', '--journal-dir', str(tmp_path/'j'),
          '--listen', '127.0.0.1:0', '--esp', '127.0.0.1:9'])
    captured = capsys.readouterr()
    err = captured.err
    assert err.index('RELAXED BUDGETS') < err.index('GYM PROFILE')
    assert 'centre 1.00 m -> 0.50 m' in err and 'clipped to 1100..1400 us' in err and 'UNCHANGED: ToF clearance >= 0.95 m' in err
    assert 'do not make the bridge issue a lease' not in err                      # that warning would contradict the gym block
    assert 'SHADOW only' not in err
    assert json.loads(captured.out[captured.out.index('{'):])['gym_profile'] is True
    assert 'gym_profile True' in (tmp_path/'j'/'stop_reason.txt').read_text(encoding='utf-8')


def test_cli_without_the_flag_prints_no_gym_block_and_keeps_the_old_warning(capsys):
    main(['--auto', '--relaxed-budgets', '--duration', '0.3', '--no-journal', '--listen', '127.0.0.1:0', '--esp', '127.0.0.1:9'])
    captured = capsys.readouterr()
    assert 'GYM PROFILE' not in captured.err and 'do not make the bridge issue a lease' in captured.err
    assert json.loads(captured.out[captured.out.index('{'):])['gym_profile'] is False


def test_cli_gym_profile_without_auto_says_it_is_shadow_only(capsys):
    main(['--gym-profile', '--duration', '0.3', '--no-journal', '--listen', '127.0.0.1:0', '--esp', '127.0.0.1:9'])
    assert 'SHADOW only, no lease is ever sent' in capsys.readouterr().err
