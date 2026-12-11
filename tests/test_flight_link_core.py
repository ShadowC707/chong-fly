"""D: Pi core + UDP runner against a mock ESP (firmware-faithful lease gate)."""
from pathlib import Path
import socket
import struct
import threading
import time

import pytest

from edge.flight_link import protocol as P
from edge.flight_link.core import CoreConfig, FlightLinkCore, pilot_wants_auto
from edge.flight_link.mock_esp import MockEsp
from tests.flight_link_support import Bench, PI_OFFSET_S

ROOT = Path(__file__).resolve().parents[1]


def make(mode='SHADOW', esp=None, **config):
    core = FlightLinkCore(CoreConfig(mode=mode, **config))
    return Bench(core, esp), core


def test_shadow_is_the_default_and_never_sends_even_when_the_pilot_holds_m5():
    assert CoreConfig().mode == 'SHADOW'
    bench, core = make()
    bench.run(3.0)
    assert bench.sent == [] and bench.esp.counters['setpoints_received'] == 0
    assert core.stats.counters.get('ticks', 0) >= 140
    assert 'setpoints_sent' not in core.stats.counters
    ready = [r for r in core.records if r.result is not None and r.result['reason'] == 'ready']
    assert ready and all(r.request == 'SHADOW' for r in core.records)   # it computes, and keeps asking SHADOW


def test_shadow_heartbeat_sends_only_invalid_packets():
    bench, core = make(send_invalid_in_shadow=True)
    bench.run(1.0)
    assert bench.sent and {o.kind for _, o in bench.sent} == {'heartbeat'}
    assert all(P.decode_auto_setpoint(o.data).flags == 0 for _, o in bench.sent)
    assert bench.esp.counters['lease_ok_steps'] == 0


def test_auto_flag_alone_is_not_enough_the_pilot_must_hold_m5():
    bench, core = make('AUTO', MockEsp(pilot_req=P.FlightMode.M2_CALM))
    bench.run(3.0)
    assert bench.sent == []
    assert all(r.request == 'SHADOW' for r in core.records)


def test_auto_engages_after_the_ready_dwell_and_the_esp_accepts_every_lease():
    bench, core = make('AUTO')
    bench.run(3.0)
    assert bench.sent, 'no lease was ever issued'
    first_t = bench.sent[0][0]
    assert 0.45 <= first_t <= 1.2                                    # 0.5 s dwell in SHADOW first
    leases = [P.decode_auto_setpoint(o.data) for _, o in bench.sent if o.kind == 'auto_setpoint']
    assert leases and all(0 < l.ttl_ms <= 40 and l.flags == 1 and len(l.trpy_pwm) == 4 for l in leases)
    assert all(1000 <= v <= 2000 for l in leases for v in l.trpy_pwm)
    # firmware gate: the echo must be at most 2 telemetry frames behind the newest frame the ESP had sent
    assert bench.esp.counters['lease_ok_steps'] >= len(leases)-2
    assert bench.esp.active_mode == P.FlightMode.M5_AUTO
    seqs = [P.decode_auto_setpoint(o.data).sensor_seq_echo for _, o in bench.sent]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)       # strictly increasing echoes


def test_lease_throttle_is_the_pis_own_consistent_value_and_never_the_esp_override_target():
    bench, core = make('AUTO')
    bench.run(2.0)
    last = P.decode_auto_setpoint(bench.sent[-1][1].data)
    assert 1100 <= last.trpy_pwm[0] <= 1400            # network/altitude stage value, ignored by the firmware


def test_stale_data_never_produces_a_setpoint_and_revokes():
    bench, core = make('AUTO')
    bench.run(2.0)
    assert core.engaged
    sent_before = len(bench.sent)
    outs = bench.step(extra_delay_s=0.080)             # telemetry arrives 80 ms late: flow/attitude are 80+ ms old
    assert [o.kind for o in outs] == ['revoke']
    assert P.decode_auto_setpoint(outs[0].data).flags == 0
    assert core.records[-1].status.startswith('skipped:stale_')
    assert len(bench.sent) == sent_before+1
    assert not core.engaged


def test_one_lost_frame_revokes_then_rewarms_before_engaging_again():
    bench, core = make('AUTO')
    bench.run(2.0)
    engaged_time = len([1 for _, o in bench.sent if o.kind == 'auto_setpoint'])
    bench.step(drop=True)                               # a single lost telemetry frame -> 40 ms between ticks
    outs = bench.step()
    assert core.records[-1].status == 'gap_reset' and 'gap_40ms' in core.records[-1].notes[0]
    assert [o.kind for o in outs] == ['revoke']
    t_gap = bench.t
    bench.run(2.0)
    later = [t for t, o in bench.sent if o.kind == 'auto_setpoint' and t > t_gap]
    assert later and later[0]-t_gap >= 0.45             # the pinned bridge needs its 0.5 s dwell again
    assert core.stats.counters['gaps'] == 1 and core.stats.counters['bridge_resets'] == 1
    assert not core.stats.counters.get('bridge_faults')  # recovered through MANUAL, never through a latched FAULT
    assert engaged_time > 50


def test_malformed_datagrams_are_rejected_without_ticking():
    bench, core = make('AUTO')
    bench.run(0.5)
    ticks = core.stats.counters['ticks']
    good = bench.synth.build(seq=9000, now_s=bench.t, frame=bench.schedule.frame(500, __import__('numpy').zeros(2, 'f'), __import__('numpy').ones(64, 'f'),
                             __import__('simulation.altitude_control', fromlist=['AltitudeSample']).AltitudeSample(.982, 0., 0., bench.t, True)),
                             omega_pqr=(0, 0, 0), yaw_rad=0.)
    for bad in (good[:-1], good+b'\0', b'', struct.pack('<H', 0xCF50)+good[2:], good[:-1]+bytes([good[-1] ^ 0x40])):
        assert core.on_datagram(bad, bench.t+PI_OFFSET_S) == []
    assert core.stats.counters['ticks'] == ticks
    assert core.stats.counters['rejected_size'] == 3 and core.stats.counters['rejected_magic'] == 1 and core.stats.counters['rejected_crc'] == 1


def test_bunched_frames_do_not_trip_the_bridge_step_window():
    """A frame 9.7 ms late followed by an on-time one arrive 10.3 ms apart: below the bridge's 10 ms minimum step
    once processing is added, so the second tick is deferred (never faulted)."""
    import numpy as np
    from simulation.altitude_control import AltitudeSample
    bench, core = make('AUTO')
    bench.run(1.0)
    ticks, previous_tick = core.stats.counters['ticks'], core.last_tick_s

    def frame_bytes(k):
        t = bench.t+0.02*k
        frame = bench.schedule.frame(bench.k+k, np.zeros(2, 'f'), np.ones(64, 'f'), AltitudeSample(.982, 0., 0., t, True))
        return bench.synth.build(seq=bench.esp.telem_seq+1+k, now_s=t, frame=frame, omega_pqr=(0, 0, 0), yaw_rad=0.,
                                 crsf_aetr=(1500, 1500, bench.thr, 1500), active_mode=5, prev_mode=2, mode_reason=1)
    late = previous_tick+0.0297
    core.on_datagram(frame_bytes(0), late)
    assert core.stats.counters['ticks'] == ticks+1
    assert core.on_datagram(frame_bytes(1), late+0.0003) == []        # 0.3 ms after the last tick: deferred
    assert core.next_due_s() == pytest.approx(late+core.config.min_tick_gap_s)
    core.poll(late+0.0106)
    assert core.stats.counters['ticks'] == ticks+2 and not core.stats.counters.get('bridge_faults')
    assert not core.stats.counters.get('gaps')


def test_a_frame_more_than_10ms_late_forces_a_documented_bridge_reset():
    """Consequence of the pinned FlightBridge step window (10..30 ms): jitter above ~10 ms is not survivable in AUTO."""
    bench, core = make('AUTO')
    bench.run(1.5)
    bench.step(extra_delay_s=0.012)                    # 32 ms since the previous tick
    assert core.records[-1].status == 'gap_reset'
    assert core.stats.counters['gaps'] == 1


def test_pilot_wants_auto_truth_table():
    def packet(**kw):
        base = dict(status_flags=P.STATUS_ARMED | P.STATUS_LINK_OK, active_mode=2, prev_mode=2, mode_reason=1)
        base.update(kw)
        return type('Pkt', (), base)()
    assert pilot_wants_auto(packet(active_mode=5))
    assert pilot_wants_auto(packet(active_mode=2, prev_mode=5, mode_reason=P.ModeReason.AUTO_LEASE_EXPIRED))
    assert not pilot_wants_auto(packet())                                                    # plain M2
    assert not pilot_wants_auto(packet(active_mode=2, prev_mode=5, mode_reason=P.ModeReason.STICK_OVERRIDE_TO_M2))
    assert not pilot_wants_auto(packet(active_mode=5, status_flags=P.STATUS_LINK_OK))        # disarmed
    assert not pilot_wants_auto(packet(active_mode=5, status_flags=P.STATUS_ARMED | P.STATUS_LINK_OK | P.STATUS_KILL_LATCHED))
    assert not pilot_wants_auto(packet(active_mode=5, status_flags=P.STATUS_ARMED))          # link not ok
    assert not pilot_wants_auto(packet(active_mode=5, mode_reason=P.ModeReason.TILT_OVER_60_DISARM))


def test_pilot_stick_override_returns_to_shadow_and_revokes():
    bench, core = make('AUTO')
    bench.run(2.0)
    assert core.engaged
    bench.esp.pilot_req = P.FlightMode.M2_CALM          # pilot moved a stick: firmware drops to M2 (STICK_OVERRIDE_TO_M2)
    bench.esp.reason = P.ModeReason.STICK_OVERRIDE_TO_M2
    outs = bench.step()
    outs += bench.step()
    assert not core.engaged
    assert core.records[-1].request == 'SHADOW'
    assert any(o.kind == 'revoke' for o in outs)


def test_esp_restart_rebuilds_the_session_and_resets_the_clock():
    bench, core = make('AUTO')
    bench.run(1.5)
    first = core.session_id
    bench.esp.telem_seq = 0                               # rebooted: micros() and seq restart
    bench.synth.esp_boot_s = -bench.t + 0.01
    bench.step()
    assert core.stats.counters['esp_restarts'] == 1 and core.session_id != first
    bench.run(1.5)
    assert core.stats.counters['ticks'] > 100


def test_system_tick_stays_inside_the_20ms_budget_on_this_host_and_latency_is_recorded():
    bench, core = make('AUTO')
    bench.run(3.0)
    summary = core.stats.summary()
    assert summary['system_tick']['p99_ms'] < 20 and summary['arrival_to_setpoint']['n'] > 100
    assert summary['arrival_to_setpoint']['max_ms'] < 20


def test_the_pi_side_never_emits_rc_packets_or_the_enable_auto_flag():
    for name in ('core.py', 'runner.py', 'journal.py', 'sensors.py'):
        text = (ROOT/'edge/flight_link'/name).read_text(encoding='utf-8')
        assert 'encode_flight_rc' not in text and 'RC_FLAG_ENABLE_AUTO' not in text and 'MAGIC_FLIGHT_RC' not in text


# ------------------------------------------------------------------------------ real UDP sockets on loopback
def test_udp_runner_shadow_and_auto_over_loopback():
    from edge.flight_link.runner import UdpRunner
    from tests.flight_link_support import TelemetrySynth
    import numpy as np
    from simulation.altitude_control import AltitudeSample
    from simulation.sensor_schedule import SampleSchedule

    def session(mode):
        esp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        esp_sock.bind(('127.0.0.1', 0))
        core = FlightLinkCore(CoreConfig(mode=mode))
        runner = UdpRunner(core, listen=('127.0.0.1', 0), esp=esp_sock.getsockname())
        target = runner.sock.getsockname()
        received = []
        esp = MockEsp()
        stop = threading.Event()

        def run_esp():
            # Windows rounds socket timeouts to ~15 ms, which would bunch frames: spin on a non-blocking socket instead.
            synth, schedule, k, thr = TelemetrySynth(), SampleSchedule('multi'), 0, 1213.
            tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            esp_sock.setblocking(False)
            start = time.perf_counter()
            while not stop.is_set():
                t = time.perf_counter()-start
                try:
                    data, _ = esp_sock.recvfrom(64)
                    received.append(P.decode_auto_setpoint(data)); esp.receive(data, t)
                except (BlockingIOError, socket.timeout):
                    pass
                if t < k*0.02:
                    time.sleep(0)
                    continue
                frame = schedule.frame(k, np.zeros(2, np.float32), np.ones(64, np.float32), AltitudeSample(.982, 0., 0., k*0.02, True))
                rpy = esp.step(t); a, pm, r = esp.telemetry_modes(); esp.telem_seq += 1
                tx.sendto(synth.build(seq=esp.telem_seq, now_s=k*0.02, frame=frame, omega_pqr=(0, 0, 0), yaw_rad=0., active_mode=a,
                                      prev_mode=pm, mode_reason=r, crsf_aetr=(rpy[0], rpy[1], thr, rpy[2])), target)
                k += 1
            tx.close()
        thread = threading.Thread(target=run_esp); thread.start()
        try:
            runner.run(duration_s=4.0)
        finally:
            stop.set(); thread.join(); esp_sock.close()
        return core, runner, received, esp

    core, runner, received, esp = session('SHADOW')
    assert received == [] and core.stats.counters['ticks'] > 100
    core, runner, received, esp = session('AUTO')
    assert core.stats.counters['ticks'] > 100
    leases = [p for p in received if p.flags == 1]
    assert leases and runner.sent_latency_s and max(runner.sent_latency_s) < 0.040
    assert all(p.ttl_ms <= 40 for p in received)


def test_tee_forwards_telemetry_bytes_untouched():
    from edge.flight_link import tee
    listen = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); listen.bind(('127.0.0.1', 0))
    sink = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); sink.bind(('127.0.0.1', 0)); sink.settimeout(2.0)
    counted = []
    thread = threading.Thread(target=lambda: counted.append(tee.run(None, [sink.getsockname()], duration=0.8, sock=listen)))
    thread.start()
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    payload = bytes(range(256))+bytes(8)
    sender.sendto(payload, listen.getsockname())
    assert sink.recvfrom(2048)[0] == payload
    thread.join(); sender.close(); sink.close(); listen.close()
    assert counted == [1]
