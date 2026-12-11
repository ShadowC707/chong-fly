"""C: telemetry -> SensorSnapshot, same units/normalisation as the simulator, within quantisation."""
import math

import numpy as np
import pytest

from edge.flight_link import protocol as P
from edge.flight_link.clock import ClockMapper
from edge.flight_link.mock_esp import STATUS_NOMINAL, TelemetrySynth
from edge.flight_link.sensors import AdapterConfig, TelemetrySensorAdapter
from edge.sensors import SensorBudgets, SensorTracker
from simulation.altitude_control import AltitudeSample
from simulation.sensor_schedule import SampleSchedule

PI_OFFSET_S = 1000.0
MIN_DELAY_S = 0.004


def physical_stream(n=300, seed=7, omega_scale=1.0, flow_scale=0.2):
    """Direct simulator inputs (SampleSchedule 'multi') plus the body rates the sensor would also feel."""
    rng = np.random.default_rng(seed)
    schedule = SampleSchedule('multi')
    out = []
    flow = np.zeros(2); tof = np.full(64, .5); roll = pitch = 0.
    omega = np.zeros(3)
    for i in range(n):
        flow = np.clip(flow+rng.normal(0, .02, 2), -flow_scale, flow_scale)
        tof = np.clip(tof+rng.normal(0, .01, 64), .03, 1.)
        roll = float(np.clip(roll+rng.normal(0, .004), -.12, .12)); pitch = float(np.clip(pitch+rng.normal(0, .004), -.12, .12))
        omega = np.clip(omega+rng.normal(0, .05, 3)*omega_scale, -1.5, 1.5)
        t = i*.02
        altitude = AltitudeSample(float(.98+.02*math.sin(i/17)), roll, pitch, t, True)
        out.append(dict(i=i, t=t, frame=schedule.frame(i, flow.astype(np.float32), tof.astype(np.float32), altitude),
                        omega=omega.copy(), yaw=0.1*i/50))
    return out


def run_through_packets(stream, config=None, *, jitter=0.003, seed=3, snapshot_every=1):
    config = config or AdapterConfig()
    synth, adapter, rng = TelemetrySynth(config), TelemetrySensorAdapter(config), np.random.default_rng(seed)
    results = []
    for k, s in enumerate(stream):
        data = synth.build(seq=1000+k, now_s=s['t'], frame=s['frame'], omega_pqr=s['omega'], yaw_rad=s['yaw'])
        arrival = s['t']+PI_OFFSET_S+MIN_DELAY_S+(rng.uniform(0, jitter) if k else 0.0)
        ingest = adapter.ingest(P.decode_telemetry(data), arrival)
        assert ingest.accepted
        if k % snapshot_every == 0:
            snapshot, report = adapter.snapshot(arrival+0.0005)
            results.append((s, snapshot, report))
    return results, adapter


def test_packet_round_trip_matches_direct_simulator_inputs_within_quantisation():
    results, _ = run_through_packets(physical_stream())
    count_q = 0.5*0.0021/0.02/4.0        # half a PMW3901 count, normalised: 0.0131
    gyro_q = 0.5*math.radians(2000/32768)/4.0
    worst = dict(tof=0., flow=0., range=0., angle=0.)
    checked = 0
    for s, snap, report in results[3:]:
        assert snap is not None, report
        direct = s['frame']
        worst['tof'] = max(worst['tof'], float(np.abs(np.array(snap.tof.value)-np.array(direct.tof.value)).max()))
        worst['flow'] = max(worst['flow'], float(np.abs(np.array(snap.flow.value)-np.array(direct.flow.value)).max()))
        worst['range'] = max(worst['range'], abs(snap.altitude.value[0]-direct.altitude.value[0]))
        worst['angle'] = max(worst['angle'], max(abs(a-b) for a, b in zip(snap.attitude.value, direct.attitude.value)),
                             max(abs(a-b) for a, b in zip(snap.altitude.value[1:], direct.altitude.value[1:])))
        checked += 1
    assert checked > 250
    assert worst['tof'] <= 0.5/3500+1e-9                     # half a millimetre
    assert worst['range'] <= 0.5e-3+1e-9
    assert worst['angle'] <= math.radians(0.05)+1e-9         # half of 0.1 degree
    assert worst['flow'] <= count_q+gyro_q+1e-6               # sample times are exact in this stream (age 0)


def test_flow_dt_error_from_ms_floored_ages_is_bounded():
    """Real PMW3901 samples sit anywhere inside the 20 ms tick; age is floored to 1 ms -> dt known to +-1 ms."""
    stream = physical_stream(seed=11)
    rng = np.random.default_rng(5)
    config = AdapterConfig()
    synth, adapter = TelemetrySynth(config), TelemetrySensorAdapter(config)
    count_q = 0.5*0.0021/0.02/4.0
    worst = 0.
    base_phase = float(rng.uniform(0.0, 0.017))
    for k, s in enumerate(stream):
        frame = s['frame']
        # the 5 ms sensor loop reads PMW3901 ~20 ms apart at some phase inside the 20 ms telemetry tick;
        # +-1 ms of jitter makes consecutive intervals 19..21 ms while the age field is floored to whole ms
        shift = base_phase+float(rng.uniform(0.0, 0.001))
        flow = frame.flow.__class__(frame.flow.sample_id, frame.flow.timestamp_s-shift, frame.flow.value)
        shifted = frame.__class__(frame.sequence, frame.timestamp_s, flow, frame.tof, frame.altitude, frame.attitude)
        data = synth.build(seq=1000+k, now_s=s['t'], frame=shifted, omega_pqr=s['omega'], yaw_rad=0.)
        arrival = s['t']+PI_OFFSET_S+MIN_DELAY_S
        adapter.ingest(P.decode_telemetry(data), arrival)
        snap, _ = adapter.snapshot(arrival+0.0005)
        if k > 3 and snap is not None:
            worst = max(worst, float(np.abs(np.array(snap.flow.value)-np.array(frame.flow.value)).max()))
    # interval error <= 2 ms of 19 ms (1 ms floor of the ages + 1 ms true jitter) -> up to ~10.5 % of |flow| <= 0.2,
    # plus half a count at the shortest interval (19 ms) and the gyro LSB
    assert worst <= count_q*20/19+0.2*2/19+2e-4


def test_new_flow_sample_is_inferred_only_when_capture_time_advances():
    config = AdapterConfig()
    synth, adapter = TelemetrySynth(config), TelemetrySensorAdapter(config)
    stream = physical_stream(n=12)
    ids = []
    for k, s in enumerate(stream):
        data = synth.build(seq=1+k, now_s=s['t'], frame=s['frame'], omega_pqr=(0, 0, 0), yaw_rad=0.)
        adapter.ingest(P.decode_telemetry(data), s['t']+PI_OFFSET_S)
        ids.append(adapter.measurements['flow'].sample_id)
    assert ids == list(range(12))
    # the same telemetry content 5 ms later (a re-sent frame with a new seq): flow age grows, no new sample
    p = P.decode_telemetry(synth.build(seq=50, now_s=stream[-1]['t'], frame=stream[-1]['frame'], omega_pqr=(0, 0, 0), yaw_rad=0.))
    p2 = P.TelemetryPacket(**{**vars(p), 'seq': 51, 'esp_ts_us': p.esp_ts_us+5000, 'flow_age_ms': p.flow_age_ms+5})
    before = adapter.measurements['flow']
    adapter.ingest(p2, stream[-1]['t']+PI_OFFSET_S+0.005)
    assert adapter.measurements['flow'] is before


def test_flow_formula_is_counts_times_rad_per_pixel_over_dt_derotated_and_normalised():
    c = AdapterConfig()
    adapter = TelemetrySensorAdapter(c)
    base = dict(vars(P.TelemetryPacket(**{n: ((0,)*k if k > 1 else 0) for n, _, k in P.TELEMETRY_FIELDS})))
    def packet(seq, dx, dy, gyro, t_us):
        v = dict(base, seq=seq, esp_ts_us=t_us, status_flags=STATUS_NOMINAL, flow_dx=dx, flow_dy=dy, gyro_raw=gyro,
                 msp_att_age_ms=0, alt_age_ms=0, flow_age_ms=0, tof_age_ms=0, alt_slant_mm=1000, alt_sample_id=seq,
                 tof_sample_id=seq, tof_dist_mm=(2000,)*64)
        return P.TelemetryPacket(**{**v, 'magic': P.MAGIC_TELEMETRY, 'crc16': 0})
    adapter.ingest(packet(1, 0, 0, (0, 0, 0), 1_000_000), 10.0)
    k = math.radians(2000/32768)
    adapter.ingest(packet(2, 5, -4, (0, 0, 0), 1_020_000), 10.02)
    fx, fy = adapter.measurements['flow'].value
    assert fx == pytest.approx(5*0.0021/0.02/4.0) and fy == pytest.approx(-4*0.0021/0.02/4.0)
    assert adapter.flow_diag['dt_source'] == 'measured' and adapter.flow_diag['dt_s'] == pytest.approx(0.02)
    # derotation: +q on x, -p on y (pmw3901_emulator.py), gyro LSB = 2000/32768 deg/s
    adapter.ingest(packet(3, 0, 0, (1000, -2000, 0), 1_040_000), 10.04)
    fx, fy = adapter.measurements['flow'].value
    assert fx == pytest.approx(-2000*k/4.0) and fy == pytest.approx(-1000*k/4.0)
    # saturates like the simulator's clip(rate/4, -1, 1)
    adapter.ingest(packet(4, 120, 0, (0, 0, 0), 1_060_000), 10.06)
    assert adapter.measurements['flow'].value[0] == 1.0
    # a skipped sample (60 ms gap): counts still cover one firmware period, not the gap
    adapter.ingest(packet(5, 3, 0, (0, 0, 0), 1_120_000), 10.12)
    assert adapter.flow_diag['dt_source'] == 'nominal_after_gap'
    assert adapter.measurements['flow'].value[0] == pytest.approx(3*0.0021/0.02/4.0)


def test_unfiltered_flow_is_used_not_the_firmware_filtered_velocity():
    config = AdapterConfig()
    synth, adapter = TelemetrySynth(config), TelemetrySensorAdapter(config)
    s = physical_stream(n=4, flow_scale=.05)[-1]
    data = synth.build(seq=9, now_s=s['t'], frame=s['frame'], omega_pqr=(0, 0, 0), yaw_rad=0.)
    p = P.decode_telemetry(data)
    assert p.flow_vx_mms == 0 and p.flow_vy_mms == 0    # the filtered fields are zero here ...
    adapter.ingest(p, s['t']+PI_OFFSET_S)
    assert any(abs(v) > 0 for v in adapter.measurements['flow'].value) or p.flow_dx == p.flow_dy == 0  # ... and unused


@pytest.mark.parametrize('channel', ['flow', 'tof', 'altitude', 'attitude'])
def test_stale_channels_are_refused_not_repaired(channel):
    wide = dict(flow_max_age_s=10., tof_max_age_s=10., altitude_max_age_s=10., attitude_max_age_s=10.)
    wide[channel+'_max_age_s'] = 0.05
    results, adapter = run_through_packets(physical_stream(n=10), AdapterConfig(budgets=SensorBudgets(**wide)))
    m = adapter.measurements[channel]
    assert adapter.snapshot(m.timestamp_s+0.04)[0] is not None
    snap, report = adapter.snapshot(m.timestamp_s+0.06)
    assert snap is None and report['reason'] == 'stale_'+channel


def test_invalid_channel_flags_refuse_a_snapshot():
    config = AdapterConfig()
    for flag, reason in ((P.STATUS_TOF_VALID, 'tof_invalid'), (P.STATUS_ALT_VALID, 'altitude_invalid'),
                         (P.STATUS_FLOW_VALID, 'flow_invalid')):
        synth, adapter = TelemetrySynth(config), TelemetrySensorAdapter(config)
        s = physical_stream(n=3)[-1]
        data = synth.build(seq=1, now_s=s['t'], frame=s['frame'], omega_pqr=(0, 0, 0), yaw_rad=0., status_flags=STATUS_NOMINAL & ~flag)
        adapter.ingest(P.decode_telemetry(data), s['t']+PI_OFFSET_S)
        snap, report = adapter.snapshot(s['t']+PI_OFFSET_S)
        assert snap is None and report['reason'] == reason


def test_flow_invalid_zero_policy_substitutes_zero_counts_explicitly():
    config = AdapterConfig(flow_invalid_policy='zero')
    synth, adapter = TelemetrySynth(config), TelemetrySensorAdapter(config)
    stream = physical_stream(n=5)
    for k, s in enumerate(stream):
        data = synth.build(seq=1+k, now_s=s['t'], frame=s['frame'], omega_pqr=(0, 0, 0), yaw_rad=0.,
                           status_flags=STATUS_NOMINAL & ~P.STATUS_FLOW_VALID)
        adapter.ingest(P.decode_telemetry(data), s['t']+PI_OFFSET_S)
    snap, _ = adapter.snapshot(stream[-1]['t']+PI_OFFSET_S)
    assert snap is not None and snap.flow.value == (0.0, 0.0)


@pytest.mark.parametrize('flip_rows,flip_cols,transpose', [(False, False, False), (True, False, False), (False, True, False), (False, False, True)])
def test_tof_orientation_options_are_applied_and_default_is_the_simulator_order(flip_rows, flip_cols, transpose):
    config = AdapterConfig(tof_flip_rows=flip_rows, tof_flip_cols=flip_cols, tof_transpose=transpose)
    synth, adapter = TelemetrySynth(AdapterConfig()), TelemetrySensorAdapter(config)
    s = physical_stream(n=2)[-1]
    grid = np.arange(64, dtype=np.float32).reshape(8, 8)/64.0*.9+.05
    frame = s['frame'].__class__(s['frame'].sequence, s['frame'].timestamp_s, s['frame'].flow,
                                 s['frame'].tof.__class__(s['frame'].tof.sample_id, s['frame'].tof.timestamp_s, tuple(grid.ravel())),
                                 s['frame'].altitude, s['frame'].attitude)
    adapter.ingest(P.decode_telemetry(synth.build(seq=1, now_s=s['t'], frame=frame, omega_pqr=(0, 0, 0), yaw_rad=0.)), s['t']+PI_OFFSET_S)
    got = np.array(adapter.measurements['tof'].value).reshape(8, 8)
    want = grid.T if transpose else grid
    want = want[::-1] if flip_rows else want
    want = want[:, ::-1] if flip_cols else want
    assert np.abs(got-want).max() <= 0.5/3500+1e-6
    if not (flip_rows or flip_cols or transpose):
        assert got[0, 0] == pytest.approx(grid[0, 0], abs=2e-4)   # row 0 = top, col 0 = left, row-major like zonal_tof.py


def test_altitude_height_source_rebuilds_the_same_range_without_a_second_cosine():
    stream = physical_stream(n=40)
    slant, _ = run_through_packets(stream, AdapterConfig(altitude_source='slant'))
    height, _ = run_through_packets(stream, AdapterConfig(altitude_source='height'))
    for (_, a, _), (_, b, _) in zip(slant[3:], height[3:]):
        assert a.altitude.value[0] == pytest.approx(b.altitude.value[0], abs=2e-3)   # 1 mm slant + 1 mm height rounding
    # feeding alt_height_mm as the "range" would double-count cos(roll)cos(pitch) in AltitudeHold: show the size
    tilted = 0.12
    assert 1.0*math.cos(tilted)**2 < 1.0*math.cos(tilted)-1e-3


def test_adapter_output_is_accepted_by_the_real_sensor_tracker_with_correct_identities():
    results, _ = run_through_packets(physical_stream(n=400, seed=21), jitter=0.002)
    tracker = SensorTracker(SensorBudgets())
    states = {'flow': set(), 'tof': set(), 'altitude': set(), 'attitude': set()}
    resolved = 0
    for s, snap, report in results:
        if snap is None: continue
        now = snap.timestamp_s+0.003
        tracker.resolve(snap, now_s=now)
        for name, info in tracker.last_report.items(): states[name].add(info['state'])
        resolved += 1
    assert resolved > 380
    assert states['tof'] == {'new', 'held'} and states['flow'] == {'new'}   # tof 15 Hz holds, flow 50 Hz is always new


def test_sequence_and_restart_handling():
    config = AdapterConfig()
    synth, adapter = TelemetrySynth(config), TelemetrySensorAdapter(config)
    s = physical_stream(n=3)[-1]
    def pkt(seq, t):
        return P.decode_telemetry(synth.build(seq=seq, now_s=t, frame=s['frame'], omega_pqr=(0, 0, 0), yaw_rad=0.))
    assert adapter.ingest(pkt(100, 5.0), 50.0).accepted
    assert adapter.ingest(pkt(100, 5.02), 50.02).reason == 'duplicate_seq'
    assert adapter.ingest(pkt(105, 5.1), 50.1).accepted
    assert adapter.ingest(pkt(103, 5.08), 50.12).reason == 'reordered_seq'
    restarted = adapter.ingest(pkt(2, 0.5), 51.0)      # ESP rebooted: sequence and micros restart
    assert restarted.accepted and restarted.restart
    assert adapter.seq == 2


def test_clock_mapper_uses_minimum_delay_and_survives_micros_wrap():
    mapper = ClockMapper(window_s=2.0)
    rng = np.random.default_rng(1)
    base_us = 2**32-5_000_000                              # wraps after 5 s of ESP time
    for k in range(600):
        esp_raw = (base_us+k*20_000) & 0xFFFFFFFF
        arrival = 100.0+k*0.02+0.003+float(rng.uniform(0, 0.004))
        unwrapped = mapper.observe(esp_raw, arrival)
        assert mapper.to_pi_s(unwrapped) <= arrival+1e-12     # a mapped time is never later than its arrival
    # recovered offset = true offset + smallest delay seen (3 ms .. 3.x ms) within the window
    true_offset = 100.0-(base_us*1e-6)
    assert mapper.offset_s-true_offset == pytest.approx(0.003, abs=0.0006)
    assert mapper._wraps == 1


def test_snapshot_report_exposes_ages_and_seq():
    results, adapter = run_through_packets(physical_stream(n=10))
    _, snap, report = results[-1]
    assert set(report['ages_s']) == {'flow', 'tof', 'altitude', 'attitude'}
    assert report['seq'] == snap.sequence == 1009
    assert all(0 <= a <= 0.1 for a in report['ages_s'].values())
