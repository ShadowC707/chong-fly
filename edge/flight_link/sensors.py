"""Telemetry 0xCF52 -> SensorSnapshot (multi_rate_v1), in the simulator's units and normalisation.

Targets (edge/sensors.py contract, simulation/sensor_schedule.py producer):
  flow      (2,)   clip(derotated_translational_rate / 4.0 rad/s, -1, 1)     pmw3901_emulator.py, derotate_with_gyro=True
  tof       (64,)  clip(distance_mm / 3500, 0, 1), row-major, row 0 = top, column 0 = left (+body Y)
  altitude  (3,)   (slant range m, roll rad, pitch rad)   AltitudeHold applies cos(roll)cos(pitch) itself
  attitude  (2,)   (roll rad, pitch rad)                   FLU: +roll right, +pitch nose down

Everything marked UNCONFIRMED below has never been measured on the bench; the
flags live in `AdapterConfig.unconfirmed` so the journal and the report carry them.

Filtered flow_vx_mms/flow_vy_mms are deliberately NOT used: the firmware's
count deadband, innovation deadband and 0.025 normalised deadband erase the
0.01-0.06 range the coordinator works in. Rates are rebuilt here from the raw
PMW3901 counts and the raw gyro.
"""
from dataclasses import asdict, dataclass, field
import math

import numpy as np

from edge.sensors import Measurement, SensorBudgets, SensorSnapshot
from . import protocol as P
from .clock import ClockMapper

AGE_UNKNOWN = 0xFFFF  # firmware: ts == 0 (never sampled) or clock behind -> 65535


@dataclass(frozen=True)
class AdapterConfig:
    # ToF
    tof_range_m: float = 3.5
    tof_flip_rows: bool = False       # UNCONFIRMED orientation of the VL53L5CX matrix on the frame
    tof_flip_cols: bool = False       # UNCONFIRMED
    tof_transpose: bool = False       # UNCONFIRMED
    # Optical flow
    rad_per_pixel: float = 0.0021     # firmware constant, not bench-calibrated
    flow_max_rate_rads: float = 4.0   # simulator flow_max_rate_rads
    flow_signs: tuple = (1.0, 1.0)    # UNCONFIRMED: +1 means counts positive for +forward / +left motion
    flow_max_counts: int = 120        # firmware spike clamp (max_raw_delta)
    flow_nominal_period_s: float = 0.020   # used only when the real interval cannot be measured
    flow_min_new_gap_s: float = 0.010      # capture time must advance this much to count as a NEW sample
    flow_max_gap_s: float = 0.030          # longer measured gaps mean a skipped sample: counts cover the nominal period
    flow_average_samples: int = 1          # 1 = raw per-sample rate (default); >1 = boxcar of the last N samples
    flow_invalid_policy: str = 'refuse'    # 'refuse' (no snapshot) | 'zero' (hold zero flow)
    derotate: bool = True
    gyro_deg_s_per_lsb: float = 2000.0/32768.0   # SITL-confirmed (docs/SITL_BRINGUP_UK.md), NOT confirmed on the G473
    gyro_signs: tuple = (1.0, 1.0)    # (p roll-rate sign, q pitch-rate sign) into FLU. UNCONFIRMED
    # Altitude / attitude
    altitude_source: str = 'slant'    # 'slant' = alt_slant_mm (correct input); 'height' rebuilds range from alt_height_mm
    emitter_below_center_m: float = 0.018
    attitude_min_new_gap_s: float = 0.010
    # Time
    clock_window_s: float = 5.0
    assumed_min_delay_s: float = 0.0  # UNMEASURED one-way minimum delay; sensor ages are underestimated by it
    freshness_margin_s: float = 0.0   # extra margin subtracted from each channel budget when deciding to tick
    budgets: SensorBudgets = field(default_factory=SensorBudgets)

    unconfirmed = ('tof orientation (flip/transpose)', 'flow axis signs and rad_per_pixel',
                   'gyro axis signs and scale on the G473 (scale only confirmed in SITL)',
                   'one-way transport delay floor (assumed_min_delay_s)',
                   'flow derotation uses the gyro sample of the telemetry frame, not the flow interval')

    def __post_init__(self):
        if self.altitude_source not in ('slant', 'height') or self.flow_invalid_policy not in ('refuse', 'zero'):
            raise ValueError('Unknown adapter option')
        if self.flow_average_samples < 1 or self.flow_nominal_period_s <= 0 or self.rad_per_pixel <= 0:
            raise ValueError('Invalid flow settings')

    def to_dict(self):
        d = asdict(self)
        d['unconfirmed'] = list(self.unconfirmed)
        return d


class _Counter:
    """uint16 sample counter -> monotone int; large backward steps are stale/reordered frames."""
    def __init__(self):
        self.last = None

    def update(self, raw):
        if self.last is None:
            self.last = raw; self.base = raw
            return raw, True
        delta = (raw-self.last) & 0xFFFF
        if delta == 0: return self.last, False
        if delta > 0x8000: return None, False
        self.last += delta
        return self.last, True


@dataclass
class Ingest:
    accepted: bool
    reason: str = ''
    restart: bool = False
    seq: int = -1
    telemetry_time_s: float | None = None
    new_samples: tuple = ()


class TelemetrySensorAdapter:
    def __init__(self, config=None):
        self.config = config or AdapterConfig()
        self.reset()

    def reset(self):
        self.clock = ClockMapper(window_s=self.config.clock_window_s, assumed_min_delay_s=self.config.assumed_min_delay_s)
        self.seq = None
        self.telemetry_time_s = None
        self.measurements = {}      # name -> Measurement (zero-order hold)
        self.channel_valid = {}     # name -> (valid, reason)
        self._tof_id, self._alt_id = _Counter(), _Counter()
        self._tof_serial = self._alt_serial = self._flow_serial = self._att_serial = 0
        self._flow_capture = self._att_capture = self._last_capture = None
        self._flow_window = []
        self.last_packet = None
        self.flow_diag = {}

    # -------- ingest ---------------------------------------------------------------------------
    def ingest(self, packet, arrival_s):
        restart = False
        if self.seq is not None:
            ahead = (packet.seq-self.seq) & 0xFFFFFFFF
            if ahead == 0: return Ingest(False, 'duplicate_seq', seq=packet.seq)
            if ahead > 0x80000000:
                behind = 0x100000000-ahead
                ts_back_us = (self.clock._last_raw-packet.esp_ts_us) & 0xFFFFFFFF
                # a reordered datagram is a few frames and well under a second older; a reboot restarts micros()
                if behind < 1000 and not 500_000 < ts_back_us < 0x80000000:
                    return Ingest(False, 'reordered_seq', seq=packet.seq)
                self.reset(); restart = True  # ESP rebooted: sequence and micros() restarted
        unwrapped = self.clock.observe(packet.esp_ts_us, arrival_s)
        t_telem = self.clock.to_pi_s(unwrapped)
        if self.telemetry_time_s is not None and t_telem <= self.telemetry_time_s:
            t_telem = self.telemetry_time_s+1e-6  # offset estimator stepped back; keep time strictly monotone
        self.seq, self.telemetry_time_s, self.last_packet = packet.seq, t_telem, packet
        new = []
        self._attitude(packet, t_telem, new)
        self._altitude(packet, t_telem, new)
        self._flow(packet, t_telem, new)
        self._tof(packet, t_telem, new)
        return Ingest(True, seq=packet.seq, telemetry_time_s=t_telem, new_samples=tuple(new), restart=restart)

    def _capture(self, t_telem, age_ms, previous):
        capture = t_telem-age_ms*1e-3
        if previous is not None and capture <= previous:
            capture = previous  # caller decides whether this is a new sample
        return capture

    def _attitude(self, p, t_telem, new):
        c = self.config
        if p.msp_att_age_ms == AGE_UNKNOWN:
            self.channel_valid['attitude'] = (False, 'attitude_never_sampled'); return
        roll, pitch = math.radians(p.roll_deg_x10*0.1), math.radians(p.pitch_deg_x10*0.1)
        if abs(roll) >= math.pi/2 or abs(pitch) >= math.pi/2:
            self.channel_valid['attitude'] = (False, 'attitude_out_of_range'); return
        capture = self._capture(t_telem, p.msp_att_age_ms, self._att_capture)
        if self._att_capture is None or capture-self._att_capture >= c.attitude_min_new_gap_s:
            self._att_capture = capture
            self.measurements['attitude'] = Measurement(self._att_serial, capture, (roll, pitch))
            self._att_serial += 1
            new.append('attitude')
        self.channel_valid['attitude'] = (True, '')

    def _altitude(self, p, t_telem, new):
        c = self.config
        ok = bool(p.status_flags & P.STATUS_ALT_VALID) and p.alt_age_ms != AGE_UNKNOWN and p.alt_slant_mm > 0
        if not ok:
            self.channel_valid['altitude'] = (False, 'altitude_invalid'); return
        self.channel_valid['altitude'] = (True, '')
        sample_id, is_new = self._alt_id.update(p.alt_sample_id)
        if not is_new or sample_id is None: return
        roll, pitch = math.radians(p.roll_deg_x10*0.1), math.radians(p.pitch_deg_x10*0.1)  # CURRENT angles, see module doc
        if c.altitude_source == 'slant':
            range_m = p.alt_slant_mm*1e-3
        else:
            range_m = p.alt_height_mm*1e-3/max(math.cos(roll)*math.cos(pitch), 1e-3)-c.emitter_below_center_m
        previous = self.measurements.get('altitude')
        capture = self._capture(t_telem, p.alt_age_ms, None if previous is None else previous.timestamp_s)
        if previous is not None and capture <= previous.timestamp_s: capture = previous.timestamp_s+1e-6
        self.measurements['altitude'] = Measurement(sample_id, min(capture, t_telem), (range_m, roll, pitch))
        new.append('altitude')

    def _flow(self, p, t_telem, new):
        c = self.config
        ok = bool(p.status_flags & P.STATUS_FLOW_VALID) and p.flow_age_ms != AGE_UNKNOWN
        if not ok and c.flow_invalid_policy == 'refuse':
            self.channel_valid['flow'] = (False, 'flow_invalid'); return
        self.channel_valid['flow'] = (True, '')
        # policy 'zero': an invalid flow sample (low SQUAL / floor closer than 6 cm) is replaced by zero counts.
        capture = t_telem-(p.flow_age_ms*1e-3 if p.flow_age_ms != AGE_UNKNOWN else 0.0)
        # No sample id in the packet: a NEW sample is inferred when the reconstructed capture time advanced
        # by more than flow_min_new_gap_s. Limits: age is floored to 1 ms; two samples closer than the
        # threshold would merge; a skipped sample is only visible as a long gap (handled below).
        if self._flow_capture is not None and capture-self._flow_capture < c.flow_min_new_gap_s:
            return
        gap = None if self._flow_capture is None else capture-self._flow_capture
        if gap is None or gap > c.flow_max_gap_s:
            dt, dt_source = c.flow_nominal_period_s, ('first' if gap is None else 'nominal_after_gap')
        else:
            dt, dt_source = gap, 'measured'
        dx = max(-c.flow_max_counts, min(c.flow_max_counts, p.flow_dx)) if ok else 0
        dy = max(-c.flow_max_counts, min(c.flow_max_counts, p.flow_dy)) if ok else 0
        rate_x = c.flow_signs[0]*dx*c.rad_per_pixel/dt
        rate_y = c.flow_signs[1]*dy*c.rad_per_pixel/dt
        if c.derotate:
            k = math.radians(c.gyro_deg_s_per_lsb)
            p_rate, q_rate = c.gyro_signs[0]*p.gyro_raw[0]*k, c.gyro_signs[1]*p.gyro_raw[1]*k
            rate_x += q_rate          # pmw3901_emulator.py: raw = translation - q  (x)
            rate_y -= p_rate          #                      raw = translation + p  (y)
        value = np.clip(np.array([rate_x, rate_y])/c.flow_max_rate_rads, -1.0, 1.0)
        self._flow_window.append(value); del self._flow_window[:-c.flow_average_samples]
        value = np.mean(self._flow_window, axis=0)
        self._flow_capture = capture
        self.measurements['flow'] = Measurement(self._flow_serial, capture, (float(value[0]), float(value[1])))
        self._flow_serial += 1
        self.flow_diag = dict(dt_s=dt, dt_source=dt_source, counts=(dx, dy))
        new.append('flow')

    def _tof(self, p, t_telem, new):
        c = self.config
        ok = bool(p.status_flags & P.STATUS_TOF_VALID) and p.tof_age_ms != AGE_UNKNOWN
        self.channel_valid['tof'] = (ok, '' if ok else 'tof_invalid')
        if not ok: return
        sample_id, is_new = self._tof_id.update(p.tof_sample_id)
        if not is_new or sample_id is None: return
        grid = np.clip(np.asarray(p.tof_dist_mm, dtype=float)/(c.tof_range_m*1000.0), 0.0, 1.0).reshape(8, 8)
        if c.tof_transpose: grid = grid.T
        if c.tof_flip_rows: grid = grid[::-1]
        if c.tof_flip_cols: grid = grid[:, ::-1]
        previous = self.measurements.get('tof')
        capture = self._capture(t_telem, p.tof_age_ms, None if previous is None else previous.timestamp_s)
        if previous is not None and capture <= previous.timestamp_s: capture = previous.timestamp_s+1e-6
        self.measurements['tof'] = Measurement(sample_id, min(capture, t_telem), tuple(float(x) for x in grid.ravel()))
        new.append('tof')

    # -------- snapshot -------------------------------------------------------------------------
    def snapshot(self, now_s):
        """Assemble the held-measurement snapshot for a tick at `now_s`.

        Returns (SensorSnapshot or None, report). A snapshot is refused (never repaired) when a channel is
        missing, flagged invalid by the firmware, or older than its SensorBudgets entry: the pinned bridge
        turns any such measurement into a latched FAULT, so the runner must not feed it.
        """
        c = self.config
        report = dict(seq=self.seq, telemetry_time_s=self.telemetry_time_s, ages_s={}, reason=None)
        if self.seq is None:
            report['reason'] = 'no_telemetry'; return None, report
        for name in ('flow', 'tof', 'altitude', 'attitude'):
            valid, why = self.channel_valid.get(name, (False, name+'_missing'))
            if not valid:
                report['reason'] = why or name+'_invalid'; return None, report
            m = self.measurements.get(name)
            if m is None:
                report['reason'] = name+'_missing'; return None, report
            age = now_s-m.timestamp_s
            report['ages_s'][name] = age
            budget = getattr(c.budgets, name+'_max_age_s')-c.freshness_margin_s
            if age > budget or age < -1e-8:
                report['reason'] = f'stale_{name}'; return None, report
        m = self.measurements
        snapshot = SensorSnapshot(self.seq, self.telemetry_time_s, m['flow'], m['tof'], m['altitude'], m['attitude'])
        return snapshot, report
