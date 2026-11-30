"""Session journal: a demo-format recording (chong-fly-demo-v1) plus a raw packet log.

The demo recording lets the existing viewer/analysis tools open a real or mock-ESP
session. It carries NO ground truth: position/velocity are dead-reckoned from the
Pi's own flow x height x yaw and are labelled as such in the manifest. The raw log
keeps the exact datagrams with their arrival time on the Pi monotonic clock so the
session can be reprocessed bit-for-bit (`reprocess_raw_log`).

Raw log layout (little endian): 8-byte magic b'CFRAW001', then records
`<dBH` = arrival_s (float64), direction (0 rx, 1 tx), length (uint16) followed by the datagram.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
import struct
import time

from demo.recording import SCHEMA, plain, save_recording, validate_recording
from . import protocol as P
from .channels import aetr_to_trpy

RAW_MAGIC = b'CFRAW001'
RAW_RECORD = struct.Struct('<dBH')
DIRECTIONS = {'rx': 0, 'tx': 1}
ORIGIN_MARGIN_S = 0.25


def read_raw_log(path):
    data = Path(path).read_bytes()
    if data[:8] != RAW_MAGIC: raise ValueError('Not a CFRAW001 log')
    position, out = 8, []
    while position < len(data):
        if position+RAW_RECORD.size > len(data): raise ValueError('Truncated raw log record header')
        t, direction, length = RAW_RECORD.unpack_from(data, position)
        position += RAW_RECORD.size
        if position+length > len(data): raise ValueError('Truncated raw log payload')
        out.append((t, 'rx' if direction == 0 else 'tx', data[position:position+length]))
        position += length
    return out


def reprocess_raw_log(path, core):
    """Feed the logged rx datagrams to `core` at their recorded arrival times. Returns all outgoing datagrams."""
    out = []
    for t, direction, data in read_raw_log(path):
        if direction == 'rx': out.extend(core.on_datagram(data, t))
    return out


class SessionJournal:
    def __init__(self, directory, *, manifest_extra=None, raw=True, stem='session'):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.stem = stem
        self.frames, self.events, self.origin = [], [], None
        self.manifest_extra = manifest_extra or {}
        self._raw = None
        self.wall_start = time.time()
        if raw:
            self._raw = (self.directory/(stem+'.cfraw')).open('xb')
            self._raw.write(RAW_MAGIC)
        self._position = [0.0, 0.0]
        self._last_time = None
        self._first_height = None
        self._pending_events = []

    # --------------------------------------------------------------------------- raw / events
    def raw(self, direction, t, data):
        if self._raw is None: return
        self._raw.write(RAW_RECORD.pack(float(t), DIRECTIONS[direction], len(data))+bytes(data))

    def event(self, kind, **fields):
        row = dict(time_s=None if self.origin is None else self._last_time or 0.0, kind=kind, **fields)
        self.events.append(row); self._pending_events.append(row)

    # --------------------------------------------------------------------------- frames
    def _dead_reckon(self, t, sensors, packet):
        height = packet.alt_height_mm*1e-3
        yaw = -math.radians(packet.yaw_deg)            # MSP yaw is CW from the top; FLU yaw is CCW
        fx, fy = sensors['flow']['value'] if sensors else (0.0, 0.0)
        body = (fx*4.0*height, fy*4.0*height)          # inverse of the simulator's v/h/4 normalisation
        world = (body[0]*math.cos(yaw)-body[1]*math.sin(yaw), body[0]*math.sin(yaw)+body[1]*math.cos(yaw))
        if self._last_time is not None:
            dt = max(0.0, t-self._last_time)
            self._position[0] += world[0]*dt; self._position[1] += world[1]*dt
        return [self._position[0], self._position[1], height], [world[0], world[1], packet.alt_vz_mms*1e-3], body, yaw

    def tick(self, record, core):
        packet = record.packet
        if self.origin is None: self.origin = record.arrival_s-ORIGIN_MARGIN_S
        t = record.now_s-self.origin
        if self._last_time is not None and t <= self._last_time: t = self._last_time+1e-6
        sensors, min_tof, flow_xy = None, None, None
        if record.snapshot is not None:
            sensors = {}
            report = core.system.bridge.sensor_tracker.last_report if core.system.bridge.sensor_tracker else {}
            for name in ('flow', 'tof', 'altitude', 'attitude'):
                m = getattr(record.snapshot, name)
                sensors[name] = dict(sample_id=m.sample_id, timestamp_s=max(0.0, m.timestamp_s-self.origin),
                                     value=list(m.value), valid=bool(m.valid), age_s=max(0.0, record.now_s-m.timestamp_s),
                                     state=report.get(name, {}).get('state', 'held'))
            min_tof = min(sensors['tof']['value'])*core.adapter.config.tof_range_m
            flow_xy = sensors['flow']['value']
        position, velocity, body_velocity, yaw = self._dead_reckon(t, sensors, packet)
        if self._first_height is None: self._first_height = position[2]
        trace = record.result['trace'].to_dict() if record.result is not None else dict(
            session_id=core.session_id, sequence=record.seq, tick_time_s=t, authority='NONE', reason=record.status,
            network_pwm=None, coordinated_pwm=None, supervised_pwm=None, issued_pwm=None, accepted_pwm=None,
            coordinator_reasons=[], behavior_state=None)
        if record.result is not None:
            trace['tick_time_s'] = t
            for key in ('sensor_time_s', 'receiver_time_s'):
                if trace.get(key) is not None: trace[key] = trace[key]-self.origin
        auto = packet.active_mode == P.FlightMode.M5_AUTO
        plant = None
        try:
            plant = [float(v) for v in aetr_to_trpy(packet.crsf_ch[:4])]
            if not all(1000 <= v <= 2000 for v in plant): plant = None
        except ValueError:
            plant = None
        row = dict(time_s=t, position_m=position,
                   attitude_rad=[math.radians(packet.roll_deg_x10*0.1), math.radians(packet.pitch_deg_x10*0.1), yaw],
                   velocity_mps=velocity, body_velocity_mps=list(body_velocity),
                   angular_velocity_rad_s=[v*math.radians(core.adapter.config.gyro_deg_s_per_lsb) for v in packet.gyro_raw],
                   clearance_m=min_tof, collision=None, sensors=sensors, min_tof_m=min_tof, flow_xy=flow_xy,
                   request=record.request, authority='AUTO' if auto else 'MANUAL',
                   model_mode=core.system.bridge.state, reason=(record.result['reason'] if record.result else record.status),
                   admission=[], manual_pwm=None if record.manual_pwm is None else list(record.manual_pwm),
                   plant_input_pwm=plant, plant_source='auto' if auto else 'manual', trace=trace,
                   receiver=dict(source='esp32_telemetry', active_mode=int(packet.active_mode), prev_mode=int(packet.prev_mode),
                                 mode_reason=int(packet.mode_reason), tripped=bool(not auto and record.request == 'AUTO')),
                   stop_requested=False, esp=dict(seq=packet.seq, status_flags=packet.status_flags,
                                                  telemetry_arrival_s=record.arrival_s-self.origin,
                                                  tick_status=record.status, notes=list(record.notes),
                                                  compute_ms=record.compute_s*1e3, latency_ms=record.latency_s*1e3),
                   events=list(self._pending_events))
        self._pending_events = []
        self.frames.append(plain(row))
        self._last_time = t

    # --------------------------------------------------------------------------- output
    def recording(self, core, *, extra_limitations=()):
        if not self.frames: raise ValueError('No frames recorded')
        rates = [f['angular_velocity_rad_s'][2] for f in self.frames]
        try:
            from simulation.metrics import measure_yaw_bursts
            bursts = plain(measure_yaw_bursts(rates, dt=.02))
        except Exception:  # analysis helper only; a journal must not fail on it
            bursts = []
        from demo.body import visual_contract
        manifest = dict(
            kind='esp32_flight_session', backend='esp32_flight', session_id=core.session_id,
            mode=core.config.mode, controller_mode=core.config.profile, wall_clock_start_unix_s=self.wall_start,
            geometry=dict(boxes=[], cylinders=[], collision_radius_m=.1, drone_visual=visual_contract(.1)),
            start=dict(position_m=self.frames[0]['position_m'], yaw_rad=self.frames[0]['attitude_rad'][2]),
            target_height_m=core.system.runtime.altitude.config.target_height_m,
            control_dt_s=.02, sensor_profile='esp32_flight_telemetry_v1',
            units=dict(position='m (dead-reckoned)', attitude='rad', velocity='m/s (dead-reckoned)', pwm='us',
                       tof='normalized distance / 3.5 m', flow='normalized'),
            position_source='dead-reckoned: flow x altitude x MSP yaw, integrated per tick; NOT ground truth, drifts',
            plant_input_source='telemetry crsf_ch (AETR) reordered to TRPY: what the ESP sent to the FC',
            tof_orientation='as simulator: rows top to bottom, columns left (+body Y) to right; real mounting UNCONFIRMED',
            adapter=core.adapter.config.to_dict(), system=core.system.manifest,
            limitations=['Hardware/mock-ESP session: no ground-truth pose, collisions or clearance.',
                         'clearance_m is the minimum ToF distance, not a collision gap.',
                         'Not re-simulable: demo --verify-recording does not apply.', *extra_limitations],
            **deepcopy(self.manifest_extra))
        data = dict(schema=SCHEMA, manifest=plain(manifest), frames=self.frames, events=self.events, input_schedule=[],
                    end_time_s=self.frames[-1]['time_s'], yaw_bursts=bursts)
        return data

    def close(self, core, *, gzip_output=True):
        if self._raw is not None:
            self._raw.close(); self._raw = None
        data = self.recording(core)
        validate_recording(data)
        path = self.directory/(self.stem+('.json.gz' if gzip_output else '.json'))
        save_recording(data, path)
        (self.directory/(self.stem+'.stats.json')).write_text(
            json.dumps(core.stats.summary(), indent=2), encoding='utf-8')
        return path
