"""Helpers for the flight-link equivalence tests (not a test module)."""
import hashlib
import json

from demo.runner import DemoRunner

STAGES = ('network_pwm', 'coordinated_pwm', 'supervised_pwm', 'issued_pwm')

SCENARIOS = {
    'obstacle_left': dict(scene='obstacle_left', seed=20261021, start=(-.7, 0., 1.), seconds=8.),
    'room_20261025': dict(scene='random_room', seed=20261025, start=(-.7, 0., 1.), seconds=8.,
                          scene_options=dict(obstacle_density_pct=20, layout_style='clustered')),
}


def capture_standalone(name, profile='phased_failed_exit', *, auto_at_s=0.):
    """Fly the Standalone demo; return every `system.tick` call (inputs) with its stage outputs."""
    spec = SCENARIOS[name]
    runner = DemoRunner(controller_mode=profile, scene=spec['scene'], seed=spec['seed'], start=spec['start'],
                        scene_options=spec.get('scene_options'), run_id='equivalence', collision_radius_m=.1,
                        max_duration_s=60, contact_model='expanded-primitives-v1')
    ticks, original = [], runner.system.tick

    def spy(frame, **kwargs):
        result = original(frame, **kwargs)
        ticks.append(dict(frame=frame, kwargs=dict(kwargs), result=result))
        return result

    runner.system.tick = spy
    try:
        runner.resume()
        for step in range(round(spec['seconds']/.004)):
            if step == round(auto_at_s/.004): runner.event(dict(type='mode', mode='AUTO'))
            runner.advance()
            if runner.terminal: break
        return ticks, runner.seed
    finally:
        runner.close()


def stages(result):
    trace = result['trace']
    return tuple(getattr(trace, s) for s in STAGES)


def fingerprint(ticks):
    """sha256 over the exact float stage values of every tick plus the issued lease TTL and reason."""
    payload = [[list(s) if s is not None else None for s in stages(t['result'])]
               +[t['result']['reason'], None if t['result']['lease'] is None else t['result']['lease'].ttl_s] for t in ticks]
    return hashlib.sha256(json.dumps(payload, separators=(',', ':')).encode()).hexdigest()


def replay(system, ticks):
    """Feed recorded tick inputs through `system`; return the list of results."""
    return [system.tick(t['frame'], **t['kwargs']) for t in ticks]


# ----------------------------------------------------------------------------- Pi core against a mock ESP
import numpy as np

from edge.flight_link.mock_esp import MockEsp, TelemetrySynth
from simulation.altitude_control import AltitudeSample
from simulation.sensor_schedule import SampleSchedule

PI_OFFSET_S = 1000.0


class Bench:
    """Static clear-room hover: a Pi core, a mock ESP, and 20 ms ticks with optional loss/delay per frame."""

    def __init__(self, core, esp=None, *, tof=1.0, delay_s=0.004):
        self.core, self.esp = core, esp or MockEsp()
        self.synth, self.schedule = TelemetrySynth(), SampleSchedule('multi')
        self.k, self.thr, self.tof, self.delay_s = 0, 1213., tof, delay_s
        self.log, self.sent = [], []

    @property
    def t(self): return self.k*0.02

    def step(self, *, drop=False, extra_delay_s=0.0, status_flags=None, mutate=None):
        t = self.t
        frame = self.schedule.frame(self.k, np.zeros(2, np.float32), np.full(64, self.tof, np.float32),
                                    AltitudeSample(0.982, 0., 0., t, True))
        rpy = self.esp.step(t)
        mode, previous, reason = self.esp.telemetry_modes()
        self.esp.telem_seq += 1
        kwargs = {} if status_flags is None else dict(status_flags=status_flags)
        data = self.synth.build(seq=self.esp.telem_seq, now_s=t, frame=frame, omega_pqr=(0, 0, 0), yaw_rad=0., active_mode=mode,
                                prev_mode=previous, mode_reason=reason, crsf_aetr=(rpy[0], rpy[1], self.thr, rpy[2]), **kwargs)
        if mutate is not None: data = mutate(data)
        outs = []
        if not drop:
            arrival = t+PI_OFFSET_S+self.delay_s+extra_delay_s
            outs = self.core.on_datagram(data, arrival)
            record = self.core.records[-1]
            if record.result is not None and record.result['preview_pwm'] is not None:
                self.thr = float(np.clip(record.result['preview_pwm'][0], 1100, 1400))
            for o in outs:
                self.sent.append((t, o))
                self.esp.receive(o.data, t+self.delay_s+extra_delay_s+0.002)
        self.log.append((t, mode, outs))
        self.k += 1
        return outs

    def run(self, seconds, **kwargs):
        for _ in range(round(seconds/0.02)): self.step(**kwargs)
        return self
