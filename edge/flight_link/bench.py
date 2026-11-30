"""Time budget of one Pi step: telemetry datagram in -> setpoint datagram ready.

    python -m edge.flight_link.bench --steps 3000 --out output/flight_link_bench_<host>.json

Runs the same code as the runner on a static synthetic scene (clear room, hover), in AUTO so the setpoint is
encoded too, and reports p50/p95/p99/max for the whole step and for the pinned system tick alone. It measures THIS
machine; run the identical command on the Raspberry Pi 4B for the real budget (the 20 ms control period and the
40 ms lease are the limits). Socket I/O is not included: see `arrival_to_sendto` in the runner summary.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import time

for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')   # same single-thread setting as edge/benchmark.py

import numpy as np

from .core import CoreConfig, FlightLinkCore
from .mock_esp import MockEsp, TelemetrySynth
from simulation.altitude_control import AltitudeSample
from simulation.sensor_schedule import SampleSchedule


def percentiles(values_s):
    a = np.asarray(values_s)*1e3
    return dict(n=int(a.size), mean_ms=float(a.mean()), p50_ms=float(np.percentile(a, 50)), p95_ms=float(np.percentile(a, 95)),
                p99_ms=float(np.percentile(a, 99)), max_ms=float(a.max()), over_20ms=int((a > 20).sum()))


def run(steps, profile, warmup=200):
    core = FlightLinkCore(CoreConfig(mode='AUTO', profile=profile))
    esp, synth, schedule = MockEsp(), TelemetrySynth(), SampleSchedule('multi')
    rng = np.random.default_rng(0)
    thr, total, tick, sends = 1213., [], [], 0
    for k in range(steps+warmup):
        t = k*0.02
        frame = schedule.frame(k, rng.normal(0, .004, 2).astype(np.float32), np.clip(rng.normal(.8, .02, 64), .3, 1.).astype(np.float32),
                               AltitudeSample(0.982, 0., 0., t, True))
        rpy = esp.step(t)
        mode, previous, reason = esp.telemetry_modes()
        esp.telem_seq += 1
        data = synth.build(seq=esp.telem_seq, now_s=t, frame=frame, omega_pqr=(0, 0, 0), yaw_rad=0., active_mode=mode,
                           prev_mode=previous, mode_reason=reason, crsf_aetr=(rpy[0], rpy[1], thr, rpy[2]))
        started = time.perf_counter()
        out = core.on_datagram(data, t+1000.0)
        elapsed = time.perf_counter()-started
        record = core.records[-1]
        if record.result is not None and record.result['preview_pwm'] is not None:
            thr = float(np.clip(record.result['preview_pwm'][0], 1100, 1400))
        for o in out: esp.receive(o.data, t+0.005)
        if k >= warmup and record.status == 'ticked':
            total.append(elapsed); tick.append(record.compute_s); sends += bool(out)
    return dict(whole_step=percentiles(total), system_tick=percentiles(tick), setpoints_encoded=sends,
                counters=core.stats.counters)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--profile', default='phased_failed_exit')
    p.add_argument('--out', type=Path, default=None)
    args = p.parse_args()
    result = dict(version='flight-link-bench-v1', host=dict(platform=platform.platform(), machine=platform.machine(),
                  processor=platform.processor(), python=platform.python_version(), numpy=np.__version__),
                  profile=args.profile, **run(args.steps, args.profile),
                  notes=['Measures this machine only; no Raspberry Pi claim until the same command is run on the Pi.',
                         'Whole step = decode + clock + adapter + snapshot + pinned system tick + setpoint encode; no socket I/O.',
                         'Budgets: control period 20 ms; lease TTL 40 ms; firmware accepts a lease only while the echoed seq is <= 2 frames old.'])
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text+'\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
