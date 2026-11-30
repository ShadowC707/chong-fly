"""F: closed loop on the host, Standalone physics behind a mock ESP, to size the "transport -> behaviour" gap.

Conditions per (scene, perturbation):
  direct   the Standalone demo exactly as the working set flies it (AUTO requested at t=0, no transport)
  packets  the same physics, but the Pi only sees quantised 0xCF52 bytes (mm, 0.1 deg, raw flow counts, ms ages)
           and answers with 0xCF53 bytes through the firmware-faithful lease gate; ideal link (no delay, no loss)
  link     packets + added round-trip delay 20..40 ms (uplink 10..20 + downlink 10..20, uniform) + 3.5 % loss per datagram

The mock ESP owns the throttle (the sim's AltitudeHold, as in M5: only roll/pitch/yaw come from the Pi) and, like
the firmware, falls back to M2 with centred sticks when no valid lease is present. Metrics come from the same
code as evaluate/reiteration_baseline.py. Not flight qualification; the sensors are the simulator's, quantised,
not a model of PMW3901/VL53L5CX noise.

    python -m evaluate.flight_link_closed_loop --out output/flight_link_closed_loop/run1 --workers 8
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from copy import deepcopy
import heapq
import json
import math
from pathlib import Path
import tempfile

import numpy as np

DT = .004
PI_OFFSET_S = 1000.0
SCENES = ('mvp_9d5431c1_native', 'mvp_9d5431c1_mirror', 'mvp_b0a9f212_native')
# (name, dx m, dy m, dyaw deg): initial-state perturbations around the working-set start
PERTURBATIONS = (('nominal', 0., 0., 0.), ('yaw+15', 0., 0., 15.), ('yaw-15', 0., 0., -15.),
                 ('y+0.15', 0., .15, 0.), ('y-0.15', 0., -.15, 0.))
LINK_PRESETS = dict(direct=None, packets=dict(up=(0., 0.), down=(0., 0.), loss=0.),
                    link=dict(up=(.010, .020), down=(.010, .020), loss=.035),
                    packets_avg4=dict(up=(0., 0.), down=(0., 0.), loss=0., adapter=dict(flow_average_samples=4)))


def perturbed(scenario, perturbation):
    name, dx, dy, dyaw = perturbation
    s = deepcopy(scenario)
    s['id'] = f"{scenario['id']}@{name}"
    s['scene']['start'][0] += dx
    s['scene']['start'][1] += dy
    s['scene']['yaw'] += math.radians(dyaw)
    return s


def scenario_by_id(scene_id):
    from evaluate.reiteration_baseline import scenario_list
    return next(s for s in scenario_list() if s['id'] == scene_id)


def summarize_run(rows, end_s, horizon, pause_reason, *, phase_counts, share, extra):
    from evaluate.compare_maneuver_repair import summarize
    m = summarize(rows, end_s)
    contacts = int(sum(r['collision'] is not None for r in rows))
    failed = phase_counts.get('FAILED', 0)
    total = sum(phase_counts.values())
    return dict(contacts=contacts, min_clearance_m=m['min_clearance_m'], network_share=share, failed_share=failed/total if total else None,
                failed_any=bool(failed), completed=bool(pause_reason == 'duration_limit' and abs(end_s-horizon) < 1e-6),
                pause_reason=pause_reason, duration_s=end_s, auto_s=m['auto_s'], distance_m=m['distance_m'],
                max_height_error_m=m['max_height_error_m'], phase_counts=dict(phase_counts), **extra)


def run_direct(scenario, workdir):
    from evaluate.reiteration_baseline import run_case
    m = run_case(workdir, 'phased_failed_exit', scenario)
    total = sum(m['phase_counts'].values())
    return dict(contacts=m['contacts'], min_clearance_m=m['min_clearance_m'], network_share=m['network_share'],
                failed_share=m['phase_counts'].get('FAILED', 0)/total, failed_any=bool(m['phase_counts'].get('FAILED', 0)),
                completed=m['completed'], pause_reason=m['pause_reason'], duration_s=m['duration_s'], auto_s=m['auto_s'],
                distance_m=m['distance_m'], max_height_error_m=m['max_height_error_m'], phase_counts=dict(m['phase_counts']),
                auto_uptime=m['auto_s']/m['duration_s'])


class Link:
    def __init__(self, preset, rng):
        self.preset, self.rng, self.dropped = preset, rng, 0

    def send(self, now, direction, queue, payload, order):
        p = self.preset
        if self.rng.random() < p['loss']:
            self.dropped += 1
            return
        lo, hi = p[direction]
        heapq.heappush(queue, (now+(self.rng.uniform(lo, hi) if hi > lo else lo), order, direction, payload))


def run_packets(scenario, preset, *, link_seed=1, workdir=None, journal=None, mode='AUTO'):
    from demo.contacts import step_with_contact
    from edge.flight_link import protocol as P
    from edge.flight_link.core import CoreConfig, FlightLinkCore
    from edge.flight_link.mock_esp import MockEsp, TelemetrySynth
    from edge.flight_link.sensors import AdapterConfig
    from edge.mvp_profile import build_mvp_system
    from evaluate.reiteration_baseline import build_runner
    from simulation.altitude_control import AltitudeHold, AltitudeSample, sample_from_observation
    from simulation.navigation_metrics import share_metrics

    horizon = scenario['horizon_s']
    seed = scenario['scene']['seed']
    with closing(build_runner('phased_failed_exit', scenario)) as r:
        env = r.env
        r.system = None  # the Standalone system is never ticked here; only the environment and sensor schedule are used
        adapter_config = AdapterConfig(**(preset or {}).get('adapter', {}))
        core = FlightLinkCore(CoreConfig(mode=mode), adapter_config=adapter_config, journal=journal,
                              system_factory=lambda sid: build_mvp_system(session_id=sid, seed=seed))
        altitude = AltitudeHold(core.system.runtime.altitude.config)
        esp, synth, schedule = MockEsp(), TelemetrySynth(adapter_config), r.schedule
        link = Link(preset, np.random.default_rng(link_seed)) if preset is not None else None
        events, order = [], 0
        rows, phase_counts = [], Counter()
        controls, accepted_seen = [], set()
        cmd_rpy, thr, esp_sample = (1500., 1500., 1500.), 1213., None
        tick_compute, step, terminal, pause_reason = [], 0, False, None
        last_reasons, obs = [], r.obs
        telemetry_sent = 0

        def pi_outputs(outs, when):
            nonlocal order
            for o in outs:
                order += 1
                link.send(when, 'down', events, o.data, order)

        def note_tick(record):
            if record.result is None or record.status not in ('ticked', 'gap_reset'): return
            decision = core.system.runtime.coordinator.last_decision
            phase_counts[decision.get('phased_phase') or 'none'] += 1
            nonlocal last_reasons
            last_reasons = list(record.result['trace'].coordinator_reasons)
            trace = record.result['trace']
            controls.append((record.seq, trace.network_pwm, trace.coordinated_pwm, trace.issued_pwm is not None))
            tick_compute.append(record.compute_s)

        while True:
            t = step*DT
            while events and events[0][0] <= t:
                when, _, direction, payload = heapq.heappop(events)
                if direction == 'up':
                    before = core.finished
                    outs = core.on_datagram(payload, when+PI_OFFSET_S)
                    if core.finished > before: note_tick(core.records[-1])
                    pi_outputs(outs, when)
                else:
                    esp.receive(payload, when)
            before = core.finished
            outs = core.poll(t+PI_OFFSET_S)
            if core.finished > before: note_tick(core.records[-1])
            pi_outputs(outs, t)
            if step % 5 == 0:
                sample = sample_from_observation(env.get_isaac_obs())
                frame = schedule.frame(step//5, obs[:2], obs[2:], sample)
                m = frame.altitude
                esp_sample = AltitudeSample(round(m.value[0]*1e3)/1e3, math.radians(round(math.degrees(m.value[1])*10)/10),
                                            math.radians(round(math.degrees(m.value[2])*10)/10), m.timestamp_s, m.valid)
                cmd_rpy = esp.step(t)
                mode_now, previous, reason = esp.telemetry_modes()
                esp.telem_seq += 1
                euler = env.physics.quaternion_to_euler(env.physics.quat)
                data = synth.build(seq=esp.telem_seq, now_s=t, frame=frame, omega_pqr=env.physics.omega, yaw_rad=float(euler[2]),
                                   active_mode=mode_now, prev_mode=previous, mode_reason=reason,
                                   crsf_aetr=(cmd_rpy[0], cmd_rpy[1], thr, cmd_rpy[2]))
                telemetry_sent += 1
                order += 1
                if link is None:
                    heapq.heappush(events, (t, order, 'up', data))
                else:
                    link.send(t, 'up', events, data, order)
            thr = float(altitude.update(esp_sample, now_s=t, allow_hold=True, integrate=True).throttle_pwm)
            applied = (thr, *cmd_rpy)
            kind, clearance = r.contact(env.physics.pos, env.physics.pos, env.room, env.boxes, env.cylinders, env.collision_radius_m)
            auto = esp.active_mode == P.FlightMode.M5_AUTO
            rows.append(dict(time_s=t, position_m=env.physics.pos.copy(), velocity_mps=env.physics.vel.copy(),
                             attitude_rad=env.physics.quaternion_to_euler(env.physics.quat), clearance_m=clearance, collision=kind,
                             plant_source='auto' if auto else 'manual', trace=dict(coordinator_reasons=last_reasons)))
            obs, _, done, info = step_with_contact(env, applied)
            step += 1
            if done:
                terminal = True
                pause_reason = 'collision' if info['crashed'] else 'invalid_physics'
                rows.append(dict(rows[-1], time_s=step*DT, position_m=env.physics.pos.copy(), velocity_mps=env.physics.vel.copy(),
                                 attitude_rad=env.physics.quaternion_to_euler(env.physics.quat), collision=info['collision_kind'],
                                 clearance_m=info['clearance_m'], plant_source='manual'))
                break
            if step >= round(horizon/DT):
                pause_reason = 'duration_limit'
                break
        end_s = step*DT
        auto_ticks = [c for c in controls if c[0] in esp.accepted]
        share = None
        if auto_ticks:
            try:
                share = share_metrics([c[1] for c in auto_ticks], [c[2] for c in auto_ticks], [True]*len(auto_ticks),
                                      [False]*len(auto_ticks))['network_share']
            except ValueError:
                share = None
        stats = core.stats.summary()
        extra = dict(auto_uptime=sum(x['plant_source'] == 'auto' for x in rows)/len(rows), telemetry_sent=telemetry_sent,
                     leases_accepted=len(auto_ticks), esp=dict(esp.counters), pi=stats['counters'],
                     tick_ms=stats['system_tick'], dropped=0 if link is None else link.dropped)
        if journal is not None: extra['journal'] = str(journal.close(core))
        return summarize_run(rows, end_s, horizon, pause_reason, phase_counts=phase_counts, share=share, extra=extra)


def sweep_preset(rtt_lo_ms, rtt_hi_ms, loss):
    """Round-trip delay split evenly between uplink and downlink; `loss` applies to each datagram."""
    half = (rtt_lo_ms/2e3, rtt_hi_ms/2e3)
    return dict(up=half, down=half, loss=loss)


def sweep_grid():
    """Isolates what breaks AUTO: constant delay (no jitter), jitter alone, loss alone, and combinations."""
    grid = {f'rtt{r}_loss{int(l*100)}': sweep_preset(r, r, l) for r in (0, 20, 40, 60) for l in (0., .02, .05)}
    grid['rtt20-40_loss0'] = sweep_preset(20, 40, 0.)
    return grid


def task(args):
    scene_id, perturbation, condition, out_dir, *custom = args
    scenario = perturbed(scenario_by_id(scene_id), perturbation)
    if condition == 'direct':
        with tempfile.TemporaryDirectory(dir=out_dir) as work:
            result = run_direct(scenario, Path(work))
    else:
        result = run_packets(scenario, custom[0] if custom else LINK_PRESETS[condition])
    return dict(scene=scene_id, perturbation=perturbation[0], condition=condition, **result)


def fmt(v, digits=2):
    return '—' if v is None else (f'{v:.{digits}f}' if isinstance(v, float) else str(v))


def table(results):
    lines = ['| сцена | збурення | режим | контакти | мін. зазор, м | network_share | FAILED, частка тактів | AUTO-аптайм | завершено |',
             '|---|---|---|---:|---:|---:|---:|---:|---|']
    for r in sorted(results, key=lambda r: (r['scene'], [p[0] for p in PERTURBATIONS].index(r['perturbation']), list(LINK_PRESETS).index(r['condition']))):
        lines.append(f"| {r['scene']} | {r['perturbation']} | {r['condition']} | {r['contacts']} | {fmt(r['min_clearance_m'])} | "
                     f"{fmt(r['network_share'])} | {fmt(r['failed_share'], 3)} | {fmt(r.get('auto_uptime'))} | {'так' if r['completed'] else 'ні ('+str(r['pause_reason'])+')'} |")
    return '\n'.join(lines)


def aggregate(results):
    lines = ['| режим | прогонів | з контактом | мін. зазор (мін / медіана) | network_share (медіана) | FAILED частка (середня) | прогонів із FAILED | AUTO-аптайм (медіана) |',
             '|---|---:|---:|---|---:|---:|---:|---:|']
    for condition in LINK_PRESETS:
        rs = [r for r in results if r['condition'] == condition]
        if not rs: continue
        clear = [r['min_clearance_m'] for r in rs]
        shares = [r['network_share'] for r in rs if r['network_share'] is not None]
        up = [r['auto_uptime'] for r in rs if r.get('auto_uptime') is not None]
        lines.append(f"| {condition} | {len(rs)} | {sum(r['contacts'] > 0 for r in rs)} | {min(clear):.2f} / {float(np.median(clear)):.2f} | "
                     f"{fmt(float(np.median(shares)) if shares else None)} | {np.mean([r['failed_share'] for r in rs]):.3f} | "
                     f"{sum(r['failed_any'] for r in rs)} | {fmt(float(np.median(up)) if up else None)} |")
    return '\n'.join(lines)


def sweep_table(results):
    lines = ['| режим лінка | контакти | мін. зазор, м | AUTO-аптайм | прийнято lease | розривів кроку (скидань моста) | втрачено datagram |',
             '|---|---:|---:|---:|---:|---:|---:|']
    names = list(sweep_grid())
    for r in sorted(results, key=lambda r: names.index(r['condition'])):
        lines.append(f"| {r['condition']} | {r['contacts']} | {fmt(r['min_clearance_m'])} | {fmt(r['auto_uptime'])} | "
                     f"{r['leases_accepted']} | {r['pi'].get('gaps', 0)} | {r['dropped']} |")
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--scenes', nargs='*', default=list(SCENES))
    parser.add_argument('--conditions', nargs='*', default=list(LINK_PRESETS), choices=list(LINK_PRESETS))
    parser.add_argument('--perturbations', nargs='*', default=[p[0] for p in PERTURBATIONS])
    parser.add_argument('--sweep', action='store_true', help='delay x loss grid on the given scenes/perturbations instead of the table')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    perturbations = [p for p in PERTURBATIONS if p[0] in args.perturbations]
    if args.sweep:
        jobs = [(s, p, name, str(args.out), preset) for s in args.scenes for p in perturbations for name, preset in sweep_grid().items()]
    else:
        jobs = [(s, p, c, str(args.out)) for s in args.scenes for p in perturbations for c in args.conditions]
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(task, j): j for j in jobs}
        for f in as_completed(futures):
            j = futures[f]
            try:
                results.append(f.result())
                print('done', j[0], j[1][0], j[2], flush=True)
            except Exception as exc:   # a failed run is reported, never hidden
                results.append(dict(scene=j[0], perturbation=j[1][0], condition=j[2], error=repr(exc)))
                print('FAILED', j[0], j[1][0], j[2], repr(exc), flush=True)
    good = [r for r in results if 'error' not in r]
    (args.out/'results.json').write_text(json.dumps(results, indent=1, default=float), encoding='utf-8')
    text = sweep_table(good) if args.sweep else table(good)+'\n\n'+aggregate(good)
    (args.out/'table.md').write_text(text+'\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
