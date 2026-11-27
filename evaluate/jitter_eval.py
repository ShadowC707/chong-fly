"""Round 1 (protocol 6a): phased_failed_exit_jitter against phased_failed_exit.

Main set: the 20 step-9 scenes (10 clustered 2026112001-010, 10 divided 2026112011-020; 180 s, AUTO at
0 s) x the 5 spread start perturbations; the room is generated from the nominal start and only the drone is
moved (evaluate/spread_runs.build_live_perturbed). The jitter attempt number is the perturbation index.
Spread regression: the reiteration scenario list x 5 perturbations for the jitter profile (control from
output/pipeline_v1_step9/spread_v2). Shuttle: seed 20261021 clustered, both profiles, attempt 0.
Same metric code as every round (evaluate/reiteration_baseline.run_case, section-2 verdict).
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PROFILES = ('phased_failed_exit', 'phased_failed_exit_jitter')
JITTER = 'phased_failed_exit_jitter'


def main_cases():
    from evaluate.failed_exit_eval import cases
    return [c for c in cases() if c[0].startswith(('clustered_', 'divided_'))]


def task(out, profile, kind, case, k):
    import evaluate.reiteration_baseline as rb
    from evaluate.reiteration_baseline import run_case, verdict
    from evaluate import spread_runs
    if not hasattr(rb, 'ORIGINAL_BUILD_RUNNER'):
        rb.ORIGINAL_BUILD_RUNNER = rb.build_runner
    if kind == 'seed':
        from evaluate.failed_exit_eval import scenario
        s = spread_runs.perturbed(scenario(*case), k)
    elif kind == 'shuttle':
        from evaluate.failed_exit_eval import scenario
        s = scenario(*case)
    else:
        s = spread_runs.perturbed(next(x for x in rb.scenario_list() if x['id'] == case), k)

    def build(p, sc):
        if kind == 'shuttle':
            runner = rb.ORIGINAL_BUILD_RUNNER(p, sc)
        elif sc['kind'] == 'live':
            runner = spread_runs.build_live_perturbed(p, sc)
        else:
            runner = rb.ORIGINAL_BUILD_RUNNER(p, sc)
        coordinator = runner.system.runtime.coordinator
        if hasattr(coordinator, 'set_attempt'):
            coordinator.set_attempt(k)
        return runner
    rb.build_runner = build
    m = run_case(out/kind, profile, s)
    return dict(m, kind=kind, case=s['id'], base=case if isinstance(case, str) else case[0], k=k,
                attempt=k, verdict=verdict(m, s['horizon_s']))


def jobs(profiles=PROFILES):
    """Shuttle and main set for every profile; spread only for the candidates (control: step-9 spread_v2)."""
    from evaluate.reiteration_baseline import scenario_list
    from evaluate.spread_runs import PERTURBATIONS
    out = [(p, 'shuttle', ('demo_20261021', 20261021, 'clustered', 0.), 0) for p in profiles]
    out += [(p, 'seed', c, k) for c in main_cases() for k in range(len(PERTURBATIONS)) for p in profiles]
    out += [(p, 'spread', s['id'], k) for p in profiles if p != 'phased_failed_exit'
            for s in scenario_list() for k in range(len(PERTURBATIONS))]
    return out


def main(out, workers, profiles=PROFILES):
    from evaluate.mvp_selection import write
    out.mkdir(parents=True, exist_ok=False)
    js = jobs(profiles)
    write(out/'protocol.json', dict(version='turn-jitter-eval-v1', profiles=list(profiles), jobs=[list(map(str, j)) for j in js],
        criterion='output/pipeline_v1_jitter/report_uk.md (written before the runs)'))
    reports = []
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(task, out, *j): j for j in js}
        for f in as_completed(futures):
            p, kind, case, k = futures[f]
            name = case if isinstance(case, str) else case[0]
            try:
                reports.append(f.result())
            except Exception as e:  # keep the other runs; report the failure
                reports.append(dict(profile=p, kind=kind, case=f'{name}_p{k+1}', error=repr(e)))
            print(len(reports), '/', len(js), p, kind, name, k, 'error' if 'error' in reports[-1] else 'ok', flush=True)
    write(out/'summary.json', sorted(reports, key=lambda r: (r['kind'], r['case'], r['profile'])))


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--out', type=Path, default=Path('output/pipeline_v1_jitter/runs'))
    a.add_argument('--workers', type=int, default=14)
    a.add_argument('--profiles', nargs='+', default=list(PROFILES))
    x = a.parse_args()
    main(x.out, x.workers, x.profiles)
