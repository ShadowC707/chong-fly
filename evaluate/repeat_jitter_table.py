"""Round 2 table: phased_failed_exit (round-1 runs) vs phased_failed_exit_repeat_jitter."""
import json
from collections import Counter
from pathlib import Path
import sys

from evaluate.jitter_table import HEAD, SPREAD_CONTROL, passes, row, stats

ROOT = Path('output/pipeline_v1_jitter')
CONTROL, CANDIDATE = ROOT/'runs', ROOT/'runs_repeat'
FE, RJ = 'phased_failed_exit', 'phased_failed_exit_repeat_jitter'


def load(folder, profile):
    return [r for r in json.loads((folder/'summary.json').read_text(encoding='utf-8')) if r.get('profile') == profile]


def detections(folder):
    """Fired repeat detections of one run: {time: (direction, duration, previous, cruise, extra_deg, end_phase)}."""
    out = {}
    for d in json.loads((folder/'decisions.json').read_text(encoding='utf-8')):
        last = d['decision'].get('repeat_last')
        if last:
            out[last[0]] = last[1:]
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    fe_all, rj_all = load(CONTROL, FE), load(CANDIDATE, RJ)
    errors = [r for r in rj_all if 'error' in r]
    seed = {FE: [r for r in fe_all if r['kind'] == 'seed' and 'error' not in r],
            RJ: [r for r in rj_all if r['kind'] == 'seed' and 'error' not in r]}
    S = {p: stats(v) for p, v in seed.items()}
    lines = [f'Помилок прогонів кандидата: {len(errors)}.', '', HEAD,
             row(f'20 сцен × 5 · `{FE}`', S[FE]), row(f'20 сцен × 5 · `{RJ}`', S[RJ])]
    for kind in ('clustered', 'divided'):
        for p in (FE, RJ):
            lines.append(row(f'{kind} × 5 · `{p}`', stats([r for r in seed[p] if r['base'].startswith(kind)])))
    control = [r for r in json.loads(SPREAD_CONTROL.read_text(encoding='utf-8'))
               if 'error' not in r and r['profile'] == FE and r.get('base_scenario') != 'mvp_b0a9f212_native']
    spread = [r for r in rj_all if r['kind'] == 'spread' and 'error' not in r and r['base'] != 'mvp_b0a9f212_native']
    P = dict(control=stats(control), cand=stats(spread))
    lines += [row(f'розкид · `{FE}` (крок 9)', P['control']), row(f'розкид · `{RJ}`', P['cand']), '']

    A = {r['case']: r for r in seed[FE]}
    B = {r['case']: r for r in seed[RJ]}
    common = sorted(set(A) & set(B))

    # detector
    fired, ends, runs_fired = 0, Counter(), 0
    per_run = {}
    for c in common:
        det = detections(CANDIDATE/'seed'/c/RJ)
        per_run[c] = det
        fired += len(det)
        runs_fired += bool(det)
        ends.update(v[-1] or 'не завершився' for v in det.values())
    sp_fired, sp_ends = 0, Counter()
    for r in spread:
        det = detections(CANDIDATE/'spread'/r['case']/RJ)
        sp_fired += len(det)
        sp_ends.update(v[-1] or 'не завершився' for v in det.values())

    sh = {p: next(r for r in (fe_all if p == FE else rj_all) if r['kind'] == 'shuttle') for p in (FE, RJ)}
    sh_pass = {FE: passes(CONTROL/'shuttle'/'demo_20261021'/FE), RJ: passes(CANDIDATE/'shuttle'/'demo_20261021'/RJ)}
    sh_det = detections(CANDIDATE/'shuttle'/'demo_20261021'/RJ)

    c1 = S[RJ]['contact'] <= S[FE]['contact']
    c2 = S[RJ]['failed']-S[FE]['failed'] <= .02+1e-12
    c3 = S[FE]['net']-S[RJ]['net'] <= .03+1e-12
    c4 = len(sh_pass[RJ]) < 7
    mark = lambda v: '✓' if v else '✗'
    quiet = [c for c in common if not per_run[c]]
    same_quiet = sum(A[c]['min_clearance_m'] == B[c]['min_clearance_m'] and A[c]['phase_counts'] == B[c]['phase_counts'] for c in quiet)
    lines += [f'Прогонів без спрацювань: {len(quiet)}; з них метрики збігаються з контролем: {same_quiet} (перевірка: без спрацювання профіль = контроль).', '',
              '**Детектор повтору:**',
              f'- основний набір: спрацювань {fired} у {runs_fired} прогонах зі 100; чим закінчився повторений поворот: '
              + ', '.join(f'{k} {v}' for k, v in ends.most_common()),
              f'- розкид: спрацювань {sp_fired}; ' + ', '.join(f'{k} {v}' for k, v in sp_ends.most_common()),
              f'- човник: спрацювань {len(sh_det)}: ' + '; '.join(
                  f't={t} напрям {v[0]:+d}, {v[1]:.2f} с проти {v[2]:.2f} с, CRUISE {v[3]:.1f} с, Δ {v[4]:.1f}° → {v[5]}'
                  for t, v in sorted(sh_det.items())),
              '', '**Човник (seed 20261021, 55–180 с):**']
    for p in (FE, RJ):
        r = sh[p]
        lines.append(f"- `{p}`: {len(sh_pass[p])} проходів {sh_pass[p]}; контакт {r['contacts']}, зазор {r['min_clearance_m']:.3f} м, "
                     f"клітин {r['visited_xy_cells_25cm']}, нових за 60 с {r['new_cells_last_60s']}, network_share {r['network_share']:.3f}, "
                     f"FAILED {100*r['phase_counts'].get('FAILED', 0)/sum(r['phase_counts'].values()):.1f} %")
    lines += ['', '**Критерій:**',
              f"1. контакти {S[FE]['contact']} → {S[RJ]['contact']}: {mark(c1)}",
              f"2. FAILED {100*S[FE]['failed']:.1f} % → {100*S[RJ]['failed']:.1f} % (Δ {100*(S[RJ]['failed']-S[FE]['failed']):+.1f} п. п., межа +2): {mark(c2)}",
              f"3. network_share, медіана {S[FE]['net']:.3f} → {S[RJ]['net']:.3f} (Δ {100*(S[RJ]['net']-S[FE]['net']):+.1f} п. п., межа −3): {mark(c3)}",
              f"4. проходів човника {len(sh_pass[FE])} → {len(sh_pass[RJ])} (треба < 7): {mark(c4)}"]
    changed = [c for c in common if per_run[c]]
    worse = [c for c in common if B[c]['contacts'] > A[c]['contacts'] or (B[c]['min_clearance_m'] < .1 <= A[c]['min_clearance_m'])]
    better = [c for c in common if A[c]['contacts'] > B[c]['contacts'] or (A[c]['min_clearance_m'] < .1 <= B[c]['min_clearance_m'])]
    lines += ['', f'Кандидатів на картку (контакт або зазор < 0,10 м лише в кандидата): {len(worse)}: ' + ', '.join(
        f"{c} ({B[c]['min_clearance_m']:.3f} / контроль {A[c]['min_clearance_m']:.3f}, контакт {B[c]['contacts']}/{A[c]['contacts']}, спрацювань {len(per_run[c])})" for c in worse),
              f'Навпаки (лише в контролі): {len(better)}: ' + ', '.join(better),
              f'Прогони зі спрацюванням: {len(changed)}.']
    text = '\n'.join(lines)
    (ROOT/'table_repeat.md').write_text(text+'\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    sys.exit(main())
