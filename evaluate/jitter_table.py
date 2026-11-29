"""Round 1 table: phased_failed_exit vs phased_failed_exit_jitter (criterion in output/pipeline_v1_jitter/report_uk.md)."""
import json
from pathlib import Path
import sys

import numpy as np

from evaluate.iteration_summary import wilson

ROOT = Path('output/pipeline_v1_jitter')
RUNS = ROOT/'runs'
SPREAD_CONTROL = Path('output/pipeline_v1_step9/spread_v2/summary.json')
FE, JI = 'phased_failed_exit', 'phased_failed_exit_jitter'


def share(R, phase):
    total = sum(sum(r['phase_counts'].values()) for r in R)
    return sum(r['phase_counts'].get(phase, 0) for r in R)/total


def med(values):
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else float('nan')


def stats(R):
    long = [r for r in R if r['completed'] and r['duration_s'] >= 179.9]
    return dict(n=len(R), contact=sum(r['contacts'] > 0 for r in R), failed=share(R, 'FAILED'), turn=share(R, 'TURN'),
                net=med([r['network_share'] for r in R]), net_mean=float(np.mean([r['network_share'] for r in R])),
                cells=med([r['visited_xy_cells_25cm'] for r in R]),
                new60=med([r['new_cells_last_60s'] for r in long]),
                nonew=med([r['longest_no_new_cell']['duration_s'] for r in long]),
                safety=sum(r['verdict']['safety'] for r in R), low=sum(r['min_clearance_m'] < .1 for r in R),
                progress=sum(bool(r['verdict']['progress']) for r in long), long=len(long))


def row(name, s):
    ci = lambda k: '%.2f…%.2f' % wilson(k, s['n'])
    return (f"| {name} | {s['n']} | {s['contact']}/{s['n']} ({ci(s['contact'])}) | {100*s['failed']:.1f} % | {s['net']:.3f} ({s['net_mean']:.3f}) | "
            f"{s['cells']:.0f} | {s['new60']:.0f} | {s['nonew']:.1f} | {s['progress']}/{s['long']} | {s['safety']}/{s['n']} ({ci(s['safety'])}) | "
            f"{s['low']}/{s['n']} | {100*s['turn']:.1f} % |")


HEAD = ('| Набір · профіль | прогонів | контакт (95% CI) | FAILED (застрягання) | network_share, медіана (середнє) | '
        'клітин 25 см, медіана | нових за 60 с, медіана | без нової клітини, с, медіана | поступ ✓ | безпека ✓ (95% CI) | '
        'зазор < 0,10 | TURN |\n|---|---:|---|---:|---|---:|---:|---:|---:|---|---:|---:|')


def passes(folder):
    """Shuttle passes 55-180 s between the W (x < -1.2) and E (x > 0.1) ends of the y < -0.5 corridor."""
    with np.load(folder/'trace.npz') as z:
        t, xy = z['time'], z['xy']
    last, out = None, []
    for ti, (x, y) in zip(t[t >= 55], xy[t >= 55]):
        if y > -.5:
            continue
        zone = 'W' if x < -1.2 else 'E' if x > .1 else None
        if zone and zone != last:
            if last:
                out.append(round(float(ti), 1))
            last = zone
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    reports = [r for r in json.loads((RUNS/'summary.json').read_text(encoding='utf-8'))]
    errors = [r for r in reports if 'error' in r]
    ok = [r for r in reports if 'error' not in r]
    seed = {p: [r for r in ok if r['kind'] == 'seed' and r['profile'] == p] for p in (FE, JI)}
    S = {p: stats(seed[p]) for p in (FE, JI)}
    lines = [f'Помилок прогонів: {len(errors)}.', '', HEAD, row(f'20 сцен × 5 · `{FE}`', S[FE]), row(f'20 сцен × 5 · `{JI}`', S[JI])]
    for kind in ('clustered', 'divided'):
        for p in (FE, JI):
            lines.append(row(f'{kind} × 5 · `{p}`', stats([r for r in seed[p] if r['base'].startswith(kind)])))
    control = [r for r in json.loads(SPREAD_CONTROL.read_text(encoding='utf-8'))
               if 'error' not in r and r['profile'] == FE and r.get('base_scenario') != 'mvp_b0a9f212_native']
    spread = [r for r in ok if r['kind'] == 'spread' and r['profile'] == JI and r['base'] != 'mvp_b0a9f212_native']
    P = dict(control=stats(control), jitter=stats(spread))
    lines += [row(f'розкид · `{FE}` (крок 9)', P['control']), row(f'розкид · `{JI}`', P['jitter']), '']

    # paired per run
    A = {r['case']: r for r in seed[FE]}
    B = {r['case']: r for r in seed[JI]}
    common = sorted(set(A) & set(B))
    better = sum(B[c]['visited_xy_cells_25cm'] > A[c]['visited_xy_cells_25cm'] for c in common)
    worse = sum(B[c]['visited_xy_cells_25cm'] < A[c]['visited_xy_cells_25cm'] for c in common)
    lines.append(f'Парно (той самий прогін): клітин більше в jitter у {better}, менше в {worse}, рівно в {len(common)-better-worse} з {len(common)}.')

    # criterion
    c1 = S[JI]['contact'] <= S[FE]['contact']
    c2 = S[JI]['failed'] <= S[FE]['failed']
    c3 = S[FE]['net']-S[JI]['net'] <= .03+1e-12
    c4 = S[JI]['cells'] > S[FE]['cells']
    r1 = P['jitter']['contact'] <= P['control']['contact']
    r2 = P['control']['net']-P['jitter']['net'] <= .03+1e-12
    mark = lambda v: '✓' if v else '✗'
    lines += ['', '**Критерій (основний набір):**',
              f"1. контакти {S[FE]['contact']} → {S[JI]['contact']}: {mark(c1)}",
              f"2. FAILED {100*S[FE]['failed']:.1f} % → {100*S[JI]['failed']:.1f} %: {mark(c2)}",
              f"3. network_share, медіана {S[FE]['net']:.3f} → {S[JI]['net']:.3f} (Δ {100*(S[JI]['net']-S[FE]['net']):+.1f} п. п.): {mark(c3)}",
              f"4. клітин 25 см, медіана {S[FE]['cells']:.0f} → {S[JI]['cells']:.0f}: {mark(c4)}",
              f"**Регресія розкиду:** контакти {P['control']['contact']} → {P['jitter']['contact']} {mark(r1)}; "
              f"network_share {P['control']['net']:.3f} → {P['jitter']['net']:.3f} {mark(r2)}"]

    # shuttle
    lines += ['', '**Човник (seed 20261021, скупчення, 55–180 с):**']
    for p in (FE, JI):
        folder = RUNS/'shuttle'/'demo_20261021'/p
        sh = next(r for r in ok if r['kind'] == 'shuttle' and r['profile'] == p)
        ps = passes(folder)
        lines.append(f"- `{p}`: {len(ps)} проходів {ps}; контакт {sh['contacts']}, зазор {sh['min_clearance_m']:.3f} м, "
                     f"клітин {sh['visited_xy_cells_25cm']}, нових за 60 с {sh['new_cells_last_60s']}, network_share {sh['network_share']:.3f}")

    # failure cards: jitter contacts, and jitter < 0.10 m where the control on the same run is not
    cards = [c for c in common if B[c]['contacts'] > 0 or (B[c]['min_clearance_m'] < .1 <= A[c]['min_clearance_m'])]
    lines += ['', f'Кандидатів на картку відмови: {len(cards)}: ' + ', '.join(
        f"{c} (jitter {B[c]['min_clearance_m']:.3f} / контроль {A[c]['min_clearance_m']:.3f}, контакт {B[c]['contacts']}/{A[c]['contacts']})" for c in cards)]
    fixed = [c for c in common if A[c]['min_clearance_m'] < .1 <= B[c]['min_clearance_m'] or A[c]['contacts'] > B[c]['contacts']]
    lines.append(f'Навпаки (контроль < 0,10 м або контакт, jitter — ні): {len(fixed)}: ' + ', '.join(fixed))
    text = '\n'.join(lines)
    (ROOT/'table.md').write_text(text+'\n', encoding='utf-8')
    (ROOT/'cards.json').write_text(json.dumps(cards), encoding='utf-8')
    print(text)


if __name__ == '__main__':
    sys.exit(main())
