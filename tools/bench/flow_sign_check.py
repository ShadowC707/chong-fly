#!/usr/bin/env python3
"""chong-fly: стендова перевірка знаків і масштабу оптичного потоку PMW3901 (мотори НЕ крутяться; дрон ведуть рукою над килимком).

Що перевіряємо. Адаптер (edge/flight_link/sensors.py) припускає `flow_signs = (+1, +1)`: лічильник flow_dx додатний при русі ВПЕРЕД,
flow_dy — при русі ВЛІВО (кадр FLU: +x вперед, +y вліво), і рахує зсув як counts * rad_per_pixel(0.0021) * висота. Це НЕ підтверджено на залізі.
Тут рука проводить дрон на ~0.3 м вперед / назад / вліво / вправо (за звуковими сигналами драйвера), а ми інтегруємо
dx*0.0021*h і dy*0.0021*h по вікнах і порівнюємо з очікуваним зсувом.

Вхід:
  --csv   CSV від tools/bench/flight_logger.py record (стовпці host_ts_s, esp_ts_us, flow_dx, flow_dy, flow_age_ms, flow_squal, alt_height_m,
          roll_deg, pitch_deg). host_ts_s = монотонний годинник ноутбука, мкс за модулем 2^32 (звертається приблизно кожні 71.6 хв).
  --cues  JSON драйвера: {"distance_m": 0.3, "cues": [{"label": "still|forward|back|left|right", "t0": <host_ts_s>, "t1": <host_ts_s>}, ...]}
Новий зразок відрізняємо від повтору за приростом flow_age_ms відносно інтервалу між кадрами (див. new_sample_mask). Телеметрія НЕ накопичує дельти:
якщо між двома кадрами прошивка прочитала датчик двічі, одна дельта губиться, тому очікуйте розкид масштабу в кілька відсотків.

Вихід: підсумок українською + (--json) файл. Без derotation: рука майже не нахиляє дрон; нахил у вікні друкується, ним можна оцінити, чи це виправдано.
Результат — підказка для `AdapterConfig.flow_signs`; нічого не змінює. Застереження: ±20–30 % у масштабі — норма для руки.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

WRAP_S = 4294.967296            # host_ts_s = (monotonic_ns // 1000) & 0xFFFFFFFF, в секундах
RAD_PER_PIXEL = 0.0021          # константа прошивки / адаптера; НЕ відкалібрована
MIN_SQUAL = 25
MIN_HEIGHT_M = 0.06
EXPECTED = {"forward": (1.0, 0.0), "back": (-1.0, 0.0), "left": (0.0, 1.0), "right": (0.0, -1.0), "still": (0.0, 0.0)}
COLS = ("host_ts_s", "esp_ts_us", "flow_dx", "flow_dy", "flow_age_ms", "flow_squal", "alt_height_m", "roll_deg", "pitch_deg")


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def load_csv(path) -> dict:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) < 10:
        raise SystemExit(f"{path}: замало рядків ({len(rows)})")
    missing = [c for c in COLS[:7] if c not in rows[0]]
    if missing:
        raise SystemExit(f"{path}: нема стовпців {missing}: потрібен CSV від flight_logger.py record")
    d = {c: [_f(r.get(c, "")) for r in rows] for c in COLS}
    d["new"] = new_sample_mask(d)
    return d


def new_sample_mask(d: dict) -> list[bool]:
    """Кадр несе НОВИЙ зразок потоку, а не повтор попереднього. Прошивка (main.cpp, блок B) читає PMW3901 приблизно раз на 20 мс і кладе в телеметрію
    ОСТАННЮ дельту (без накопичення), flow_age_ms = вік цього зразка. Утриманий зразок «старіє» на інтервал між кадрами (age_i - age_{i-1} ≈ dt),
    новий — ні. Правило flight_logger.py (dt >= 18 мс) тут не годиться: при телеметрії 50 Гц воно істинне завжди."""
    out = [True]
    for i in range(1, len(d["host_ts_s"])):
        dt_ms = ((d["esp_ts_us"][i] - d["esp_ts_us"][i - 1]) % 4294967296.0) / 1000.0
        if math.isnan(dt_ms) or dt_ms <= 0:
            dt_ms = 20.0
        out.append((d["flow_age_ms"][i] - d["flow_age_ms"][i - 1]) < dt_ms - 6.0)
    return out


def in_window(ts: float, t0: float, t1: float) -> bool:
    return ((ts - t0) % WRAP_S) <= ((t1 - t0) % WRAP_S)


def window_displacement(d: dict, t0: float, t1: float, rpp: float = RAD_PER_PIXEL) -> dict:
    idx = [i for i, t in enumerate(d["host_ts_s"]) if not math.isnan(t) and in_window(t, t0, t1)]
    hs = [d["alt_height_m"][i] for i in idx if d["alt_height_m"][i] >= MIN_HEIGHT_M]
    h = statistics.median(hs) if hs else math.nan
    used = [i for i in idx if d["new"][i] and d["flow_squal"][i] >= MIN_SQUAL and d["alt_height_m"][i] >= MIN_HEIGHT_M]
    sx = sum(d["flow_dx"][i] * rpp * d["alt_height_m"][i] for i in used)
    sy = sum(d["flow_dy"][i] * rpp * d["alt_height_m"][i] for i in used)
    tilt = max((max(abs(d["roll_deg"][i]), abs(d["pitch_deg"][i])) for i in idx if not math.isnan(d["roll_deg"][i])), default=math.nan)
    return {"frames": len(idx), "samples_used": len(used), "height_m": h, "sx_m": sx, "sy_m": sy, "tilt_max_deg": tilt,
            "counts_abs_mean": (sum(abs(d["flow_dx"][i]) + abs(d["flow_dy"][i]) for i in used) / max(1, len(used)))}


def axis_verdict(gain: float, cross: float) -> dict:
    """gain: відгук осі на рух ВЛАСНОЮ осі (очікувано +1 за припущенням адаптера); cross: відгук на рух ІНШОЇ осі."""
    if abs(gain) < 0.25 and abs(cross) < 0.25:
        status = "NO_RESPONSE"
    elif abs(cross) > abs(gain) and abs(cross) >= 0.25:
        status = "SWAPPED"
    else:
        status = "OK" if gain > 0 else "FLIPPED"
    return {"gain": gain, "cross": cross, "status": status, "sign": (1 if gain > 0 else -1) if status in ("OK", "FLIPPED") else None,
            "scale": abs(gain) if status in ("OK", "FLIPPED") else None}


def analyze(d: dict, cues: dict, rpp: float = RAD_PER_PIXEL) -> dict:
    dist = float(cues.get("distance_m", 0.3))
    moves, still = [], []
    for c in cues["cues"]:
        w = window_displacement(d, c["t0"], c["t1"], rpp)
        w["label"] = c["label"]
        (still if c["label"] == "still" else moves).append(w)
    by = {k: [m for m in moves if m["label"] == k] for k in ("forward", "back", "left", "right")}
    mean = lambda lst, key: (sum(m[key] for m in lst) / len(lst)) if lst else math.nan
    # x: вперед (+) і назад (-) -> gx = (Sx_fwd - Sx_back) / (2 d); кросс: те саме по Sy. y: вліво (+) і вправо (-).
    gx = (mean(by["forward"], "sx_m") - mean(by["back"], "sx_m")) / (2 * dist)
    cx = (mean(by["forward"], "sy_m") - mean(by["back"], "sy_m")) / (2 * dist)
    gy = (mean(by["left"], "sy_m") - mean(by["right"], "sy_m")) / (2 * dist)
    cy = (mean(by["left"], "sx_m") - mean(by["right"], "sx_m")) / (2 * dist)
    ok = lambda v: not math.isnan(v)
    axes = {"x": axis_verdict(gx, cx) if ok(gx) and ok(cx) else {"status": "NO_DATA"},
            "y": axis_verdict(gy, cy) if ok(gy) and ok(cy) else {"status": "NO_DATA"}}
    suggested = [axes["x"].get("sign") or 1, axes["y"].get("sign") or 1]
    return {"distance_m": dist, "rad_per_pixel": rpp, "still": still, "moves": moves, "axes": axes,
            "flow_signs_assumed": [1, 1], "flow_signs_suggested": suggested,
            "still_drift_m": max((max(abs(s["sx_m"]), abs(s["sy_m"])) for s in still), default=math.nan)}


def report(res: dict) -> list[str]:
    L = [f"Очікуваний зсув у кожному русі: {res['distance_m']:.2f} м; rad_per_pixel {res['rad_per_pixel']}; припущення адаптера flow_signs = (+1, +1)"]
    for s in res["still"]:
        L.append(f"  нерухомо: {s['samples_used']} зразків, висота {s['height_m']:.2f} м, інтеграл dx/dy = ({s['sx_m']:+.3f}, {s['sy_m']:+.3f}) м "
                 f"(очікується ≈0), |лічильник| ≈ {s['counts_abs_mean']:.1f}/зразок")
    for m in res["moves"]:
        ex, ey = EXPECTED[m["label"]]
        L.append(f"  {m['label']:<7} h={m['height_m']:.2f} м, зразків {m['samples_used']:3d}: Sx={m['sx_m']:+.3f} м  Sy={m['sy_m']:+.3f} м "
                 f"(очікується {ex * res['distance_m']:+.2f}, {ey * res['distance_m']:+.2f}); нахил до {m['tilt_max_deg']:.0f}°")
    names = {"x": "вісь X (вперед)", "y": "вісь Y (вліво)"}
    text = {"OK": "знак збігається з припущенням (+1)", "FLIPPED": "знак ІНВЕРТОВАНИЙ (потрібно −1)",
            "NO_RESPONSE": "відгуку на рух нема (датчик не бачить руху або поганий килимок/світло)",
            "SWAPPED": "відгук іде на ІНШУ вісь: осі, схоже, поміняні місцями", "NO_DATA": "нема вікон для цієї осі"}
    for k in ("x", "y"):
        a = res["axes"][k]
        extra = "" if a.get("scale") is None else f"; масштаб {a['scale']:.2f} від очікуваного"
        if a.get("scale") is not None and not 0.7 <= a["scale"] <= 1.4:
            extra += " (поза 0.7…1.4: rad_per_pixel/висота не збігаються з рухом)"
        if "gain" in a:
            extra += f"; на власну вісь {a['gain']:+.2f}, на іншу {a['cross']:+.2f}"
        L.append(f"{names[k]}: {text[a['status']]}{extra}")
    L.append(f"Підказка для AdapterConfig.flow_signs: {tuple(res['flow_signs_suggested'])} (зараз (1, 1)); дрейф у «нерухомо» ≤ {res['still_drift_m']:.3f} м")
    return L


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--cues", required=True, type=Path)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--rad-per-pixel", type=float, default=RAD_PER_PIXEL)
    args = ap.parse_args(argv)
    d = load_csv(args.csv)
    cues = json.loads(args.cues.read_text())
    res = analyze(d, cues, args.rad_per_pixel)
    for line in report(res):
        print(line)
    if args.json:
        args.json.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
