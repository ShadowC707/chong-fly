#!/usr/bin/env python3
"""chong-fly: оверлей для відео зі спортзалу — висота, режим/причина, газ, команди мозку, вік сенсорів.

Входи:
  --csv   CSV від gpw70_udp_sender.py --log (телеметрія ESP, 50 Гц, годинник: host_ts_s відправника)
  --link  (необов'язково) session.cfraw з edge/flight_link (runner: журнал сирих датаграм). З нього беруться
          лише ВИХІДНІ уставки 0xCF53 (напрям tx): R/P/Y мозку. Час уставки = час кадру телеметрії, на який вона
          відповідає (sensor_seq_echo -> seq у CSV), тож годинники двох процесів звіряти не треба.

Виходи (поряд з --out або в logs/):
  <out>.png  — усі панелі на всю сесію (або вікно --t0/--t1)
  <out>.mp4  — відео: вікно, що біжить, + курсор + великі цифри (режим, причина, висота, газ). Накладається на
               відео зі зали у редакторі; зсув підганяється там же (початок відео = перший кадр CSV, або --t0).

Панелі: 1 висота (+ ціль), 2 режим і причини (смуга; позначки lease / AUTO_LEASE_EXPIRED), 3 газ (вихід ESP, газ відправника,
hover_cal), 4 R/P/Y: що ESP віддав FC (лінії) і уставки мозку (точки; тільки валідні lease), 5 (коли є стовпці в CSV) ToF спереду:
мінімум по всій матриці і по центральному вікну 4x4, лінії 0.95 м (зазор допуску) і 1.0 м (поріг близькості мережі),
6 (коли є журнал runner) команди мозку R/P/Y — те, що мозок видав би (supervised_pwm) на КОЖНОМУ тику, з межами узгодження
моста (R/P ±35, Y ±20 мкс від ручних 1500), смуги «запит AUTO» і «lease видано», 7 вік ToF/потоку/висотоміра (мс), 8 зв'язок (rc_gap_ms).

--link: файл session.cfraw, журнал session.json.gz / session.json АБО каталог runner (--journal-dir). Для cfraw поруч береться
session.json.gz, якщо він є. Журнал runner пишеться лише при штатному завершенні (Ctrl+C / SIGTERM / SIGHUP / виняток), після SIGKILL
його нема: тоді лишаються лише tx-уставки з cfraw (валідні lease), панелі 6 не буде.

Запуск:
  python3 tools/bench/plot_gym.py --csv logs/flight_XXXX.csv --link output/flight_link/<час>/session.cfraw
  python3 tools/bench/plot_gym.py --csv logs/flight_XXXX.csv --mp4 --t0 20 --t1 80
  python3 tools/bench/plot_gym.py --csv logs/flight_XXXX.csv --no-png --mp4 --fps 20 --window 12
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import struct
import sys
from pathlib import Path

RAW_MAGIC = b"CFRAW001"
RAW_RECORD = struct.Struct("<dBH")          # arrival_s, direction (0 rx, 1 tx), length
AUTO_SETPOINT = struct.Struct("<HIH4HBB")   # magic 0xCF53, sensor_seq_echo, ttl_ms, trpy_pwm[4] (T,R,P,Y), flags, xor-crc
AUTO_MAGIC = 0xCF53
assert AUTO_SETPOINT.size == 18

# Режими: id -> (назва, колір). Кольори різні за відтінком і яскравістю (+ підпис на смузі), не лише за кольором.
MODE_COLORS = {0: "#8a8a8a", 1: "#1baf7a", 2: "#2a9bb5", 3: "#2a78d6", 4: "#c0392b", 5: "#7c4dcc"}
MODE_NAMES = {0: "M0", 1: "M1 HOVER", 2: "M2 CALM", 3: "M3", 4: "M4", 5: "M5 AUTO"}
C_TAKEOFF = "#e08a00"
C_AUTOCAL = "#b5651d"
C_DISARMED = "#b9b9b9"
C_HOLD = "#d4b000"
C_KILL = "#c0392b"
C_LEASE = "#14a35c"
C_LEASE_EXP = "#7c4dcc"

# Причини, які варто підписати на смузі (інші — лише коли змінюються на «цікаві»)
NOTABLE = ("TAKEOFF", "CAL_", "DENY_TAKEOFF", "ALT_FAIL", "AUTO_LEASE_EXPIRED", "KILL_SWITCH", "LINK_LOSS_DISARM", "TILT_OVER_60_DISARM",
           "STICK_OVERRIDE_TO_M2")

STATUS_ARMED = 1 << 0
STATUS_KILL = 1 << 1
STATUS_RC_HOLD = 1 << 13
STATUS_TAKEOFF = 1 << 14
STATUS_AUTOCAL = 1 << 15

FLOAT_COLS = ("host_ts_s", "seq", "mode_id", "status_flags", "hover_cal_pwm", "target_height_mm", "alt_age_ms", "flow_age_ms",
              "tof_age_ms", "alt_height_m", "alt_vz_mps", "crsf_r", "crsf_p", "crsf_t", "crsf_y", "gp_thr_us", "rc_gap_ms",
              "max_rc_gap_1s_ms", "roll_deg", "pitch_deg", "vbat_v", "flow_squal", "tof_min_m", "tof_center_min_m")
CLEAR_M = 0.95            # зазор ToF у допуску моста (FlightBridge)
PROXIMITY_M = 1.0         # поріг близькості мережі (proximity-release-v1)
AGREE_RP, AGREE_Y = 35.0, 20.0     # узгодження R/P та Y моста з ручними стіками, мкс
MODE_AUTO, MODE_CALM = 5, 2


def _f(x: str) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def load_csv(path: str | Path) -> dict:
    """Стовпці CSV -> списки (float, NaN якщо порожньо) + списки рядків `reason`/`mode`. t[i] = секунди від першого кадру."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) < 2:
        raise SystemExit(f"{path}: замало рядків ({len(rows)})")
    d: dict = {c: [_f(r.get(c, "")) for r in rows] for c in FLOAT_COLS}
    d["reason"] = [r.get("reason", "") for r in rows]
    d["mode"] = [r.get("mode", "") for r in rows]
    t0 = d["host_ts_s"][0]
    d["t"] = [v - t0 for v in d["host_ts_s"]]
    d["armed"] = [int(v) & STATUS_ARMED != 0 if not math.isnan(v) else False for v in d["status_flags"]]
    d["kill"] = [int(v) & STATUS_KILL != 0 if not math.isnan(v) else False for v in d["status_flags"]]
    d["rc_hold"] = [int(v) & STATUS_RC_HOLD != 0 if not math.isnan(v) else False for v in d["status_flags"]]
    d["takeoff"] = [int(v) & STATUS_TAKEOFF != 0 if not math.isnan(v) else False for v in d["status_flags"]]
    d["autocal"] = [int(v) & STATUS_AUTOCAL != 0 if not math.isnan(v) else False for v in d["status_flags"]]
    d["n"] = len(rows)
    return d


def read_raw_log(path: str | Path):
    data = Path(path).read_bytes()
    if data[:8] != RAW_MAGIC:
        raise SystemExit(f"{path}: не CFRAW001")
    pos = 8
    while pos < len(data):
        if pos + RAW_RECORD.size > len(data):
            break                                   # обірваний хвіст (Ctrl+C під час запису) — не помилка
        t, direction, length = RAW_RECORD.unpack_from(data, pos)
        pos += RAW_RECORD.size
        if pos + length > len(data):
            break
        yield t, direction, data[pos:pos + length]
        pos += length


def load_brain(path: str | Path, d: dict) -> dict:
    """Уставки 0xCF53 (tx) -> час кадру телеметрії, на який відповідають. Повертає t/R/P/Y/thr/valid + лічильники."""
    t_of_seq = {int(s): t for s, t in zip(d["seq"], d["t"]) if not math.isnan(s)}
    out = {"t": [], "thr": [], "r": [], "p": [], "y": [], "valid": [], "unmatched": 0, "bad": 0, "sent": 0}
    for _, direction, payload in read_raw_log(path):
        if direction != 1 or len(payload) != AUTO_SETPOINT.size:
            continue
        magic, echo, ttl, thr, r, p, y, flags, crc = AUTO_SETPOINT.unpack(payload)
        x = 0
        for b in payload[:-1]:
            x ^= b
        if magic != AUTO_MAGIC or x != crc:
            out["bad"] += 1
            continue
        out["sent"] += 1
        t = t_of_seq.get(echo)
        if t is None:
            out["unmatched"] += 1
            continue
        out["t"].append(t)
        out["thr"].append(thr)
        out["r"].append(r)
        out["p"].append(p)
        out["y"].append(y)
        out["valid"].append(bool(flags & 1))
    return out


def resolve_link(path: str | Path) -> tuple[Path | None, Path | None]:
    """--link -> (cfraw, journal). Приймає каталог runner, session.cfraw (журнал береться поряд, якщо є) або сам журнал."""
    p = Path(path)
    if p.is_dir():
        cfraw = p / "session.cfraw"
        journal = next((p / n for n in ("session.json.gz", "session.json") if (p / n).is_file()), None)
        return (cfraw if cfraw.is_file() else None), journal
    if p.suffix == ".cfraw":
        journal = next((p.parent / (p.stem + e) for e in (".json.gz", ".json") if (p.parent / (p.stem + e)).is_file()), None)
        return p, journal
    cfraw = p.parent / (p.name.split(".")[0] + ".cfraw")
    return (cfraw if cfraw.is_file() else None), p


def load_journal(path: str | Path, d: dict) -> dict:
    """Журнал runner (session.json[.gz]) -> що мозок видав би на КОЖНОМУ тику (supervised_pwm = applied_pwm моста: TRPY), запит AUTO, lease.
    Час = час кадру CSV із тим самим seq ESP (годинники двох процесів звіряти не треба)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        frames = json.load(fh).get("frames") or []
    t_of_seq = {int(s): t for s, t in zip(d["seq"], d["t"]) if not math.isnan(s)}
    out = {"t": [], "r": [], "p": [], "y": [], "lease": [], "auto": [], "reason": [], "frames": len(frames), "unmatched": 0, "no_command": 0}
    for f in frames:
        seq = (f.get("esp") or {}).get("seq")
        t = t_of_seq.get(seq)
        if t is None:
            out["unmatched"] += 1
            continue
        trace = f.get("trace") or {}
        sup = trace.get("supervised_pwm")
        if not sup or len(sup) != 4:
            out["no_command"] += 1
            sup = (math.nan,) * 4
        out["t"].append(t)
        out["r"].append(float(sup[1]))
        out["p"].append(float(sup[2]))
        out["y"].append(float(sup[3]))
        out["lease"].append(trace.get("issued_pwm") is not None)
        out["auto"].append(f.get("request") == "AUTO")
        out["reason"].append(str(f.get("reason")))
    return out


def load_link(path: str | Path, d: dict) -> dict:
    """tx-уставки з cfraw (як load_brain) + (якщо є) журнал runner у ключі "journal"."""
    cfraw, journal = resolve_link(path)
    brain = load_brain(cfraw, d) if cfraw is not None else {"t": [], "thr": [], "r": [], "p": [], "y": [], "valid": [], "unmatched": 0, "bad": 0, "sent": 0}
    brain["journal"] = load_journal(journal, d) if journal is not None else None
    return brain


def spans(ts: list, flags: list, max_gap: float = 0.15) -> list[tuple[float, float]]:
    """Інтервали, де flag істинний; розриви ≤ max_gap зливаються (lease по Wi-Fi блимає від такту до такту)."""
    out: list[list[float]] = []
    for t, f in zip(ts, flags):
        if not f:
            continue
        if out and t - out[-1][1] <= max_gap:
            out[-1][1] = t
        else:
            out.append([t, t])
    return [(a, b) for a, b in out]


def lease_events(d: dict) -> list[tuple[float, str]]:
    """Початок/кінець інтервалів, де ESP у M5 при армі, тобто lease пройшов шлюз ESP (злиті розриви ≤ 0.3 с)."""
    flags = [(not math.isnan(m)) and int(m) == MODE_AUTO and bool(a) for m, a in zip(d["mode_id"], d["armed"])]
    ev: list[tuple[float, str]] = []
    for a, b in spans(d["t"], flags, 0.3):
        ev.append((a, "LEASE+"))
        ev.append((b, "LEASE-"))
    return ev


def _stats(vals: list) -> str:
    v = [x for x in vals if not math.isnan(x)]
    return f"мін {min(v):.2f} м" if v else "нема даних"


def segments(d: dict) -> list[tuple[float, float, str, str]]:
    """Смуги режимів: (t_from, t_to, підпис, колір). Розрізняє: роззброєно / TAKEOFF / RC HOLD / режим."""
    def label(i: int) -> tuple[str, str]:
        if d["kill"][i]:
            return "KILL", C_KILL
        if not d["armed"][i]:
            return "DISARM", C_DISARMED
        if d["autocal"][i]:
            return "AUTOCAL", C_AUTOCAL
        if d["takeoff"][i]:
            return "TAKEOFF", C_TAKEOFF
        if d["rc_hold"][i]:
            return "RC HOLD", C_HOLD
        m = int(d["mode_id"][i]) if not math.isnan(d["mode_id"][i]) else -1
        return MODE_NAMES.get(m, f"M{m}"), MODE_COLORS.get(m, "#8a8a8a")
    segs, start = [], 0
    cur = label(0)
    for i in range(1, d["n"]):
        lab = label(i)
        if lab != cur:
            segs.append((d["t"][start], d["t"][i], cur[0], cur[1]))
            start, cur = i, lab
    segs.append((d["t"][start], d["t"][-1], cur[0], cur[1]))
    return segs


def reason_events(d: dict) -> list[tuple[float, str]]:
    """Моменти, коли `reason` змінилась на «помітну» (TAKEOFF_*, DENY_TAKEOFF, ALT_FAIL*, KILL, LINK_LOSS, ...)."""
    ev, prev = [], None
    for t, r in zip(d["t"], d["reason"]):
        if r != prev and any(r.startswith(k) for k in NOTABLE):
            ev.append((t, r))
        prev = r
    return ev


def summary(d: dict, brain: dict | None) -> list[str]:
    lines = []
    ev = reason_events(d)
    for t, r in ev:
        lines.append(f"{t:7.2f} s  {r}")
    h = [v for v in d["alt_height_m"] if not math.isnan(v)]
    if h:
        lines.append(f"висота: max {max(h):.2f} м")
    for t, lab in lease_events(d):
        lines.append(f"{t:7.2f} s  {lab} (ESP у M5)")
    flat_alt = [(h, a) for h, a in zip(d["alt_height_m"], d["armed"]) if a and not math.isnan(h) and h >= 0.15]
    if flat_alt:
        lines.append(f"у повітрі (армовано, ≥0.15 м): {len(flat_alt)} кадрів ({len(flat_alt) * 0.02:.1f} с)")
    lines.append(f"ToF спереду (центральне вікно): {_stats(d['tof_center_min_m'])}; вся матриця: {_stats(d['tof_min_m'])}")
    if brain is not None:
        v = sum(brain["valid"])
        lines.append(f"мозок: {brain['sent']} уставок tx, валідних {v}, без пари в CSV {brain['unmatched']}, битих {brain['bad']}")
        jr = brain.get("journal")
        if jr is not None:
            n_auto, n_lease = sum(jr["auto"]), sum(jr["lease"])
            first = next((t for t, l in zip(jr["t"], jr["lease"]) if l), None)
            lines.append(f"журнал runner: {jr['frames']} тиків, без пари в CSV {jr['unmatched']}, без команди (фолт/пропуск) {jr['no_command']}; "
                         f"запит AUTO {n_auto} тиків, lease видано {n_lease}" + ("" if first is None else f", перший lease t={first:.2f} с"))
        else:
            lines.append("журналу runner (session.json.gz) нема — runner не закрито штатно? Лишились лише tx-уставки з cfraw, панелі «мозок R/P/Y» не буде")
    return lines


# ----------------------------------------------------------------------------------------------- малювання

def _import_mpl():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return matplotlib, plt
    except ImportError:
        sys.exit("Немає matplotlib:  sudo pacman -S python-matplotlib")


def build_figure(d: dict, brain: dict | None, *, dark: bool, size=(13.0, 9.0)):
    """Повертає (fig, axes, artists). artists — для відео: курсор і тексти, що оновлюються по кадрах.
    Панелі «ToF спереду» і «мозок R/P/Y» з'являються лише коли є дані (стовпці tof_* у CSV; журнал runner)."""
    mpl, plt = _import_mpl()
    fg, bg, grid = ("#eaeaea", "#15171c", "#3a3d45") if dark else ("#1c1c1c", "#ffffff", "#d8d8d8")
    plt.rcParams.update({"text.color": fg, "axes.labelcolor": fg, "xtick.color": fg, "ytick.color": fg, "axes.edgecolor": grid,
                         "figure.facecolor": bg, "axes.facecolor": bg, "font.size": 9})
    jr = brain.get("journal") if brain else None
    has_tof = any(not math.isnan(v) for v in d["tof_min_m"]) or any(not math.isnan(v) for v in d["tof_center_min_m"])
    has_brain = jr is not None and bool(jr["t"])
    names = ["h", "m", "t", "c"] + (["tof"] if has_tof else []) + (["b"] if has_brain else []) + ["s", "l"]
    ratios = {"h": 3, "m": 1.1, "t": 2, "c": 2.4, "tof": 1.9, "b": 2.4, "s": 1.8, "l": 1.4}
    if size[1] == 9.0 and len(names) > 6:
        size = (size[0], 9.0 + 1.25 * (len(names) - 6))          # PNG: нові панелі додають висоти, а не стискають решту
    fig, axarr = plt.subplots(len(names), 1, figsize=size, sharex=True,
                              gridspec_kw={"height_ratios": [ratios[n] for n in names], "hspace": 0.12})
    axes = list(axarr)
    for n, ax_ in zip(names, axes):
        ax_._pg = n                                               # назва панелі: fit_y не чіпає смугу режимів і фіксує межі ToF
    ax = dict(zip(names, axes))
    t = d["t"]
    a_h, a_m, a_t, a_c, a_s, a_l = ax["h"], ax["m"], ax["t"], ax["c"], ax["s"], ax["l"]
    for ax_ in axes:
        ax_.grid(True, color=grid, lw=0.5)
        for sp in ("top", "right"):
            ax_.spines[sp].set_visible(False)

    # 1 висота
    a_h.plot(t, d["alt_height_m"], color="#2a78d6", lw=1.4, label="висота, м")
    tgt = [v * 0.001 if (not math.isnan(v) and int(d["mode_id"][i]) in (1, 2) and d["armed"][i] and not d["takeoff"][i]) else math.nan
           for i, v in enumerate(d["target_height_mm"])]
    a_h.plot(t, tgt, color="#1baf7a", lw=1.0, ls="--", label="ціль M1/M2, м")
    a_h.axhline(0.15, color=grid, lw=0.8, ls=":")
    a_h.text(0.005, 0.15, "0.15 м (передача керування)", va="bottom", fontsize=7, color=fg, transform=a_h.get_yaxis_transform())
    a_h.set_ylabel("висота, м")
    a_h.legend(loc="upper left", fontsize=7, frameon=False, ncol=2)

    # 2 режим / причини / lease
    a_m.set_yticks([])
    a_m.set_ylim(0, 1)
    for t0, t1, lab, col in segments(d):
        a_m.axvspan(t0, t1, ymin=0.05, ymax=0.62, color=col, alpha=0.85, lw=0)
        if t1 - t0 > 0.04 * (t[-1] - t[0]):
            a_m.text((t0 + t1) / 2, 0.33, lab, ha="center", va="center", fontsize=7, color="#101010", clip_on=True)
    for k, (te, r) in enumerate(reason_events(d)):
        for ax_ in (a_h, a_m):
            ax_.axvline(te, color=C_AUTOCAL if r.startswith("CAL_") else (C_TAKEOFF if "TAKEOFF" in r else (C_LEASE_EXP if r == "AUTO_LEASE_EXPIRED" else C_KILL)),
                        lw=0.8, ls=":")
        a_m.text(te, 0.68 + 0.14 * (k % 2), r.replace("TAKEOFF_", "TO_"), rotation=0, fontsize=6.5, va="bottom", ha="left", color=fg,
                 clip_on=True)                               # підписи через один на двох висотах: не злипаються
    for te, lab in lease_events(d):                           # LEASE+ / LEASE-: ESP у M5 = lease пройшов шлюз ESP
        for ax_ in axes:
            ax_.axvline(te, color=C_LEASE, lw=1.1, ls="-" if lab == "LEASE+" else "--", alpha=0.9)
        a_m.text(te, 0.02, lab, fontsize=6.5, va="bottom", ha="left", color=C_LEASE, clip_on=True, weight="bold")
    a_m.set_ylabel("режим")

    # 3 газ
    a_t.plot(t, d["crsf_t"], color="#eb6834", lw=1.3, label="газ: вихід ESP -> FC, мкс")
    a_t.plot(t, d["gp_thr_us"], color="#8f8f8f", lw=0.9, ls="--", label="газ відправника, мкс")
    hc = [v if (not math.isnan(v) and v > 0) else math.nan for v in d["hover_cal_pwm"]]
    a_t.plot(t, hc, color="#6250d6", lw=0.9, ls=":", label="hover_cal / seed, мкс")
    a_t.set_ylabel("газ, мкс")
    a_t.legend(loc="upper left", fontsize=7, frameon=False, ncol=3)

    # 4 R/P/Y
    cols = {"r": "#2a78d6", "p": "#1baf7a", "y": "#6250d6"}
    for key, name in (("crsf_r", "R"), ("crsf_p", "P"), ("crsf_y", "Y")):
        a_c.plot(t, d[key], color=cols[name.lower()], lw=1.0, label=f"{name} ESP -> FC")
    if brain is not None and brain["t"]:
        vt = [x for x, v in zip(brain["t"], brain["valid"]) if v]
        for key, name in (("r", "R"), ("p", "P"), ("y", "Y")):
            a_c.plot(vt, [x for x, v in zip(brain[key], brain["valid"]) if v], ls="none", marker=".", ms=2.5, color=cols[key],
                     alpha=0.55, label=f"{name} мозок (валідні lease)")
    a_c.axhline(1500, color=grid, lw=0.8)
    a_c.set_ylabel("R/P/Y, мкс")
    a_c.legend(loc="upper left", fontsize=6.5, frameon=False, ncol=3)

    # 5 ToF спереду
    if has_tof:
        a_f = ax["tof"]
        a_f.plot(t, d["tof_min_m"], color="#c0392b", lw=1.0, label="мін. по всій матриці, м")
        a_f.plot(t, d["tof_center_min_m"], color="#2a78d6", lw=1.3, label="мін. центральне вікно 4x4 (спереду), м")
        a_f.axhline(CLEAR_M, color="#c0392b", lw=0.8, ls="--")
        a_f.axhline(PROXIMITY_M, color="#6250d6", lw=0.8, ls=":")
        a_f.text(0.995, CLEAR_M, "0.95 м: зазор допуску AUTO", va="top", ha="right", fontsize=6.5, color="#c0392b", transform=a_f.get_yaxis_transform())
        a_f.text(0.005, PROXIMITY_M, "1.0 м: поріг близькості мережі", va="bottom", ha="left", fontsize=6.5, color="#6250d6", transform=a_f.get_yaxis_transform())
        a_f.set_ylabel("ToF спереду, м")
        a_f.legend(loc="upper right", fontsize=6.5, frameon=False, ncol=2)

    # 6 команди мозку (preview на кожному тику) + запит AUTO + lease
    if has_brain:
        a_b = ax["b"]
        a_b.axhspan(1500 - AGREE_RP, 1500 + AGREE_RP, color=grid, alpha=0.30, lw=0)
        a_b.axhline(1500 + AGREE_Y, color=grid, lw=0.7, ls="--")
        a_b.axhline(1500 - AGREE_Y, color=grid, lw=0.7, ls="--")
        a_b.axhline(1500, color=grid, lw=0.8)
        for s0, s1 in spans(jr["t"], jr["auto"]):
            a_b.axvspan(s0, s1 + 0.02, ymin=0.0, ymax=0.07, color="#7c4dcc", alpha=0.55, lw=0)     # смуга: пілот просить M5
        for s0, s1 in spans(jr["t"], jr["lease"]):
            a_b.axvspan(s0, s1 + 0.02, color="#1baf7a", alpha=0.20, lw=0)                         # фон: lease видано мозком
        for key, name in (("r", "R"), ("p", "P"), ("y", "Y")):
            a_b.plot(jr["t"], jr[key], color=cols[key], lw=0.9, label=f"{name} мозок (preview)")
        a_b.set_ylabel("мозок R/P/Y, мкс")
        a_b.text(0.995, 0.97, "сіра смуга = межі узгодження моста (R/P ±35, Y ±20 мкс); фіолетова смужка = пілот просить M5; зелений фон = lease видано",
                 transform=a_b.transAxes, ha="right", va="top", fontsize=6.2, color=fg)
        a_b.legend(loc="upper left", fontsize=6.5, frameon=False, ncol=3)

    # 7 вік сенсорів
    a_s.plot(t, d["tof_age_ms"], color="#c0392b", lw=1.0, label="ToF 8x8 (VL53L5CX), мс")
    a_s.plot(t, d["flow_age_ms"], color="#1baf7a", lw=1.0, label="потік (PMW3901), мс")
    a_s.plot(t, d["alt_age_ms"], color="#2a78d6", lw=1.0, label="висотомір (VL53L0X), мс")
    a_s.axhline(100, color="#c0392b", lw=0.6, ls=":")
    a_s.axhline(40, color="#1baf7a", lw=0.6, ls=":")
    a_s.set_ylabel("вік, мс")
    a_s.legend(loc="upper left", fontsize=6.5, frameon=False, ncol=3)

    # 8 зв'язок
    a_l.plot(t, d["rc_gap_ms"], color="#8f8f8f", lw=0.8, label="rc_gap, мс")
    a_l.plot(t, d["max_rc_gap_1s_ms"], color="#d4b000", lw=0.8, label="max за 1 с")
    a_l.axhline(200, color=C_HOLD, lw=0.6, ls=":")
    a_l.set_ylabel("RC, мс")
    a_l.set_xlabel("час від першого кадру CSV, с")
    a_l.legend(loc="upper left", fontsize=6.5, frameon=False, ncol=2)

    art = {"cursors": [ax_.axvline(t[0], color=fg, lw=1.0) for ax_ in axes], "fg": fg, "bg": bg, "names": names}
    art["hud"] = fig.text(0.012, 0.985, "", va="top", ha="left", fontsize=15, family="monospace", color=fg, weight="bold")
    return fig, axes, art


def hud_text(d: dict, i: int) -> str:
    def v(key, fmt):
        x = d[key][i]
        return "-" if math.isnan(x) else fmt.format(x)
    lab = "KILL" if d["kill"][i] else ("DISARM" if not d["armed"][i] else ("AUTOCAL" if d["autocal"][i] else "TAKEOFF" if d["takeoff"][i] else ("RC HOLD" if d["rc_hold"][i] else d["mode"][i])))
    tof = d["tof_center_min_m"][i]
    tof_txt = "" if math.isnan(tof) else f"  ToF={tof:4.2f} м"
    return f"{lab:<9} {d['reason'][i]:<24} z={v('alt_height_m', '{:4.2f}')} м  газ={v('crsf_t', '{:4.0f}')}{tof_txt}  t={d['t'][i]:6.1f} с"


def fit_y(axes, x0: float, x1: float) -> None:
    """Вісь Y за даними, що потрапили у вікно [x0, x1] (matplotlib бере весь ряд, і викид поза вікном стискає графік).
    Смугу режимів не чіпаємо; ToF має фіксовані межі; панель мозку завжди містить межі узгодження 1500 ± 60 мкс."""
    for ax in axes:
        name = getattr(ax, "_pg", "")
        if name == "m":
            continue
        if name == "tof":
            ax.set_ylim(0.0, 3.6)
            continue
        lo, hi = math.inf, -math.inf
        for ln in ax.lines:
            xs, ys = ln.get_xdata(), ln.get_ydata()
            if len(xs) < 2:
                continue                                   # axhline / axvline: два службові пункти, не дані
            for x, y in zip(xs, ys):
                if x0 <= x <= x1 and not math.isnan(y):
                    lo, hi = min(lo, y), max(hi, y)
        if lo > hi:
            continue
        if name == "b":
            lo, hi = min(lo, 1500 - 60), max(hi, 1500 + 60)
        pad = max(0.08 * (hi - lo), 0.02 * max(abs(hi), abs(lo), 1.0))
        ax.set_ylim(lo - pad, hi + pad)
    axes[0].set_ylim(bottom=min(axes[0].get_ylim()[0], -0.02))


def render_png(d: dict, brain: dict | None, out: Path, t0: float | None, t1: float | None) -> Path:
    fig, axes, _ = build_figure(d, brain, dark=False)
    x0 = t0 if t0 is not None else d["t"][0]
    x1 = t1 if t1 is not None else d["t"][-1]
    axes[0].set_xlim(x0, x1)
    fit_y(axes, x0, x1)
    fig.savefig(out, dpi=110)                             # без bbox_inches="tight": розмір фіксований, підписи поза вікном обрізані
    return out


def render_mp4(d: dict, brain: dict | None, out: Path, t0: float, t1: float, fps: int, window: float) -> Path:
    import bisect
    mpl, plt = _import_mpl()
    import matplotlib.animation as animation
    if not animation.writers.is_available("ffmpeg"):
        sys.exit("ffmpeg недоступний для matplotlib (sudo pacman -S ffmpeg)")
    fig, axes, art = build_figure(d, brain, dark=True, size=(12.8, 7.2))
    fit_y(axes, t0, t1)                                    # Y фіксована за весь експортований відрізок: вісі в кадрі не стрибають
    writer = animation.FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "20"])
    n = max(1, int(round((t1 - t0) * fps)))
    with writer.saving(fig, str(out), dpi=100):
        for k in range(n + 1):
            now = t0 + k / fps
            lo = max(d["t"][0], now - window * 0.75)
            for ax in axes:
                ax.set_xlim(lo, lo + window)
            for c in art["cursors"]:
                c.set_xdata([now, now])
            i = min(max(bisect.bisect_left(d["t"], now), 0), d["n"] - 1)
            art["hud"].set_text(hud_text(d, i))
            writer.grab_frame()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--link", type=Path, default=None,
                    help="каталог runner (--journal-dir), session.cfraw або session.json.gz з edge/flight_link; поруч беруться обидва файли, якщо є")
    ap.add_argument("--out", type=Path, default=None, help="префікс виходу (default: поряд з CSV)")
    ap.add_argument("--t0", type=float, default=None, help="початок вікна, с від першого кадру CSV")
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--mp4", action="store_true", help="зробити ще й відео")
    ap.add_argument("--no-png", action="store_true")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--window", type=float, default=15.0, help="ширина вікна відео, с")
    args = ap.parse_args(argv)

    d = load_csv(args.csv)
    brain = load_link(args.link, d) if args.link else None
    out = args.out or args.csv.with_suffix("")
    t0 = d["t"][0] if args.t0 is None else args.t0
    t1 = d["t"][-1] if args.t1 is None else args.t1
    for line in summary(d, brain):
        print(line)
    if not args.no_png:
        print("PNG :", render_png(d, brain, Path(str(out) + "_gym.png"), args.t0, args.t1))
    if args.mp4:
        print("MP4 :", render_mp4(d, brain, Path(str(out) + "_gym.mp4"), t0, t1, args.fps, args.window))
    return 0


if __name__ == "__main__":
    sys.exit(main())
