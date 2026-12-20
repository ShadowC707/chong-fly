#!/usr/bin/env python3
"""chong-fly: графіки польотного логу (оберти моторів vs геймпад).

Читає CSV з gpw70_udp_sender.py --log (або flight_logger.py) і будує PNG:
  1. Стіки геймпада (або, якщо їх немає в CSV, канали, що пішли в Betaflight)
  2. Натиснуті кнопки (A, B, X, Y, LB, Back, Start, RT) + KILL
  3. Зв'язок Wi-Fi / RC: rc_gap_ms (і max за 1 с), RSSI (dBm) та події link-loss
  4. Команда на кожен мотор (MSP_MOTOR)
  5. Оберти кожного мотора (RPM)
  6. Відхилення команди кожного мотора від середньої, %  <- слабкий мотор тут видно найкраще:
     Betaflight доливає йому газу, щоб утримати горизонт
  7. Відхилення RPM від середнього, %
  8. Нахил (roll/pitch) і напруга батареї

Запуск:
  python3 tools/bench/plot_flight.py logs/flight_XXXX.csv
  python3 tools/bench/plot_flight.py logs/flight_XXXX.csv --show      # ще й вікно з зумом
  python3 tools/bench/plot_flight.py logs/flight_XXXX.csv --t0 5 --t1 40

Якщо немає matplotlib:  sudo pacman -S python-matplotlib
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

# Нумерація Betaflight -> положення на рамі (quad X, props out)
MOTORS = {
    1: ("RR", "задній правий", "#2a78d6", "-"),
    2: ("FR", "передній правий", "#1baf7a", "--"),
    3: ("RL", "задній лівий", "#eb6834", "-"),
    4: ("FL", "передній лівий", "#6250d6", ":"),
}
# GPW70, перевірено через --inspect
BUTTONS = {0: "A (M1)", 1: "B (M2)", 3: "X (M3)", 4: "Y (M4)", 9: "LB", 10: "Back (KILL)", 11: "Start (M0)"}
MIN_RPM = 500          # нижче — мотор стоїть / телеметрії немає
DEV_FLAG_PCT = 8.0     # поріг "проблемного" мотора для підсумку


def fnum(v, default=math.nan):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"{path}: порожній CSV (0 кадрів) — телеметрія не дійшла.")
    return rows


def col(rows, name):
    return [fnum(r.get(name)) for r in rows]


def has(rows, name):
    return name in rows[0] and any(r.get(name) not in ("", None) for r in rows)


def held_buttons(r) -> set[int]:
    raw = (r.get("gp_btns") or "").strip()
    if not raw:
        return set()
    out = set()
    for tok in raw.replace(";", "|").replace(",", "|").split("|"):
        tok = tok.strip()
        if tok.isdigit():
            out.add(int(tok))
    return out


def spans(t, mask):
    """[(t_start, t_end)] для неперервних ділянок, де mask істинний."""
    res, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = t[i]
        elif not m and start is not None:
            res.append((start, t[i]))
            start = None
    if start is not None:
        res.append((start, t[-1]))
    return res


def deviations(rows, key_fmt, valid):
    """Відхилення кожного мотора від середнього по 4 моторах, %, лише в valid-кадрах."""
    dev = {m: [] for m in MOTORS}
    for i, r in enumerate(rows):
        vals = {m: fnum(r.get(key_fmt.format(m))) for m in MOTORS}
        ok = valid[i] and all(not math.isnan(v) and v > 0 for v in vals.values())
        mean = sum(vals.values()) / 4 if ok else math.nan
        for m in MOTORS:
            dev[m].append((vals[m] / mean - 1) * 100 if ok and mean > 0 else math.nan)
    return dev


def detect_link_loss_indices(rows: list[dict]) -> tuple[list[int], list[int]]:
    """Повертає (усі події link-loss, події під час ARM) за індексами рядків."""
    all_ev, arm_ev = [], []
    has_tot = has(rows, "link_loss_total")
    has_arm = has(rows, "link_loss_while_armed")
    for i in range(1, len(rows)):
        prev_r, cur_r = rows[i - 1], rows[i]
        if has_tot:
            dtot = fnum(cur_r.get("link_loss_total"), 0) - fnum(prev_r.get("link_loss_total"), 0)
            darm = (
                fnum(cur_r.get("link_loss_while_armed"), 0) - fnum(prev_r.get("link_loss_while_armed"), 0)
                if has_arm else 0
            )
            if dtot > 0:
                all_ev.append(i)
                if darm > 0:
                    arm_ev.append(i)
        else:
            # Fallback для старих CSV без лічильника link_loss_total
            prev_arm = fnum(prev_r.get("armed"), 0) > 0
            cur_arm = fnum(cur_r.get("armed"), 0) > 0
            if cur_r.get("reason") == "LINK_LOSS_DISARM" and (
                prev_r.get("reason") != "LINK_LOSS_DISARM" or (prev_arm and not cur_arm)
            ):
                all_ev.append(i)
                if prev_arm:
                    arm_ev.append(i)
    return all_ev, arm_ev


def link_summary(rows: list[dict], rc_gaps: list[float], loss_idx: list[int], loss_arm_idx: list[int]):
    print("\n=== Підсумок по зв'язку Wi-Fi / RC ===")
    valid_gaps = [g for g in rc_gaps if not math.isnan(g)]
    max_gap_col = max([fnum(r.get("max_rc_gap_ms"), math.nan) for r in rows], default=math.nan)
    max_gap = max_gap_col if not math.isnan(max_gap_col) else (max(valid_gaps) if valid_gaps else math.nan)
    tot_end = (
        int(fnum(rows[-1].get("link_loss_total"), 0))
        if has(rows, "link_loss_total") else len(loss_idx)
    )
    arm_end = (
        int(fnum(rows[-1].get("link_loss_while_armed"), 0))
        if has(rows, "link_loss_while_armed") else len(loss_arm_idx)
    )
    rssis = [
        fnum(r.get("wifi_rssi_dbm")) for r in rows
        if not math.isnan(fnum(r.get("wifi_rssi_dbm"))) and fnum(r.get("wifi_rssi_dbm")) > -127
    ]
    rssi_str = f"середній {sum(rssis)/len(rssis):.1f} dBm, мін {min(rssis):.0f} dBm" if rssis else "N/A"
    print(
        f"link_loss_total={tot_end} (у вікні: {len(loss_idx)}), "
        f"link_loss_while_armed={arm_end} (у вікні: {len(loss_arm_idx)}) | "
        f"max_rc_gap_ms={max_gap:.0f} мс | RSSI: {rssi_str}"
    )
    if has(rows, "uptime_s"):
        up0, up1 = fnum(rows[0].get("uptime_s")), fnum(rows[-1].get("uptime_s"))
        ups = [fnum(r.get("uptime_ms"), fnum(r.get("uptime_s")) * 1000.0) for r in rows]
        mono = all(b >= a for a, b in zip(ups, ups[1:]) if not (math.isnan(a) or math.isnan(b)))
        b0 = int(fnum(rows[0].get("boot_count"), 0)) if has(rows, "boot_count") else 0
        b1 = int(fnum(rows[-1].get("boot_count"), 0)) if has(rows, "boot_count") else 0
        rst = rows[-1].get("reset_reason") or "N/A"
        print(
            f"ESP uptime: {up0:.2f} -> {up1:.2f} с ({'монотонно' if mono else 'БУВ СКИД!'}), "
            f"boot_count: {b0} -> {b1}, reset_reason={rst}"
        )


def summary(rows, t, valid, cmd_dev, rpm_dev):
    print("\n=== Підсумок по моторах (лише заармлено, усі RPM > %d) ===" % MIN_RPM)
    n = sum(valid)
    print(f"Кадрів у підсумку: {n} з {len(rows)}")
    if n == 0:
        print("Немає кадрів з armed=1 і живими RPM — нема що аналізувати.")
        return
    print(f"{'мотор':<20}{'команда µs':>11}{'RPM':>8}{'Δкоманда':>10}{'ΔRPM':>8}  висновок")
    for m, (code, name, *_ ) in MOTORS.items():
        cmd = [fnum(rows[i].get(f"m{m}")) for i in range(len(rows)) if valid[i]]
        rpm = [fnum(rows[i].get(f"rpm{m}")) for i in range(len(rows)) if valid[i]]
        dc = [v for v in cmd_dev[m] if not math.isnan(v)]
        dr = [v for v in rpm_dev[m] if not math.isnan(v)]
        avg = lambda xs: sum(xs) / len(xs) if xs else math.nan
        dcm, drm = avg(dc), avg(dr)
        verdict = ""
        if dcm > DEV_FLAG_PCT / 2 and drm < 1:
            verdict = "<- Betaflight доливає газу, а обертів не додається: слабкий мотор/тертя"
        elif drm < -DEV_FLAG_PCT:
            verdict = "<- відстає по обертах"
        print(f"M{m} {code} {name:<14}{avg(cmd):>9.0f}{avg(rpm):>9.0f}{dcm:>+9.1f}%{drm:>+7.1f}%  {verdict}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out", type=Path, help="PNG (за замовчуванням поруч з CSV)")
    ap.add_argument("--t0", type=float, default=None, help="початок вікна, с")
    ap.add_argument("--t1", type=float, default=None, help="кінець вікна, с")
    ap.add_argument("--show", action="store_true", help="відкрити інтерактивне вікно")
    args = ap.parse_args()

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = load(args.csv)
    tcol = "host_ts_s" if has(rows, "host_ts_s") else "esp_ts_us"
    traw = col(rows, tcol)
    scale = 1.0 if tcol == "host_ts_s" else 1e-6
    t = [(v - traw[0]) * scale for v in traw]
    keep = [i for i, x in enumerate(t)
            if (args.t0 is None or x >= args.t0) and (args.t1 is None or x <= args.t1)]
    rows = [rows[i] for i in keep]
    t = [t[i] for i in keep]
    if not rows:
        sys.exit("У заданому вікні немає кадрів.")

    armed = [fnum(r.get("armed"), 0) > 0 for r in rows]
    valid = [armed[i] and all(fnum(rows[i].get(f"rpm{m}"), 0) > MIN_RPM for m in MOTORS)
             for i in range(len(rows))]
    cmd_dev = deviations(rows, "m{}", valid)
    rpm_dev = deviations(rows, "rpm{}", valid)
    loss_idx, loss_arm_idx = detect_link_loss_indices(rows)
    if has(rows, "rc_gap_ms"):
        rc_gaps = col(rows, "rc_gap_ms")
        gap_label = "rc_gap_ms (інтервал/вік RC)"
    else:
        rc_gaps = [0.0] + [max(0.0, (t[i] - t[i - 1]) * 1000.0) for i in range(1, len(t))]
        gap_label = "Δt телеметрії, мс (rc_gap_ms відсутній у старому CSV)"

    fig, ax = plt.subplots(8, 1, figsize=(14, 21.5), sharex=True,
                           gridspec_kw={"height_ratios": [1.3, 0.9, 1.15, 1.2, 1.2, 1.1, 1.1, 1.0]})
    fig.suptitle(f"chong-fly — {args.csv.name}", fontsize=14)

    def shade(a):
        for s, e in spans(t, armed):
            a.axvspan(s, e, color="#eb6834", alpha=0.06, lw=0)
        if has(rows, "kill_latched"):
            for s, e in spans(t, [fnum(r.get("kill_latched"), 0) > 0 for r in rows]):
                a.axvspan(s, e, color="#e34948", alpha=0.12, lw=0)
        a.grid(True, color="#e1e0d9", lw=0.8)
        a.set_axisbelow(True)

    # 1. Стіки
    a = ax[0]
    if has(rows, "gp_thr_us"):
        src, title = "gp_{}_us", "Стіки геймпада (µs)"
    else:
        src, title = "crsf_{}", "Канали в Betaflight (стіків геймпада в CSV немає)"
    names = {"thr": "газ", "yaw": "yaw (лівий ↔)", "pitch": "pitch (правий ↕)", "roll": "roll (правий ↔)"}
    short = {"thr": "t", "yaw": "y", "pitch": "p", "roll": "r"}
    for k, c, ls in [("thr", "#0b0b0b", "-"), ("yaw", "#eda100", "--"),
                     ("pitch", "#e87ba4", "-."), ("roll", "#008300", ":")]:
        key = src.format(k) if src.startswith("gp_") else src.format(short[k])
        if has(rows, key):
            a.plot(t, col(rows, key), c=c, ls=ls, lw=1.6, label=names[k])
    if has(rows, "crsf_t") and src.startswith("gp_"):
        a.plot(t, col(rows, "crsf_t"), c="#898781", lw=1.2, alpha=0.8, label="газ після ESP (slew)")
    for idx in loss_idx:
        a.axvline(t[idx], c="#e34948", lw=1.0, ls="--", alpha=0.55)
    a.set_ylim(950, 2050)
    a.set_title(title, loc="left")
    a.legend(loc="upper right", ncol=5, fontsize=9)
    shade(a)

    # 2. Кнопки
    a = ax[1]
    labels = []
    y = 0
    if has(rows, "gp_btns") or has(rows, "gp_rt"):
        btn_sets = [held_buttons(r) for r in rows]
        rows_btn = list(BUTTONS.items())
        for num, name in rows_btn:
            for s, e in spans(t, [num in b for b in btn_sets]):
                a.broken_barh([(s, max(e - s, 0.04))], (y - 0.35, 0.7), color="#2a78d6")
            labels.append(name)
            y += 1
        if has(rows, "gp_rt"):
            for s, e in spans(t, [fnum(r.get("gp_rt"), 0) > 0 for r in rows]):
                a.broken_barh([(s, max(e - s, 0.04))], (y - 0.35, 0.7), color="#eb6834")
            labels.append("RT (ARM)")
            y += 1
    for s, e in spans(t, armed):
        a.broken_barh([(s, e - s)], (y - 0.35, 0.7), color="#1baf7a")
    labels.append("заармлено")
    y += 1
    a.set_yticks(range(len(labels)), labels, fontsize=9)
    a.set_ylim(-0.7, len(labels) - 0.3)
    a.set_title("Кнопки (синє — затиснута) і стан ARM; червоний фон — KILL", loc="left")
    # підписи режимів
    if has(rows, "mode"):
        last = None
        for i, r in enumerate(rows):
            if r.get("mode") != last:
                a.axvline(t[i], c="#898781", lw=0.8, ls="--")
                a.text(t[i], len(labels) - 0.4, f" {r.get('mode')}", fontsize=8, va="top", color="#52514e")
                last = r.get("mode")
    shade(a)

    # 3. Панель зв'язку: rc_gap_ms, RSSI та події link-loss
    a = ax[2]
    a.plot(t, rc_gaps, c="#d95f02", lw=1.4, label=gap_label)
    if has(rows, "max_rc_gap_1s_ms"):
        a.plot(t, col(rows, "max_rc_gap_1s_ms"), c="#7570b3", lw=1.1, ls="--", alpha=0.8, label="max rc_gap за 1 с")
    valid_gaps = [g for g in rc_gaps if not math.isnan(g)]
    peak_gap = max(valid_gaps) if valid_gaps else 25.0
    if peak_gap >= 80.0 or loss_idx:
        a.axhline(200.0, c="#e34948", lw=1.1, ls=":", label="поріг watchdog (200 мс)")
        a.set_ylim(0, max(230.0, peak_gap * 1.12))
    else:
        a.axhline(100.0, c="#eda100", lw=1.0, ls=":", label="цільова межа (<100 мс)")
        a.set_ylim(0, max(110.0, peak_gap * 1.25))
    for k_ev, idx in enumerate(loss_idx):
        is_arm_ev = idx in loss_arm_idx
        lbl = f"link-loss ({len(loss_idx)} всього, {len(loss_arm_idx)} в ARM)" if k_ev == 0 else None
        a.axvline(t[idx], c="#e34948", lw=1.6 if is_arm_ev else 1.2, ls="--", alpha=0.9, label=lbl)
    a.set_ylabel("мс")
    a.legend(loc="upper left", ncol=3, fontsize=9)
    shade(a)
    if has(rows, "wifi_rssi_dbm"):
        rssi_vals = [
            v if (not math.isnan(v) and v > -127) else math.nan
            for v in col(rows, "wifi_rssi_dbm")
        ]
        if any(not math.isnan(v) for v in rssi_vals):
            b_rf = a.twinx()
            b_rf.plot(t, rssi_vals, c="#2a78d6", lw=1.2, alpha=0.85, label="RSSI, dBm")
            b_rf.set_ylabel("RSSI, dBm", color="#2a78d6")
            b_rf.legend(loc="upper right", fontsize=9)
    a.set_title("Зв'язок Wi-Fi / RC: інтервал пакетів rc_gap_ms, RSSI та події link-loss", loc="left")

    def motor_lines(a, key_fmt, ylabel, data=None):
        for m, (code, name, c, ls) in MOTORS.items():
            ys = data[m] if data else col(rows, key_fmt.format(m))
            a.plot(t, ys, c=c, ls=ls, lw=2.4 if code == "RL" else 1.5,
                   label=f"M{m} {code} ({name})", drawstyle="steps-post" if not data else "default")
        a.set_ylabel(ylabel)
        a.legend(loc="lower right", ncol=4, fontsize=9)
        shade(a)

    motor_lines(ax[3], "m{}", "µs")
    ax[3].set_title("Команда на мотори від Betaflight (MSP_MOTOR)", loc="left")
    motor_lines(ax[4], "rpm{}", "RPM")
    ax[4].set_title("Оберти моторів (DShot telemetry, ~10 Гц)", loc="left")
    motor_lines(ax[5], None, "%", cmd_dev)
    ax[5].axhline(0, c="#c3c2b7", lw=1)
    ax[5].set_title("Команда мотора відносно середньої, % (вище нуля = Betaflight його «доганяє»)", loc="left")
    motor_lines(ax[6], None, "%", rpm_dev)
    ax[6].axhline(0, c="#c3c2b7", lw=1)
    ax[6].set_title("RPM мотора відносно середнього, %", loc="left")

    # 8. Нахил і батарея
    a = ax[7]
    a.plot(t, col(rows, "roll_deg"), c="#008300", lw=1.5, label="roll, ° (+ вправо)")
    a.plot(t, col(rows, "pitch_deg"), c="#e87ba4", ls="-.", lw=1.5, label="pitch, ° (+ носом вниз)")
    a.axhline(0, c="#c3c2b7", lw=1)
    a.set_ylabel("°")
    a.legend(loc="upper left", fontsize=9)
    shade(a)
    if has(rows, "vbat_v"):
        b = a.twinx()  # окрема шкала тільки для напруги, підписана
        b.plot(t, col(rows, "vbat_v"), c="#898781", lw=1.2, label="VBAT, В")
        b.set_ylabel("VBAT, В", color="#52514e")
        b.legend(loc="upper right", fontsize=9)
    a.set_title("Нахил і напруга батареї", loc="left")
    a.set_xlabel("час, с")

    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out = args.out or args.csv.with_suffix(".png")
    fig.savefig(out, dpi=110)
    print(f"Графік: {out}")
    link_summary(rows, rc_gaps, loss_idx, loss_arm_idx)
    summary(rows, t, valid, cmd_dev, rpm_dev)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
