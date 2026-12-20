#!/usr/bin/env python3
"""
Wi-Fi / RC link test report: ESP-side rc_gap + sender-side tx_gap + ping RTT on ONE time axis.

Inputs
  * flight CSV from `gpw70_udp_sender.py --no-gamepad --log` (needs host_epoch_s, rc_gap_ms,
    max_rc_gap_1s_ms, link_loss_total, tx_gap_ms; wifi_rssi_dbm / boot_count / uptime_ms optional)
  * optional `ping -D -O -n -i 0.02 192.168.4.1` log (epoch timestamps, `no answer yet` lines)
  * optional wifi monitor CSV `epoch,scanning,rssi_dbm,tx_kbps` (iwctl polling) -> scan spans

How to read it
  rc_gap  = silence between RC packets as the ESP saw it (Wi-Fi + sender).
  tx_gap  = interval between the sender's own sends (sender-only, monotonic clock).
  => rc_gap spike WITH a tx_gap spike  = the sender/laptop stalled.
     rc_gap spike WITHOUT tx_gap spike = packets were delayed/lost in Wi-Fi (see ping + scan spans).

Criteria (first --warmup seconds are not counted):
  link_loss_total in session == 0, rc_gap max < 150 ms, rc_gap episodes > 100 ms <= 2, tx_gap max < 40 ms

Usage:
  python3 tools/bench/plot_link.py logs/link_test.csv --ping logs/link_test_ping.log \
      [--wifi-log logs/link_test_wifi.csv] [--warmup 30] [--out logs/link_test.png] [--json report.json]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

PING_REPLY = re.compile(r"^\[(?P<ts>\d+(?:\.\d+)?)\]\s+\d+ bytes from \S+: icmp_seq=(?P<seq>\d+).*?time=(?P<rtt>[\d.]+)\s*ms")
PING_NOANS = re.compile(r"^\[(?P<ts>\d+(?:\.\d+)?)\]\s+no answer yet for icmp_seq=(?P<seq>\d+)")

DEFAULT_LIMITS = {
    "link_loss_total": 0,      # watchdog trips after warm-up (whole-session value is reported too)
    "rc_gap_max_ms": 150.0,    # strictly below
    "rc_gap_episodes_over_100ms": 2,   # at most
    "tx_gap_max_ms": 40.0,     # strictly below
}


def pct(vals: list[float], q: float) -> float:
    if not vals:
        return math.nan
    s = sorted(vals)
    k = (len(s) - 1) * q
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def parse_ping_log(text: str) -> dict[str, Any]:
    """Parse `ping -D -O -n` output -> replies [{t, seq, rtt_ms}], lost [{t, seq}] (never answered)."""
    replies: dict[int, dict[str, float]] = {}
    noans: dict[int, float] = {}
    for line in text.splitlines():
        m = PING_REPLY.match(line)
        if m:
            replies[int(m["seq"])] = {"t": float(m["ts"]), "seq": int(m["seq"]), "rtt_ms": float(m["rtt"])}
            continue
        m = PING_NOANS.match(line)
        if m:
            noans.setdefault(int(m["seq"]), float(m["ts"]))
    # `no answer yet` is printed when a reply is late; a late reply may still arrive -> only seqs
    # that never got a reply count as lost.
    lost = [{"t": t, "seq": s} for s, t in sorted(noans.items()) if s not in replies]
    return {"replies": [replies[s] for s in sorted(replies)], "lost": lost}


def count_episodes(times: list[float], values: list[float], threshold: float) -> list[float]:
    """Start times of runs of consecutive samples with value > threshold (one entry per episode)."""
    starts, active = [], False
    for t, v in zip(times, values):
        over = (not math.isnan(v)) and v > threshold
        if over and not active:
            starts.append(t)
        active = over
    return starts


def _f(row: dict, key: str, default: float = math.nan) -> float:
    v = row.get(key, "")
    if v in ("", None):
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def load_flight_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def evaluate_link(
    rows: list[dict],
    ping: dict[str, Any] | None = None,
    warmup_s: float = 30.0,
    limits: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate the 5-minute link test. `t=0` is the first telemetry row (host_epoch_s)."""
    lim = {**DEFAULT_LIMITS, **(limits or {})}
    if not rows:
        return {"ok": False, "error": "no rows"}
    t0 = _f(rows[0], "host_epoch_s")
    t = [_f(r, "host_epoch_s") - t0 for r in rows]
    post_idx = [i for i, ti in enumerate(t) if ti >= warmup_s]
    post_1s_idx = [i for i, ti in enumerate(t) if ti >= warmup_s + 1.0]  # 1 s window must not hold warm-up

    def col(key: str, idx: list[int]) -> list[float]:
        return [_f(rows[i], key) for i in idx]

    rc_gap_post_raw = col("rc_gap_ms", post_idx)
    rc_gap_post = [v for v in rc_gap_post_raw if not math.isnan(v)]
    rc_1s_post = [v for v in col("max_rc_gap_1s_ms", post_1s_idx) if not math.isnan(v)]
    tx_post = [v for v in col("tx_gap_ms", post_idx) if not math.isnan(v)]
    tx_all = [v for v in (_f(r, "tx_gap_ms") for r in rows) if not math.isnan(v)]
    rc_max = max(rc_gap_post + rc_1s_post) if (rc_gap_post or rc_1s_post) else math.nan
    ep = count_episodes([t[i] for i in post_idx], rc_gap_post_raw, 100.0)

    loss_first = _f(rows[0], "link_loss_total", 0.0)
    loss_last = _f(rows[-1], "link_loss_total", 0.0)
    pre = [i for i, ti in enumerate(t) if ti < warmup_s]
    loss_at_warmup = _f(rows[pre[-1]], "link_loss_total", loss_first) if pre else loss_first
    loss_whole = int(loss_last - loss_first)
    loss_post = int(loss_last - loss_at_warmup)

    boots = [_f(r, "boot_count") for r in rows if not math.isnan(_f(r, "boot_count"))]
    ups = [_f(r, "uptime_ms") for r in rows if not math.isnan(_f(r, "uptime_ms"))]
    reboot = bool(boots and boots[-1] != boots[0]) or any(b < a for a, b in zip(ups, ups[1:]))
    rssi = [v for v in (_f(r, "wifi_rssi_dbm") for r in rows) if not math.isnan(v) and v > -127]
    duration = t[-1] if t else 0.0

    out: dict[str, Any] = {
        "frames": len(rows),
        "duration_s": round(duration, 1),
        "telemetry_rate_hz": round((len(rows) - 1) / duration, 1) if duration > 0 else None,
        "warmup_s": warmup_s,
        "frames_after_warmup": len(post_idx),
        "reboot_detected": reboot,
        "rssi_dbm": {"mean": round(statistics.mean(rssi), 1), "min": min(rssi)} if rssi else None,
        "link_loss_total_whole_session": loss_whole,
        "link_loss_total_after_warmup": loss_post,
        "rc_gap_ms_after_warmup": {
            "max_per_tick": max(rc_gap_post) if rc_gap_post else None,
            "max_rolling_1s": max(rc_1s_post) if rc_1s_post else None,
            "p95": round(pct(rc_gap_post, 0.95), 1) if rc_gap_post else None,
            "episodes_over_100ms_at": [round(x, 1) for x in ep],
        },
        "tx_gap_ms": {
            "max_after_warmup": round(max(tx_post), 2) if tx_post else None,
            "max_whole_run": round(max(tx_all), 2) if tx_all else None,
            "p99_after_warmup": round(pct(tx_post, 0.99), 2) if tx_post else None,
        },
    }
    if ping is not None:
        rep = [r for r in ping["replies"] if r["t"] - t0 >= warmup_s]
        lost = [x for x in ping["lost"] if x["t"] - t0 >= warmup_s]
        rtts = [r["rtt_ms"] for r in rep]
        sent = len(rep) + len(lost)
        out["ping_after_warmup"] = {
            "sent": sent,
            "lost": len(lost),
            "loss_pct": round(100.0 * len(lost) / sent, 2) if sent else None,
            "rtt_ms_p50": round(pct(rtts, 0.5), 2) if rtts else None,
            "rtt_ms_p95": round(pct(rtts, 0.95), 2) if rtts else None,
            "rtt_ms_p99": round(pct(rtts, 0.99), 2) if rtts else None,
            "rtt_ms_max": round(max(rtts), 2) if rtts else None,
            "rtt_over_50ms": sum(1 for v in rtts if v > 50.0),
        }

    crit = {
        "link_loss_total": {"value": loss_post, "limit": f"== {lim['link_loss_total']}",
                            "pass": loss_post == lim["link_loss_total"],
                            "note": f"whole session (incl. warm-up) = {loss_whole}"},
        "rc_gap_max_ms": {"value": None if math.isnan(rc_max) else rc_max, "limit": f"< {lim['rc_gap_max_ms']}",
                          "pass": (not math.isnan(rc_max)) and rc_max < lim["rc_gap_max_ms"]},
        "rc_gap_episodes_over_100ms": {"value": len(ep), "limit": f"<= {lim['rc_gap_episodes_over_100ms']}",
                                       "pass": len(ep) <= lim["rc_gap_episodes_over_100ms"]},
        "tx_gap_max_ms": {"value": out["tx_gap_ms"]["max_after_warmup"], "limit": f"< {lim['tx_gap_max_ms']}",
                          "pass": bool(tx_post) and max(tx_post) < lim["tx_gap_max_ms"]},
        "no_reboot": {"value": not reboot, "limit": "True", "pass": not reboot},
    }
    out["criteria"] = crit
    out["ok"] = all(c["pass"] for c in crit.values()) and bool(post_idx)
    return out


def load_wifi_log(path: Path) -> list[dict[str, float]]:
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                rows.append({"t": float(r["epoch"]), "scanning": int(r["scanning"]),
                             "rssi": float(r["rssi_dbm"]) if r.get("rssi_dbm") else math.nan})
            except (KeyError, ValueError):
                continue
    return rows


def plot_link(rows: list[dict], ping: dict[str, Any] | None, wifi: list[dict] | None,
              warmup_s: float, report: dict[str, Any], out_png: Path, title: str = "") -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t0 = _f(rows[0], "host_epoch_s")
    t = [_f(r, "host_epoch_s") - t0 for r in rows]
    rc = [_f(r, "rc_gap_ms") for r in rows]
    rc1 = [_f(r, "max_rc_gap_1s_ms") for r in rows]
    tx_t = [ti for ti, r in zip(t, rows) if not math.isnan(_f(r, "tx_gap_ms"))]
    tx = [_f(r, "tx_gap_ms") for r in rows if not math.isnan(_f(r, "tx_gap_ms"))]
    loss = [_f(r, "link_loss_total", 0.0) for r in rows]
    loss_ev = [t[i] for i in range(1, len(rows)) if loss[i] > loss[i - 1]]

    fig, (a, b) = plt.subplots(2, 1, figsize=(15, 9), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle(title or "chong-fly Wi-Fi/RC link test", fontsize=13)

    a.plot(t, rc, c="#d95f02", lw=1.2, label="rc_gap_ms (ESP: silence between RC packets)")
    a.plot(t, rc1, c="#7570b3", lw=0.9, ls="--", alpha=0.7, label="max rc_gap, rolling 1 s (ESP)")
    a.plot(tx_t, tx, c="#1b9e77", lw=1.0, label="tx_gap_ms (sender: interval between own sends)")
    if ping is not None and ping["replies"]:
        a.plot([r["t"] - t0 for r in ping["replies"]], [r["rtt_ms"] for r in ping["replies"]],
               c="#2a78d6", lw=0.5, marker=".", ms=2, alpha=0.6, label="ping RTT ms (20 ms interval)")
        if ping["lost"]:
            a.plot([x["t"] - t0 for x in ping["lost"]], [0] * len(ping["lost"]), "v", c="#e34948", ms=6,
                   label=f"ping lost ({len(ping['lost'])})")
    a.axhline(100, c="#eda100", ls=":", lw=1.0, label="100 ms")
    a.axhline(150, c="#e34948", ls=":", lw=1.0, label="rc_gap limit 150 ms")
    a.axhline(40, c="#1b9e77", ls=":", lw=1.0, label="tx_gap limit 40 ms")
    for x in loss_ev:
        a.axvline(x, c="#e34948", lw=1.4, ls="--", alpha=0.8)
    a.axvspan(0, warmup_s, color="#c3c2b7", alpha=0.35, label=f"warm-up {warmup_s:.0f} s (not counted)")
    ymax = max([v for v in rc + rc1 + tx if not math.isnan(v)] + [160.0])
    a.set_ylim(0, min(ymax * 1.1, 1000))
    a.set_ylabel("ms")
    a.set_title("rc_gap (ESP side) vs tx_gap (sender side) vs ping RTT  |  spike in rc_gap WITH tx_gap = sender stall; "
                "WITHOUT = Wi-Fi", loc="left", fontsize=10)
    a.legend(loc="upper right", ncol=3, fontsize=8)
    a.grid(alpha=0.25)

    rssi = [_f(r, "wifi_rssi_dbm") for r in rows]
    rssi = [v if (not math.isnan(v) and v > -127) else math.nan for v in rssi]
    if any(not math.isnan(v) for v in rssi):
        b.plot(t, rssi, c="#2a78d6", lw=1.0, label="RSSI at ESP, dBm")
    if wifi:
        scan_t = [w["t"] - t0 for w in wifi if w["scanning"]]
        if scan_t:
            for k, x in enumerate(scan_t):
                b.axvline(x, c="#e34948", lw=2.0, alpha=0.5, label="iwd Scanning=yes (laptop)" if k == 0 else None)
    b.axvspan(0, warmup_s, color="#c3c2b7", alpha=0.35)
    b.set_ylabel("dBm")
    b.set_xlabel("s since first telemetry row")
    b.legend(loc="upper right", fontsize=8)
    b.grid(alpha=0.25)

    verdict = "PASS" if report.get("ok") else "FAIL"
    fig.text(0.01, 0.005, f"verdict: {verdict}   loss(after warm-up)={report['link_loss_total_after_warmup']} "
             f"(whole={report['link_loss_total_whole_session']})", fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return out_png


def print_report(rep: dict[str, Any]) -> None:
    print("\n=== Link test report ===")
    print(f"frames={rep['frames']} duration={rep['duration_s']}s rate={rep['telemetry_rate_hz']}Hz "
          f"after warm-up({rep['warmup_s']:.0f}s): {rep['frames_after_warmup']} frames | reboot={rep['reboot_detected']} "
          f"| RSSI={rep['rssi_dbm']}")
    rg = rep["rc_gap_ms_after_warmup"]
    print(f"rc_gap after warm-up: max/tick={rg['max_per_tick']} max/1s-window={rg['max_rolling_1s']} p95={rg['p95']} "
          f"episodes>100ms at t={rg['episodes_over_100ms_at']}")
    print(f"tx_gap: max after warm-up={rep['tx_gap_ms']['max_after_warmup']} ms, whole run={rep['tx_gap_ms']['max_whole_run']} ms, "
          f"p99={rep['tx_gap_ms']['p99_after_warmup']} ms")
    if "ping_after_warmup" in rep:
        print(f"ping after warm-up: {rep['ping_after_warmup']}")
    print("criteria:")
    for name, c in rep["criteria"].items():
        note = f"  ({c['note']})" if c.get("note") else ""
        print(f"  [{'PASS' if c['pass'] else 'FAIL'}] {name}: {c['value']}  limit {c['limit']}{note}")
    print(f"VERDICT: {'PASS' if rep['ok'] else 'FAIL'}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Wi-Fi/RC link test report + plot")
    ap.add_argument("csv", type=Path, help="flight CSV from gpw70_udp_sender.py --log")
    ap.add_argument("--ping", type=Path, default=None, help="ping -D -O -n log")
    ap.add_argument("--wifi-log", type=Path, default=None, help="epoch,scanning,rssi_dbm,tx_kbps CSV")
    ap.add_argument("--warmup", type=float, default=30.0)
    ap.add_argument("--out", type=Path, default=None, help="PNG path (default: <csv>.png)")
    ap.add_argument("--json", type=Path, default=None, help="write the report as JSON")
    args = ap.parse_args()

    rows = load_flight_csv(args.csv)
    if not rows or "host_epoch_s" not in rows[0]:
        print("CSV has no rows or no host_epoch_s (re-run with the updated gpw70_udp_sender.py --log)", file=sys.stderr)
        return 2
    ping = parse_ping_log(args.ping.read_text(errors="replace")) if args.ping else None
    wifi = load_wifi_log(args.wifi_log) if args.wifi_log else None
    rep = evaluate_link(rows, ping, args.warmup)
    out = plot_link(rows, ping, wifi, args.warmup, rep, args.out or args.csv.with_suffix(".png"), title=args.csv.name)
    print(f"Graph: {out}")
    print_report(rep)
    if args.json:
        args.json.write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
