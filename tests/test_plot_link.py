"""Unit tests for tools/bench/plot_link.py (link-test criteria, ping parser, plot smoke test)."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "tools" / "bench"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import plot_link as pl  # noqa: E402


def _rows(n: int = 3000, *, rc_spikes: dict[int, float] | None = None, tx_spikes: dict[int, float] | None = None,
          loss_at: list[int] | None = None, boot_change_at: int | None = None) -> list[dict]:
    """60 s @ 50 Hz synthetic telemetry rows; spikes are {row_index: value_ms}."""
    rc_spikes, tx_spikes, loss_at = rc_spikes or {}, tx_spikes or {}, loss_at or []
    rows, loss = [], 0
    for i in range(n):
        if i in loss_at:
            loss += 1
        rows.append({
            "host_epoch_s": 1_000.0 + i * 0.02,
            "rc_gap_ms": rc_spikes.get(i, 20.0),
            "max_rc_gap_1s_ms": 25.0,
            "tx_gap_ms": tx_spikes.get(i, 20.0),
            "link_loss_total": loss,
            "wifi_rssi_dbm": -30,
            "boot_count": 9 if (boot_change_at is not None and i >= boot_change_at) else 8,
            "uptime_ms": 1000 + i * 20,
        })
    return rows


def test_clean_run_passes_and_warmup_is_not_counted() -> None:
    # Bad things only inside the first 30 s (rows 0..1499): a 400 ms gap, a tx stall and a loss event
    rows = _rows(rc_spikes={100: 400.0}, tx_spikes={120: 90.0}, loss_at=[110])
    rep = pl.evaluate_link(rows, warmup_s=30.0)
    assert rep["link_loss_total_whole_session"] == 1 and rep["link_loss_total_after_warmup"] == 0
    assert rep["criteria"]["link_loss_total"]["pass"] is True
    assert rep["criteria"]["rc_gap_max_ms"]["pass"] and rep["criteria"]["tx_gap_max_ms"]["pass"]
    assert rep["tx_gap_ms"]["max_whole_run"] == 90.0 and rep["tx_gap_ms"]["max_after_warmup"] == 20.0
    assert rep["ok"] is True


def test_each_criterion_fails_independently() -> None:
    assert not pl.evaluate_link(_rows(rc_spikes={2000: 160.0}))["criteria"]["rc_gap_max_ms"]["pass"]
    assert pl.evaluate_link(_rows(rc_spikes={2000: 149.0}))["criteria"]["rc_gap_max_ms"]["pass"]
    assert not pl.evaluate_link(_rows(tx_spikes={2000: 41.0}))["criteria"]["tx_gap_max_ms"]["pass"]
    assert not pl.evaluate_link(_rows(loss_at=[2000]))["criteria"]["link_loss_total"]["pass"]
    assert not pl.evaluate_link(_rows(boot_change_at=2000))["criteria"]["no_reboot"]["pass"]


def test_gap_episodes_count_consecutive_ticks_once() -> None:
    # One 5-tick episode (>100) + one 1-tick episode = 2 episodes -> still passes (<= 2); a third fails
    two = {2000: 120.0, 2001: 140.0, 2002: 120.0, 2003: 105.0, 2004: 101.0, 2200: 110.0}
    rep = pl.evaluate_link(_rows(rc_spikes=two))
    assert len(rep["rc_gap_ms_after_warmup"]["episodes_over_100ms_at"]) == 2
    assert rep["criteria"]["rc_gap_episodes_over_100ms"]["pass"]
    three = {**two, 2400: 130.0}
    rep3 = pl.evaluate_link(_rows(rc_spikes=three))
    assert len(rep3["rc_gap_ms_after_warmup"]["episodes_over_100ms_at"]) == 3
    assert not rep3["criteria"]["rc_gap_episodes_over_100ms"]["pass"]
    assert pl.count_episodes([0, 1, 2, 3], [50, 120, 130, 90], 100) == [1]


def test_rolling_1s_window_catches_spike_whose_telemetry_row_was_lost() -> None:
    rows = _rows()
    for r in rows[2000:2050]:               # row carrying the 170 ms spike itself never arrived,
        r["max_rc_gap_1s_ms"] = 170.0       # but the rolling window in the next rows still shows it
    rep = pl.evaluate_link(rows)
    assert rep["rc_gap_ms_after_warmup"]["max_rolling_1s"] == 170.0
    assert not rep["criteria"]["rc_gap_max_ms"]["pass"]


def test_missing_tx_gap_values_are_ignored_not_zero() -> None:
    rows = _rows()
    for r in rows[1600:1700]:
        r["tx_gap_ms"] = ""                 # two rows in one loop iteration -> no send in between
    rep = pl.evaluate_link(rows)
    assert rep["tx_gap_ms"]["max_after_warmup"] == 20.0 and rep["criteria"]["tx_gap_max_ms"]["pass"]
    # A run that ends inside the warm-up has NO countable data -> must not be reported as PASS
    short = pl.evaluate_link(_rows(n=100))
    assert short["frames_after_warmup"] == 0 and short["ok"] is False
    assert short["criteria"]["tx_gap_max_ms"]["pass"] is False


def test_ping_log_parser_loss_and_late_reply() -> None:
    text = "\n".join([
        "PING 192.168.4.1 (192.168.4.1) 56(84) bytes of data.",
        "[1000.000000] 64 bytes from 192.168.4.1: icmp_seq=1 ttl=255 time=2.10 ms",
        "[1000.020000] 64 bytes from 192.168.4.1: icmp_seq=2 ttl=255 time=3.40 ms",
        "[1000.060000] no answer yet for icmp_seq=3",
        "[1000.080000] no answer yet for icmp_seq=4",
        "[1000.100000] 64 bytes from 192.168.4.1: icmp_seq=4 ttl=255 time=95.00 ms",   # late reply, not lost
        "--- 192.168.4.1 ping statistics ---",
    ])
    p = pl.parse_ping_log(text)
    assert [r["seq"] for r in p["replies"]] == [1, 2, 4] and p["replies"][2]["rtt_ms"] == 95.0
    assert [x["seq"] for x in p["lost"]] == [3]


def test_ping_stats_after_warmup_and_plot_smoke(tmp_path: Path) -> None:
    rows = _rows(rc_spikes={2000: 130.0}, tx_spikes={2000: 15.0})
    t0 = rows[0]["host_epoch_s"]
    ping = {"replies": [{"t": t0 + 31 + k * 0.02, "seq": k, "rtt_ms": 3.0 + (60.0 if k == 7 else 0.0)} for k in range(200)]
            + [{"t": t0 + 5, "seq": -1, "rtt_ms": 500.0}],           # warm-up sample, must be ignored
            "lost": [{"t": t0 + 40, "seq": 999}, {"t": t0 + 3, "seq": 998}]}
    rep = pl.evaluate_link(rows, ping)
    pg = rep["ping_after_warmup"]
    assert pg["lost"] == 1 and pg["sent"] == 201 and pg["rtt_ms_max"] == 63.0 and pg["rtt_over_50ms"] == 1
    out = pl.plot_link(rows, ping, [{"t": t0 + 40.0, "scanning": 1, "rssi": -40.0}], 30.0, rep, tmp_path / "link.png")
    assert out.exists() and out.stat().st_size > 20_000
