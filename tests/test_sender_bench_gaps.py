"""--bench-gaps of gpw70_udp_sender.py: g / G stop the 0xCF54 stream for 500 / 1200 ms (bench RC-failsafe test).

End-to-end without hardware: the real sender runs in a pty (so it reads keys), sends to a localhost UDP
socket, and the test measures the gaps between the packets it receives.
"""
from __future__ import annotations

import os
import pty
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SENDER_DIR = REPO_ROOT / "edge" / "embedded" / "esp32_flight"
SENDER = SENDER_DIR / "gpw70_udp_sender.py"
if str(SENDER_DIR) not in sys.path:
    sys.path.insert(0, str(SENDER_DIR))

import gpw70_udp_sender as sender  # noqa: E402


# --- BenchGap (pure logic) -----------------------------------------------------------------------------

def test_bench_gap_window_and_refusal_while_running() -> None:
    g = sender.BenchGap()
    assert not g.active(100.0) and g.remaining_ms(100.0) == 0           # inactive until started
    assert g.start(100.0, 500)
    assert g.active(100.0) and g.active(100.499) and not g.active(100.5)
    assert g.remaining_ms(100.2) == 300 and g.remaining_ms(100.5) == 0
    assert g.total_ms == 500
    assert not g.start(100.3, 1200) and g.total_ms == 500                # a running gap is never extended
    assert g.start(100.6, 1200) and g.total_ms == 1200                   # a new one after it ended
    g.cancel()
    assert not g.active(100.7)


def test_bench_gap_keys_are_case_sensitive_and_documented() -> None:
    assert sender.BENCH_GAP_KEYS == {"g": 500, "G": 1200}
    assert sender.BENCH_GAP_EXPECT == {500: "RC HOLD", 1200: "LINK_LOSS_DISARM"}
    # 500 ms must sit between the ESP thresholds (200 / 800 ms), 1200 ms above the disarm threshold
    assert 200 < 500 < 800 < 1200


# --- real sender in a pty ------------------------------------------------------------------------------

def _run_sender(keys: list[tuple[float, bytes]], duration: float, extra: list[str]) -> list[tuple[float, int, int]]:
    """Run the sender, press `keys` at the given offsets (s after start). Returns [(t, seq, flags)] of the
    received 0xCF54 packets, t relative to the first packet."""
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(0.2)
    port = rx.getsockname()[1]
    got: list[tuple[float, int, int]] = []
    stop = threading.Event()

    def collect() -> None:
        while not stop.is_set():
            try:
                data, _ = rx.recvfrom(256)
            except socket.timeout:
                continue
            except OSError:
                return
            if len(data) == sender.FLIGHT_RC_STRUCT.size:
                f = sender.FLIGHT_RC_STRUCT.unpack(data)
                got.append((time.monotonic(), f[1], f[12]))   # seq, flags

    th = threading.Thread(target=collect, daemon=True)
    th.start()
    master, slave = pty.openpty()
    proc = subprocess.Popen(
        [sys.executable, str(SENDER), "--no-gamepad", "--ip", "127.0.0.1", "--port", str(port),
         "--duration", str(duration), *extra],
        stdin=slave, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=str(SENDER_DIR),
    )
    os.close(slave)
    try:
        # Key offsets are measured from the FIRST received packet (Python start-up time must not matter).
        deadline = time.monotonic() + 15.0
        while not got and time.monotonic() < deadline:
            time.sleep(0.01)
        assert got, "sender never started sending"
        t0 = got[0][0]
        for at, key in keys:
            time.sleep(max(0.0, t0 + at - time.monotonic()))
            os.write(master, key)
        proc.wait(timeout=duration + 15)
    finally:
        if proc.poll() is None:
            proc.kill()
        stop.set()
        th.join(timeout=2)
        os.close(master)
        rx.close()
    assert proc.returncode == 0
    assert len(got) > 20, "sender sent (almost) nothing"
    return [(t - t0, seq, fl) for t, seq, fl in got]


def _max_gap(pkts: list[tuple[float, int, int]]) -> float:
    return max(b[0] - a[0] for a, b in zip(pkts, pkts[1:]))


def _gap_after(pkts: list[tuple[float, int, int]], t_from: float) -> float:
    return max(b[0] - a[0] for a, b in zip(pkts, pkts[1:]) if a[0] >= t_from - 0.05)


@pytest.mark.skipif(sys.platform != "linux", reason="pty-based, Linux bench laptop only")
def test_g_pauses_rc_for_500ms_and_G_for_1200ms_only_with_flag() -> None:
    pkts = _run_sender([(0.8, b"g"), (2.2, b"G")], duration=5.0, extra=["--bench-gaps"])
    around_g = [p for p in pkts if 0.7 <= p[0] <= 1.6]
    around_G = [p for p in pkts if 2.1 <= p[0] <= 4.0]
    gap_g = _gap_after(around_g, 0.8)
    gap_G = _gap_after(around_G, 2.2)
    assert 0.48 <= gap_g <= 0.75, gap_g          # inside the ESP's STAGE1 window (>200 ms, <800 ms)
    assert 1.18 <= gap_G <= 1.6, gap_G           # beyond the STAGE2 threshold (800 ms)
    # outside the two gaps the stream is a steady 50 Hz (generous bound for a loaded machine)
    steady = [p for p in pkts if p[0] < 0.7]
    assert _max_gap(steady) < 0.15
    # seq is not advanced while nothing is sent: no hole in the sequence numbers
    seqs = [p[1] for p in pkts]
    assert all((b - a) & 0xFFFF == 1 for a, b in zip(seqs, seqs[1:]))


@pytest.mark.skipif(sys.platform != "linux", reason="pty-based, Linux bench laptop only")
def test_g_and_G_do_nothing_without_bench_gaps_flag() -> None:
    pkts = _run_sender([(0.8, b"g"), (1.4, b"G")], duration=3.0, extra=[])
    assert _max_gap(pkts) < 0.2, _max_gap(pkts)


@pytest.mark.skipif(sys.platform != "linux", reason="pty-based, Linux bench laptop only")
def test_kill_cancels_a_running_gap_and_is_sent_at_once() -> None:
    pkts = _run_sender([(0.8, b"G"), (1.1, b" ")], duration=3.0, extra=["--bench-gaps"])
    resumed = [p for p in pkts if p[0] > 0.9]
    assert resumed, "stream never resumed after KILL"
    # without the cancel, the 1200 ms gap would only end at ~2.0 s
    assert resumed[0][0] < 1.5, resumed[0][0]
    assert resumed[0][2] & sender.RC_FLAG_KILL
    assert _max_gap(pkts) < 0.8


@pytest.mark.skipif(sys.platform != "linux", reason="pty-based, Linux bench laptop only")
def test_second_press_during_a_gap_does_not_extend_it() -> None:
    pkts = _run_sender([(0.8, b"g"), (1.0, b"G")], duration=3.0, extra=["--bench-gaps"])
    assert 0.48 <= _gap_after([p for p in pkts if 0.7 <= p[0] <= 2.0], 0.8) <= 0.75
