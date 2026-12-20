"""Runner `--relaxed-budgets` (adapter AND bridge budgets, in memory only) and the runner's stop reasons / silence warnings."""
import errno
import hashlib
import io
import json
import os
from dataclasses import replace
from pathlib import Path
import signal
import socket
import sys
import threading
import time

import numpy as np
import pytest

from edge.flight_link import protocol as P
from edge.flight_link.core import CoreConfig, FlightLinkCore
from edge.flight_link.mock_esp import TelemetrySynth
from edge.flight_link.relaxed_budgets import RELAXED, RelaxedSystemFactory, describe, relax_adapter_config
from edge.flight_link.runner import UdpRunner, main
from edge.flight_link.sensors import AdapterConfig
from simulation.altitude_control import AltitudeSample
from simulation.sensor_schedule import SampleSchedule

ROOT = Path(__file__).resolve().parents[1]
GATE_FILES = ('edge/sensors.py', 'edge/flight_bridge.py', 'edge/mvp_profile.py', 'edge/flight_link/core.py', 'edge/flight_link/sensors.py')


def _digest():
    return {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in GATE_FILES}


def _datagrams(n, att_age_s, flow_age_s, seq0=1000):
    """n telemetry frames at 50 Hz whose attitude / flow samples are always `att_age_s` / `flow_age_s` old."""
    synth, schedule = TelemetrySynth(), SampleSchedule('multi')
    out = []
    for k in range(n):
        t = k*0.02
        frame = schedule.frame(k, np.zeros(2, np.float32), np.ones(64, np.float32), AltitudeSample(0.982, 0., 0., t, True))
        frame = replace(frame, attitude=replace(frame.attitude, timestamp_s=t-att_age_s), flow=replace(frame.flow, timestamp_s=t-flow_age_s))
        out.append((t, synth.build(seq=seq0+k, now_s=t, frame=frame, omega_pqr=(0, 0, 0), yaw_rad=0.)))
    return out


def _drive(core, datagrams):
    for t, data in datagrams:
        core.on_datagram(data, t+1000.0)
    return core.stats.counters


def test_relaxed_budgets_values_in_the_adapter_and_the_bridge_only_in_memory():
    before = _digest()
    default_adapter = AdapterConfig()
    relaxed_adapter = relax_adapter_config(default_adapter)
    factory = RelaxedSystemFactory()
    core = FlightLinkCore(CoreConfig(), adapter_config=relaxed_adapter, system_factory=factory)
    d, a, b = default_adapter.budgets, core.adapter.config.budgets, core.system.bridge.sensor_tracker.budgets
    assert (a.attitude_max_age_s, a.flow_max_age_s) == (RELAXED['attitude_max_age_s'], RELAXED['flow_max_age_s']) == (0.06, 0.05)
    assert (b.attitude_max_age_s, b.flow_max_age_s) == (0.06, 0.05)
    for budgets in (a, b):                                    # the other channels keep the pinned values
        assert (budgets.altitude_max_age_s, budgets.tof_max_age_s) == (d.altitude_max_age_s, d.tof_max_age_s)
    assert (default_adapter.budgets.attitude_max_age_s, default_adapter.budgets.flow_max_age_s) == (0.04, 0.04)   # the input is not modified
    plain = FlightLinkCore(CoreConfig())                       # a normal core is untouched by merely importing / using the helper
    assert plain.system.bridge.sensor_tracker.budgets.attitude_max_age_s == 0.04
    assert plain.adapter.config.budgets.flow_max_age_s == 0.04
    lines = '\n'.join(describe(default_adapter, relaxed_adapter, factory))
    assert 'attitude 40 ms, flow 40 ms' in lines and 'attitude 60 ms, flow 50 ms' in lines and 'no file is changed' in lines
    assert 'do not make the bridge issue a lease' in lines
    assert _digest() == before                                 # no source file of the gate was touched


def test_relaxed_factory_refuses_a_bridge_without_a_sensor_tracker(monkeypatch):
    import edge.mvp_profile as mvp

    class _Bridge: sensor_tracker = None

    class _System: bridge = _Bridge()
    monkeypatch.setattr(mvp, 'build_mvp_system', lambda **kwargs: _System())
    with pytest.raises(RuntimeError, match='no SensorTracker'):
        RelaxedSystemFactory()('s')


def test_relaxed_budgets_survive_an_esp_restart_rebuild():
    core = FlightLinkCore(CoreConfig(), adapter_config=relax_adapter_config(), system_factory=RelaxedSystemFactory())
    first = core.system
    core._rebuild('esp_restart')
    assert core.system is not first
    assert core.system.bridge.sensor_tracker.budgets.attitude_max_age_s == 0.06
    assert core.system.bridge.sensor_tracker.budgets.flow_max_age_s == 0.05


def test_relaxing_only_the_adapter_turns_skips_into_bridge_faults_both_together_do_not():
    frames = _datagrams(300, att_age_s=0.050, flow_age_s=0.045)        # between the old (40 ms) and the relaxed (60 / 50 ms) budgets
    stock = _drive(FlightLinkCore(CoreConfig()), frames)
    adapter_only = _drive(FlightLinkCore(CoreConfig(), adapter_config=relax_adapter_config()), frames)
    both = _drive(FlightLinkCore(CoreConfig(), adapter_config=relax_adapter_config(), system_factory=RelaxedSystemFactory()), frames)
    assert stock.get('ticks', 0) == 0 and stock.get('skipped_stale_flow', 0)+stock.get('skipped_stale_attitude', 0) > 100   # stock budgets: the brain never runs here
    assert adapter_only.get('ticks', 0) > 50 and adapter_only.get('bridge_faults', 0) > 20   # adapter lets it through, the bridge faults on it
    assert both.get('ticks', 0) > 50 and both.get('bridge_faults', 0) == 0


def test_cli_prints_what_changed_and_why_it_stopped(capsys):
    main(['--relaxed-budgets', '--duration', '0.3', '--no-journal', '--listen', '127.0.0.1:0', '--esp', '127.0.0.1:9'])
    captured = capsys.readouterr()
    assert 'RELAXED BUDGETS (in memory only; no file is changed)' in captured.err
    assert 'attitude 40 ms, flow 40 ms' in captured.err and 'attitude 60 ms, flow 50 ms' in captured.err
    assert 'STOPPED: duration reached; telemetry frames 0, last seq None' in captured.err
    assert json.loads(captured.out[captured.out.index('{'):])['stop_reason'] == 'duration reached'
    main(['--duration', '0.2', '--no-journal', '--listen', '127.0.0.1:0', '--esp', '127.0.0.1:9'])      # without the flag nothing is announced
    assert 'RELAXED' not in capsys.readouterr().err


def test_cli_wires_the_relaxed_budgets_into_the_core_only_with_the_flag(monkeypatch, capsys):
    seen = []
    original = FlightLinkCore.__init__

    def spy(self, *args, **kwargs):
        seen.append(dict(kwargs))
        original(self, *args, **kwargs)
    monkeypatch.setattr(FlightLinkCore, '__init__', spy)
    common = ['--duration', '0.1', '--no-journal', '--listen', '127.0.0.1:0', '--esp', '127.0.0.1:9']
    main(['--relaxed-budgets']+common)
    main(common)
    capsys.readouterr()
    relaxed_run, plain_run = seen
    assert isinstance(relaxed_run['system_factory'], RelaxedSystemFactory)
    assert (relaxed_run['adapter_config'].budgets.attitude_max_age_s, relaxed_run['adapter_config'].budgets.flow_max_age_s) == (0.06, 0.05)
    assert plain_run['system_factory'] is None
    assert (plain_run['adapter_config'].budgets.attitude_max_age_s, plain_run['adapter_config'].budgets.flow_max_age_s) == (0.04, 0.04)


def test_cli_rejects_relaxed_budgets_together_with_adapter_config_budgets(tmp_path, capsys):
    config = tmp_path/'adapter.json'
    config.write_text(json.dumps({'budgets': {'attitude_max_age_s': 0.08}}), encoding='utf-8')
    with pytest.raises(SystemExit) as exc:
        main(['--relaxed-budgets', '--adapter-config', str(config), '--duration', '0.1', '--no-journal', '--listen', '127.0.0.1:0'])
    assert exc.value.code == 2 and 'cannot be combined' in capsys.readouterr().err
    config.write_text(json.dumps({'flow_signs': [1.0, -1.0]}), encoding='utf-8')       # an adapter config without budgets is fine
    main(['--relaxed-budgets', '--adapter-config', str(config), '--duration', '0.1', '--no-journal', '--listen', '127.0.0.1:0'])
    assert 'STOPPED: duration reached' in capsys.readouterr().err


def test_a_crash_is_reported_with_its_cause_the_summary_is_still_written_and_it_is_re_raised(monkeypatch, capsys, tmp_path):
    def boom(self, now_s): raise RuntimeError('boom in the brain')
    monkeypatch.setattr(FlightLinkCore, 'poll', boom)
    with pytest.raises(RuntimeError, match='boom in the brain'):
        main(['--duration', '5', '--journal-dir', str(tmp_path/'j'), '--listen', '127.0.0.1:0', '--esp', '127.0.0.1:9'])
    captured = capsys.readouterr()
    assert 'STOPPED: EXCEPTION RuntimeError: boom in the brain' in captured.err
    summary = json.loads(captured.out[captured.out.index('{'):])
    assert summary['stop_reason'].startswith('EXCEPTION RuntimeError') and 'journal' in summary          # the shutdown path still ran
    assert 'EXCEPTION RuntimeError: boom in the brain' in (tmp_path/'j'/'stop_reason.txt').read_text(encoding='utf-8')   # and the reason is on disk


def test_ctrl_c_is_reported(monkeypatch, capsys):
    def interrupt(self, now_s): raise KeyboardInterrupt
    monkeypatch.setattr(FlightLinkCore, 'poll', interrupt)
    main(['--duration', '5', '--no-journal', '--listen', '127.0.0.1:0', '--esp', '127.0.0.1:9'])
    assert 'STOPPED: Ctrl+C (KeyboardInterrupt)' in capsys.readouterr().err


@pytest.mark.skipif(not hasattr(signal, 'SIGHUP'), reason='POSIX signals')
@pytest.mark.parametrize('name', ['SIGTERM', 'SIGHUP'])
def test_sigterm_and_sighup_stop_cleanly_with_the_signal_named(name, capsys):
    previous = signal.getsignal(getattr(signal, name))
    timer = threading.Timer(0.4, lambda: os.kill(os.getpid(), getattr(signal, name)))
    timer.start()
    try:
        main(['--duration', '10', '--no-journal', '--listen', '127.0.0.1:0', '--esp', '127.0.0.1:9'])
    finally:
        timer.cancel()
    assert f'STOPPED: signal {name}' in capsys.readouterr().err
    assert signal.getsignal(getattr(signal, name)) == previous                                  # the old handler is back


def test_silence_warnings_first_frame_stall_and_resume():
    log = io.StringIO()
    core = FlightLinkCore(CoreConfig())
    runner = UdpRunner(core, listen=('127.0.0.1', 0), esp=('127.0.0.1', 9), log=log, stall_warn_s=0.25, first_frame_warn_s=0.25)
    target = runner.sock.getsockname()
    frames = _datagrams(2, 0.01, 0.01)
    thread = threading.Thread(target=runner.run, args=(1.6,)); thread.start()
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        time.sleep(0.5)                                         # nothing yet: the first-frame warning
        tx.sendto(frames[0][1], target)
        time.sleep(0.6)                                         # one frame, then silence: the stall warning
        tx.sendto(frames[1][1], target)                         # and the resume message
        thread.join()
    finally:
        tx.close()
    text = log.getvalue()
    assert 'no telemetry' in text and 's after start' in text and 'firewall' in text
    assert 'no telemetry for' in text and 'last seq 1000' in text
    assert 'telemetry resumed after' in text
    assert runner.frames == 2 and runner.last_seq == 1001


class _DeadTty:
    """What stdout / stderr become after the terminal is closed: every write fails with EIO."""
    def write(self, text): raise OSError(errno.EIO, 'Input/output error')
    def flush(self): raise OSError(errno.EIO, 'Input/output error')
    def isatty(self): return False


@pytest.mark.skipif(not hasattr(signal, 'SIGHUP'), reason='POSIX signals')
def test_closed_terminal_sighup_still_writes_the_reason_and_closes_the_journal(monkeypatch, tmp_path):
    """The 12.12 symptom (a cfraw without session.json.gz) happens when the shutdown prints to a dead terminal: the reason must reach the disk first."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); probe.bind(('127.0.0.1', 0)); port = probe.getsockname()[1]; probe.close()
    frames = _datagrams(60, 0.010, 0.010)
    journal_dir = tmp_path/'journal'
    stop_sending = threading.Event()

    def feed():
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            time.sleep(0.3)
            for _, data in frames:
                if stop_sending.is_set(): break
                tx.sendto(data, ('127.0.0.1', port)); time.sleep(0.02)
        finally:
            tx.close()

    def hang_up():                                                  # the terminal dies, then the kernel sends SIGHUP
        dead = _DeadTty()
        monkeypatch.setattr(sys, 'stderr', dead); monkeypatch.setattr(sys, 'stdout', dead)
        os.kill(os.getpid(), signal.SIGHUP)
    feeder, timer = threading.Thread(target=feed), threading.Timer(1.2, hang_up)
    feeder.start(); timer.start()
    try:
        main(['--duration', '20', '--journal-dir', str(journal_dir), '--listen', f'127.0.0.1:{port}', '--esp', '127.0.0.1:9'])
    finally:
        stop_sending.set(); timer.cancel(); feeder.join()
    reason = (journal_dir/'stop_reason.txt').read_text(encoding='utf-8')
    assert 'STOPPED: signal SIGHUP' in reason and 'telemetry frames' in reason and 'last seq 10' in reason
    assert (journal_dir/'session.json.gz').exists() and (journal_dir/'session.cfraw').exists()     # the journal was closed although every print failed


def test_a_dead_tty_during_the_loop_does_not_crash_the_runner():
    log = _DeadTty()
    core = FlightLinkCore(CoreConfig())
    runner = UdpRunner(core, listen=('127.0.0.1', 0), esp=('127.0.0.1', 9), log=log, stall_warn_s=0.1, first_frame_warn_s=0.1)
    assert runner.run(0.5) == 'duration reached'                      # the warnings fail to print; the loop carries on


class _OverdueCore:
    """A core whose deferred tick is ALWAYS overdue (next_due_s in the past): the runner then sets a zero socket timeout."""
    class adapter: seq = None

    def __init__(self):
        self.polls, self.got = 0, []

    def next_due_s(self): return 0.0
    def poll(self, now_s): self.polls += 1; return []
    def on_datagram(self, data, arrival_s): self.got.append(data); return []
    def close(self): return []


def test_an_overdue_deferred_tick_does_not_crash_the_runner():
    """Flight 13.12 01:06: the runner died with BlockingIOError after 120 s. settimeout(0.0) makes the socket NON-BLOCKING, so an empty
    socket raises BlockingIOError, not socket.timeout; the loop must treat it as 'nothing arrived' and poll the core."""
    core = _OverdueCore()
    runner = UdpRunner(core, listen=('127.0.0.1', 0), esp=('127.0.0.1', 9), log=lambda line: None)
    port = runner.sock.getsockname()[1]
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sender = threading.Timer(0.1, lambda: tx.sendto(b'late', ('127.0.0.1', port)))
    sender.start()
    try:
        assert runner.run(0.3) == 'duration reached'
    finally:
        sender.join(); tx.close()
    assert core.polls > 0 and core.got == [b'late']                                  # it kept polling and still received what arrived
