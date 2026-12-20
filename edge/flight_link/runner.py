"""Pi runner for the esp32_flight link: UDP telemetry in, UDP AUTO setpoint out.

    python -m edge.flight_link.runner                      # SHADOW (default): compute + journal, send nothing
    python -m edge.flight_link.runner --auto               # AUTO: send 0xCF53 leases while the PILOT holds M5
    python -m edge.flight_link.runner --heartbeat          # SHADOW + valid=0 packets (link test, never a lease)
    python -m edge.flight_link.runner --relaxed-budgets    # attitude 60 / flow 50 ms freshness, adapter AND bridge, in memory only
    python -m edge.flight_link.runner --auto --relaxed-budgets --gym-profile   # + admission window at 0.50 m, throttle clauses off (see gym_profile.py)

The runner never sends 0xCF54 and never asks for M5: the pilot's laptop does that (the enable-auto flag plus requested mode 5).
Where the telemetry comes from is a network question, see docs/PI_ESP32_FLIGHT_LINK_UK.md section 6.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import socket
import sys
import time

from .core import CoreConfig, FlightLinkCore
from .journal import SessionJournal
from .sensors import AdapterConfig

DEFAULT_ESP = ('192.168.4.1', 4210)     # firmware: udp_rc_port 4210; 0xCF53 is accepted from any source address
DEFAULT_LISTEN = ('0.0.0.0', 4211)      # firmware also copies telemetry to <sender ip>:4211 (udp_logger_port)


def _safe_print(*args, **kwargs):
    """print() that never raises: after SIGHUP the terminal is gone (EIO / BrokenPipe) and a failing print must not skip the journal close."""
    try:
        print(*args, **kwargs)
    except (OSError, ValueError):   # ValueError: write to a closed file
        pass


def _addr(text):
    host, _, port = text.rpartition(':')
    return host, int(port)


class UdpRunner:
    def __init__(self, core, *, listen, esp, accept_from=None, clock=time.perf_counter, log=None,
                 stall_warn_s=2.0, first_frame_warn_s=5.0):
        self.core, self.esp, self.clock = core, esp, clock
        self.accept_from = None if not accept_from else set(accept_from)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(listen)
        self.sent_latency_s = []
        self.foreign = 0
        self.frames = 0                 # telemetry datagrams accepted from an allowed source
        self.last_seq = None            # seq of the last decoded frame the core accepted (None before the first)
        self.stop_reason = None         # set by a signal handler before it interrupts the loop
        self.log = log if log is not None else sys.stderr
        self.stall_warn_s, self.first_frame_warn_s = stall_warn_s, first_frame_warn_s

    def _say(self, text):
        _safe_print('[esp32_flight runner] '+text, file=self.log, flush=True)

    def install_signal_handlers(self):
        """SIGTERM / SIGHUP (terminal closed) end the loop like Ctrl+C, so the journal is flushed and the reason is printed.
        Returns a function that restores the previous handlers. Main thread only."""
        previous = {}

        def handler(signum, frame):
            self.stop_reason = 'signal '+signal.Signals(signum).name
            raise KeyboardInterrupt
        for name in ('SIGTERM', 'SIGHUP'):
            if hasattr(signal, name):
                previous[getattr(signal, name)] = signal.signal(getattr(signal, name), handler)

        def restore():
            for signum, old in previous.items(): signal.signal(signum, old)
        return restore

    def _watch(self, now, started, last_rx, warned):
        """Telemetry-silence warnings (printed once per silence). `last_rx` is None until the first frame."""
        if last_rx is None:
            if not warned and now-started >= self.first_frame_warn_s:
                self._say(f'no telemetry {now-started:.1f} s after start: is the ESP up, the sender running, and the firewall open for UDP 4211?')
                return True
        elif not warned and now-last_rx >= self.stall_warn_s:
            self._say(f'no telemetry for {now-last_rx:.1f} s (last seq {self.last_seq}); the process is alive and waiting')
            return True
        return warned

    def _send(self, outgoing, arrival):
        for o in outgoing:
            self.sock.sendto(o.data, self.esp)
            if o.kind == 'auto_setpoint':
                self.sent_latency_s.append(self.clock()-arrival)   # packet arrival -> sendto returned

    def run(self, duration_s=None):
        """Returns why the loop ended: 'duration reached', 'Ctrl+C (KeyboardInterrupt)' or 'signal SIGTERM'/'signal SIGHUP'.
        Any other exception propagates (after the setpoint revoke and the socket close)."""
        started = self.clock()
        reason = 'duration reached'
        last_rx, warned = None, False
        try:
            while duration_s is None or self.clock()-started < duration_s:
                due = self.core.next_due_s()
                self.sock.settimeout(0.05 if due is None else max(0.0, min(0.05, due-self.clock())))
                try:
                    data, addr = self.sock.recvfrom(2048)
                    arrival = self.clock()
                except (socket.timeout, BlockingIOError):   # an overdue deferred tick gives settimeout(0.0) = non-blocking socket
                    data, addr, arrival = None, None, self.clock()
                if data is not None and self.accept_from is not None and addr[0] not in self.accept_from:
                    self.foreign += 1; data = None
                if data is not None:
                    if warned and last_rx is not None: self._say(f'telemetry resumed after {arrival-last_rx:.1f} s')
                    elif warned: self._say(f'first telemetry after {arrival-started:.1f} s')
                    self.frames += 1; last_rx, warned = arrival, False
                out = self.core.on_datagram(data, arrival) if data is not None else self.core.poll(arrival)
                if data is not None and self.core.adapter.seq is not None: self.last_seq = self.core.adapter.seq
                self._send(out, arrival)
                warned = self._watch(arrival, started, last_rx, warned)
        except KeyboardInterrupt:
            reason = self.stop_reason or 'Ctrl+C (KeyboardInterrupt)'
        finally:
            self._send(self.core.close(), self.clock())
            self.sock.close()
        return reason


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--listen', type=_addr, default=DEFAULT_LISTEN, metavar='HOST:PORT', help='where telemetry arrives')
    p.add_argument('--esp', type=_addr, default=DEFAULT_ESP, metavar='HOST:PORT', help='where 0xCF53 setpoints go')
    p.add_argument('--accept-from', nargs='*', default=None, metavar='IP', help='only accept telemetry from these source IPs')
    p.add_argument('--auto', action='store_true', help='EXPLICIT opt-in: send valid leases when the pilot holds M5. Default is SHADOW')
    p.add_argument('--heartbeat', action='store_true', help='in SHADOW send valid=0 packets each tick (never a valid lease)')
    p.add_argument('--profile', default='phased_failed_exit')
    p.add_argument('--ttl-ms', type=int, default=40)
    p.add_argument('--duration', type=float, default=None, help='seconds; default: until Ctrl+C')
    p.add_argument('--journal-dir', type=Path, default=None, help='default output/flight_link/<utc time>')
    p.add_argument('--no-journal', action='store_true')
    p.add_argument('--adapter-config', type=Path, default=None, help='JSON overrides of AdapterConfig (flow signs, gyro scale, ...)')
    p.add_argument('--relaxed-budgets', action='store_true',
                   help='attitude 60 ms / flow 50 ms freshness in the adapter AND the bridge SensorTracker, in memory only (no file changes); '
                        'cannot be combined with an --adapter-config that sets "budgets"')
    p.add_argument('--gym-profile', action='store_true',
                   help='gym test at 0.50 m, in memory only (no file changes): bridge admission height window centred on 0.50 m (+-0.10 m), '
                        '|T_target-T_manual| check off, manual throttle clipped to the controller range; ToF clearance and every other clause '
                        'unchanged. Only meaningful with --auto. Composes with --relaxed-budgets. See edge/flight_link/gym_profile.py')
    return p


def load_adapter_config(path):
    if path is None: return AdapterConfig()
    values = json.loads(Path(path).read_text(encoding='utf-8'))
    unknown = set(values)-set(AdapterConfig.__dataclass_fields__)
    if unknown: raise SystemExit('Unknown adapter fields: '+', '.join(sorted(unknown)))
    for key in ('flow_signs', 'gyro_signs'):
        if key in values: values[key] = tuple(values[key])
    if 'budgets' in values:
        from edge.sensors import SensorBudgets
        values['budgets'] = SensorBudgets(**values['budgets'])
    return AdapterConfig(**values)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    mode = 'AUTO' if args.auto else 'SHADOW'
    config = CoreConfig(mode=mode, profile=args.profile, ttl_ms=args.ttl_ms, send_invalid_in_shadow=args.heartbeat)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    adapter_config = load_adapter_config(args.adapter_config)
    system_factory, relaxed_lines = None, []
    if args.relaxed_budgets:
        if args.adapter_config is not None and 'budgets' in json.loads(Path(args.adapter_config).read_text(encoding='utf-8')):
            parser.error('--relaxed-budgets cannot be combined with an --adapter-config that sets "budgets": pick one')
        from .relaxed_budgets import RelaxedSystemFactory, describe, relax_adapter_config
        relaxed_config = relax_adapter_config(adapter_config)
        system_factory = RelaxedSystemFactory(args.profile)
    gym_lines = []
    if args.gym_profile:
        from .gym_profile import GymProfileSystemFactory
        system_factory = GymProfileSystemFactory(base=system_factory, profile=args.profile)
    journal = None if args.no_journal else SessionJournal(args.journal_dir or Path('output/flight_link')/stamp)
    core = FlightLinkCore(config, adapter_config=relaxed_config if args.relaxed_budgets else adapter_config, journal=journal,
                          system_factory=system_factory)
    if args.relaxed_budgets:
        relaxed_lines = describe(adapter_config, relaxed_config, system_factory.base if args.gym_profile else system_factory, gym=args.gym_profile)
    if args.gym_profile:
        from .gym_profile import describe as gym_describe
        gym_lines = gym_describe(system_factory)
        if journal is not None: journal.event('gym_profile', lines=gym_lines)
    runner = UdpRunner(core, listen=args.listen, esp=args.esp, accept_from=args.accept_from)
    banner = ('AUTO: setpoints WILL be sent while the pilot holds M5' if args.auto
              else 'SHADOW: computing and journaling only; no lease is ever sent')
    print(f'[esp32_flight runner] {banner}. listen={args.listen} esp={args.esp} profile={args.profile}', file=sys.stderr)
    for line in relaxed_lines+gym_lines: print('[esp32_flight runner] '+line, file=sys.stderr)
    if args.gym_profile and not args.auto:
        print('[esp32_flight runner] NOTE: --gym-profile without --auto: SHADOW only, no lease is ever sent.', file=sys.stderr)
    restore_signals = runner.install_signal_handlers()
    started, crash, reason = time.monotonic(), None, None
    try:
        reason = runner.run(args.duration)
    except BaseException as exc:    # report it, then still write the summary and close the journal; re-raised below
        crash = exc
        reason = f'EXCEPTION {type(exc).__name__}: {exc}'   # the traceback follows when it is re-raised after the summary
    finally:
        restore_signals()
    ran_s = time.monotonic()-started
    stop_line = f'STOPPED: {reason}; telemetry frames {runner.frames}, last seq {runner.last_seq}, ran {ran_s:.1f} s'
    summary = core.stats.summary()
    summary['stop_reason'] = reason
    if runner.sent_latency_s:
        import numpy as np
        a = np.asarray(runner.sent_latency_s)*1e3
        summary['arrival_to_sendto'] = dict(n=len(a), p50_ms=float(np.percentile(a, 50)), p95_ms=float(np.percentile(a, 95)),
                                            p99_ms=float(np.percentile(a, 99)), max_ms=float(a.max()))
    summary['foreign_datagrams_ignored'] = runner.foreign
    summary['gym_profile'] = bool(args.gym_profile)
    if journal is not None:
        # The reason goes to DISK before anything is printed or closed: with the terminal gone (SIGHUP) the prints below fail.
        try:
            (journal.directory/'stop_reason.txt').write_text(
                f'{stop_line}\nutc {datetime.now(timezone.utc).isoformat(timespec="seconds")}; mode {mode}; '
                f'relaxed_budgets {bool(args.relaxed_budgets)}; gym_profile {bool(args.gym_profile)}\n', encoding='utf-8')
        except OSError:
            pass
        try:
            path = journal.close(core)
            summary['journal'] = str(path)
        except ValueError as exc:   # nothing was received
            summary['journal'] = 'not written: '+str(exc)
        except Exception as exc:    # a failing close must not hide the stop reason
            summary['journal'] = f'close failed: {type(exc).__name__}: {exc}'
    _safe_print('[esp32_flight runner] '+stop_line, file=sys.stderr, flush=True)
    _safe_print(json.dumps(summary, indent=2))
    if crash is not None: raise crash


if __name__ == '__main__':
    main()
