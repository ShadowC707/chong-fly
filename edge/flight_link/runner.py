"""Pi runner for the esp32_flight link: UDP telemetry in, UDP AUTO setpoint out.

    python -m edge.flight_link.runner                      # SHADOW (default): compute + journal, send nothing
    python -m edge.flight_link.runner --auto               # AUTO: send 0xCF53 leases while the PILOT holds M5
    python -m edge.flight_link.runner --heartbeat          # SHADOW + valid=0 packets (link test, never a lease)

The runner never sends 0xCF54 and never asks for M5: the pilot's laptop does that (the enable-auto flag plus requested mode 5).
Where the telemetry comes from is a network question, see docs/PI_ESP32_FLIGHT_LINK_UK.md section 6.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import socket
import sys
import time

from .core import CoreConfig, FlightLinkCore
from .journal import SessionJournal
from .sensors import AdapterConfig

DEFAULT_ESP = ('192.168.4.1', 4210)     # firmware: udp_rc_port 4210; 0xCF53 is accepted from any source address
DEFAULT_LISTEN = ('0.0.0.0', 4211)      # firmware also copies telemetry to <sender ip>:4211 (udp_logger_port)


def _addr(text):
    host, _, port = text.rpartition(':')
    return host, int(port)


class UdpRunner:
    def __init__(self, core, *, listen, esp, accept_from=None, clock=time.perf_counter):
        self.core, self.esp, self.clock = core, esp, clock
        self.accept_from = None if not accept_from else set(accept_from)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(listen)
        self.sent_latency_s = []
        self.foreign = 0

    def _send(self, outgoing, arrival):
        for o in outgoing:
            self.sock.sendto(o.data, self.esp)
            if o.kind == 'auto_setpoint':
                self.sent_latency_s.append(self.clock()-arrival)   # packet arrival -> sendto returned

    def run(self, duration_s=None):
        started = self.clock()
        try:
            while duration_s is None or self.clock()-started < duration_s:
                due = self.core.next_due_s()
                self.sock.settimeout(0.05 if due is None else max(0.0, min(0.05, due-self.clock())))
                try:
                    data, addr = self.sock.recvfrom(2048)
                    arrival = self.clock()
                except socket.timeout:
                    data, addr, arrival = None, None, self.clock()
                if data is not None and self.accept_from is not None and addr[0] not in self.accept_from:
                    self.foreign += 1; data = None
                out = self.core.on_datagram(data, arrival) if data is not None else self.core.poll(arrival)
                self._send(out, arrival)
        except KeyboardInterrupt:
            pass
        finally:
            self._send(self.core.close(), self.clock())
            self.sock.close()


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
    args = build_parser().parse_args(argv)
    mode = 'AUTO' if args.auto else 'SHADOW'
    config = CoreConfig(mode=mode, profile=args.profile, ttl_ms=args.ttl_ms, send_invalid_in_shadow=args.heartbeat)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    journal = None if args.no_journal else SessionJournal(args.journal_dir or Path('output/flight_link')/stamp)
    core = FlightLinkCore(config, adapter_config=load_adapter_config(args.adapter_config), journal=journal)
    runner = UdpRunner(core, listen=args.listen, esp=args.esp, accept_from=args.accept_from)
    banner = ('AUTO: setpoints WILL be sent while the pilot holds M5' if args.auto
              else 'SHADOW: computing and journaling only; no lease is ever sent')
    print(f'[esp32_flight runner] {banner}. listen={args.listen} esp={args.esp} profile={args.profile}', file=sys.stderr)
    runner.run(args.duration)
    summary = core.stats.summary()
    if runner.sent_latency_s:
        import numpy as np
        a = np.asarray(runner.sent_latency_s)*1e3
        summary['arrival_to_sendto'] = dict(n=len(a), p50_ms=float(np.percentile(a, 50)), p95_ms=float(np.percentile(a, 95)),
                                            p99_ms=float(np.percentile(a, 99)), max_ms=float(a.max()))
    summary['foreign_datagrams_ignored'] = runner.foreign
    if journal is not None:
        try:
            path = journal.close(core)
            summary['journal'] = str(path)
        except ValueError as exc:   # nothing was received
            summary['journal'] = 'not written: '+str(exc)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
