"""Transport-independent Pi core: telemetry datagram in -> (maybe) 0xCF53 setpoint datagram out.

No sockets, no sleeping: the caller supplies arrival times from one monotonic
clock, so the same code runs against UDP, a mock ESP, a replayed raw log and the
closed-loop simulator.

Safety contract implemented here:
  * SHADOW is the default. The system always computes and journals; it emits no
    setpoint unless `mode == 'AUTO'` was chosen explicitly AND the pilot has
    engaged M5 (or is in the firmware's "requested M5, lease missing" state).
  * The runner never asks for M5. Only the pilot's 0xCF54 packet does that.
  * No setpoint is ever computed from a snapshot that is older than a channel's
    SensorBudgets entry; the pinned bridge would latch a FAULT on it.
  * A gap between ticks above the bridge's max_step_s (a lost or late telemetry
    frame) revokes the lease and re-warms the bridge through MANUAL -> SHADOW; the
    pinned bridge cannot ride through it (its step window is 10..30 ms).
"""
from dataclasses import dataclass, field
import time

import numpy as np

from . import protocol as P
from .channels import aetr_to_trpy
from .sensors import AdapterConfig, TelemetrySensorAdapter

AUTO_REASONS_THAT_BLOCK = (P.ModeReason.KILL_SWITCH, P.ModeReason.LINK_LOSS_DISARM, P.ModeReason.TILT_OVER_60_DISARM)


@dataclass(frozen=True)
class Outgoing:
    data: bytes
    kind: str          # 'auto_setpoint' | 'revoke' | 'heartbeat'
    seq_echo: int


@dataclass
class TickRecord:
    """What one telemetry frame led to; this is also what the journal turns into a demo frame."""
    seq: int
    arrival_s: float
    now_s: float
    packet: object
    status: str                 # 'ticked' | 'skipped:<reason>' | 'gap_reset'
    request: str = 'SHADOW'
    snapshot: object = None
    result: object = None
    manual_pwm: tuple = None
    outgoing: tuple = ()
    compute_s: float = 0.0
    latency_s: float = 0.0
    t_started: float = 0.0
    notes: tuple = ()


@dataclass
class CoreConfig:
    mode: str = 'SHADOW'                # 'SHADOW' (default) | 'AUTO' (explicit opt-in)
    profile: str = 'phased_failed_exit'
    ttl_ms: int = P.MAX_TTL_MS
    min_tick_gap_s: float = 0.0105      # bridge min_step_s is 0.010
    send_invalid_in_shadow: bool = False  # heartbeat valid=0 packets while in SHADOW (off: send nothing)
    session_base: str = 'esp32-flight'

    def __post_init__(self):
        if self.mode not in ('SHADOW', 'AUTO'): raise ValueError('mode must be SHADOW or AUTO')
        if not 1 <= self.ttl_ms <= P.MAX_TTL_MS: raise ValueError('ttl_ms must be 1..40')


class CoreStats:
    def __init__(self):
        self.counters = {}
        self.latency_s, self.compute_s = [], []

    def count(self, name, n=1):
        self.counters[name] = self.counters.get(name, 0)+n

    def summary(self):
        def pct(values):
            if not values: return None
            a = np.asarray(values)*1e3
            return dict(n=len(a), p50_ms=float(np.percentile(a, 50)), p95_ms=float(np.percentile(a, 95)),
                        p99_ms=float(np.percentile(a, 99)), max_ms=float(a.max()), mean_ms=float(a.mean()))
        return dict(counters=dict(sorted(self.counters.items())), arrival_to_setpoint=pct(self.latency_s),
                    system_tick=pct(self.compute_s))


def pilot_wants_auto(packet):
    """True when the pilot has engaged M5, or the firmware shows "M5 requested, lease absent" (M2 + AUTO_LEASE_EXPIRED
    right after M5). The firmware drops back to M2 inside the same 20 ms step when no valid lease is present, so
    the second form is the only way the Pi ever sees a pilot's M5 request before its first lease exists."""
    if not packet.status_flags & P.STATUS_ARMED or packet.status_flags & P.STATUS_KILL_LATCHED: return False
    if not packet.status_flags & P.STATUS_LINK_OK: return False
    if packet.mode_reason in AUTO_REASONS_THAT_BLOCK: return False
    if packet.active_mode == P.FlightMode.M5_AUTO: return True
    return (packet.active_mode == P.FlightMode.M2_CALM and packet.prev_mode == P.FlightMode.M5_AUTO
            and packet.mode_reason == P.ModeReason.AUTO_LEASE_EXPIRED)


class FlightLinkCore:
    def __init__(self, config=None, *, adapter_config=None, system_factory=None, journal=None):
        self.config = config or CoreConfig()
        self.adapter = TelemetrySensorAdapter(adapter_config or AdapterConfig())
        self.journal = journal
        self._system_factory = system_factory
        self.stats = CoreStats()
        self.generation = -1
        self._pending = None
        self.last_tick_s = None
        self.engaged = False
        self.records = []
        self.finished = 0     # ticks/skips completed so far (records keeps only the last 256)
        self._rebuild('start')

    # ---------------------------------------------------------------- system lifecycle
    def _rebuild(self, why):
        self.generation += 1
        self.session_id = f'{self.config.session_base}-{self.generation}'
        if self._system_factory is None:
            from edge.mvp_profile import build_mvp_system
            self.system = build_mvp_system(session_id=self.session_id, controller_mode=self.config.profile)
        else:
            self.system = self._system_factory(self.session_id)
        self.last_tick_s = None
        self.engaged = False
        self.stats.count('system_built')
        if self.journal is not None: self.journal.event('system_built', reason=why, session_id=self.session_id)

    def _reset_bridge(self, now_s, manual):
        """MANUAL tick, then clear a latched fault: the only supported way back after a gap or a fault."""
        bridge = self.system.bridge
        self.system.tick(None, now_s=now_s, request='MANUAL', manual_pwm=manual)
        if bridge.fault is not None: bridge.reset_fault()
        self.stats.count('bridge_resets')
        self.last_tick_s = None

    # ---------------------------------------------------------------- inputs
    def on_datagram(self, data, now_s):
        """Feed one received datagram (arrival time `now_s` on the caller's monotonic clock)."""
        self.stats.count('rx_datagrams')
        if self.journal is not None: self.journal.raw('rx', now_s, data)
        try:
            packet = P.decode_telemetry(data)
        except P.ProtocolError as exc:
            self.stats.count('rejected_'+exc.code)
            return []
        ingest = self.adapter.ingest(packet, now_s)
        if not ingest.accepted:
            self.stats.count('dropped_'+ingest.reason)
            return []
        if ingest.restart:
            self.stats.count('esp_restarts')
            self._rebuild('esp_restart')
        if self._pending is not None: self.stats.count('superseded_before_tick')
        self._pending = (packet, now_s)
        return self.poll(now_s)

    def next_due_s(self):
        """Absolute time at which a deferred tick becomes legal, or None."""
        if self._pending is None or self.last_tick_s is None: return None
        return self.last_tick_s+self.config.min_tick_gap_s

    def poll(self, now_s):
        if self._pending is None: return []
        if self.last_tick_s is not None and now_s-self.last_tick_s < self.config.min_tick_gap_s: return []
        packet, arrival_s = self._pending
        self._pending = None
        return self._tick(packet, arrival_s, now_s)

    # ---------------------------------------------------------------- one tick
    def _tick(self, packet, arrival_s, now_s):
        cfg = self.config
        record = TickRecord(packet.seq, arrival_s, now_s, packet, 'ticked', t_started=time.perf_counter())
        manual = None
        try:
            manual = tuple(float(v) for v in aetr_to_trpy(packet.crsf_ch[:4]))
            if not all(1000 <= v <= 2000 for v in manual): manual = None
        except ValueError:
            manual = None
        record.manual_pwm = manual
        out = []
        bridge = self.system.bridge
        notes = []
        gap = None if self.last_tick_s is None else now_s-self.last_tick_s
        if manual is None:
            return self._skip(record, 'manual_pwm_out_of_range', out)
        if (gap is not None and gap > bridge.config.max_step_s) or bridge.fault is not None:
            why = 'gap_%.0fms' % (gap*1e3) if gap is not None and gap > bridge.config.max_step_s else 'fault:'+str(bridge.fault)
            notes.append(why)
            self.stats.count('gaps' if why.startswith('gap') else 'faults_recovered')
            if self.engaged: out.append(self._revoke(packet.seq)); self.engaged = False
            self._reset_bridge(now_s, manual)
            record.status = 'gap_reset'
        snapshot, report = self.adapter.snapshot(now_s)
        record.notes = tuple(notes)
        if snapshot is None:
            return self._skip(record, report['reason'], out)
        if snapshot.sequence != packet.seq:   # a newer frame was ingested between arrival and tick
            record.packet = self.adapter.last_packet
        want_auto = cfg.mode == 'AUTO' and pilot_wants_auto(packet)
        record.request = 'AUTO' if want_auto else 'SHADOW'
        record.snapshot = snapshot
        started = time.perf_counter()
        result = self.system.tick(snapshot, now_s=now_s, request=record.request, manual_pwm=manual,
                                  stop_requested=False)
        record.compute_s = time.perf_counter()-started
        record.result = result
        self.last_tick_s = now_s
        self.stats.count('ticks')
        self.stats.compute_s.append(record.compute_s)
        if result['fault']: self.stats.count('bridge_faults')
        lease = result['lease']
        if lease is not None:
            ttl_ms = min(cfg.ttl_ms, int(lease.ttl_s*1000+1e-6))
            out.append(Outgoing(P.encode_auto_setpoint(snapshot.sequence, ttl_ms, lease.pwm), 'auto_setpoint', snapshot.sequence))
            self.engaged = True
            self.stats.count('setpoints_sent')
        else:
            if self.engaged:
                out.append(self._revoke(snapshot.sequence)); self.engaged = False
            elif cfg.send_invalid_in_shadow:
                out.append(Outgoing(P.encode_auto_setpoint(snapshot.sequence, 0, (1000, 1500, 1500, 1500), valid=False),
                                    'heartbeat', snapshot.sequence))
        return self._finish(record, out)

    def _revoke(self, seq):
        self.stats.count('revokes_sent')
        return Outgoing(P.encode_auto_setpoint(seq & 0xFFFFFFFF, 0, (1000, 1500, 1500, 1500), valid=False), 'revoke', seq)

    def _skip(self, record, reason, out):
        record.status = 'skipped:'+reason
        self.stats.count('skipped_'+reason.split(':')[0])
        if self.engaged:
            out.append(self._revoke(record.seq)); self.engaged = False
        return self._finish(record, out)

    def _finish(self, record, out):
        record.outgoing = tuple(out)
        self.finished += 1
        # wait between arrival and tick (deferral, caller's clock) + real processing time of this tick
        record.latency_s = max(0.0, record.now_s-record.arrival_s)+(time.perf_counter()-record.t_started)
        if record.status == 'ticked' or record.status == 'gap_reset': self.stats.latency_s.append(record.latency_s)
        for o in out:
            if self.journal is not None: self.journal.raw('tx', record.now_s, o.data)
        if self.journal is not None: self.journal.tick(record, self)
        self.records.append(record)
        if len(self.records) > 256: del self.records[:-256]
        return list(out)

    def close(self):
        """Best-effort revoke so the ESP does not wait for ttl expiry."""
        out = []
        if self.engaged:
            out.append(self._revoke(self.adapter.seq or 0)); self.engaged = False
        return out
