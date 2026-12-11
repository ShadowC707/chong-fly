"""E: a mock-ESP session is a demo recording (chong-fly-demo-v1) and a replayable raw packet log."""
import json

import pytest

from demo.recording import SCHEMA, load_recording, plain, replay_frame, validate_recording
from edge.flight_link import protocol as P
from edge.flight_link.core import CoreConfig, FlightLinkCore
from edge.flight_link.journal import RAW_MAGIC, SessionJournal, read_raw_log, reprocess_raw_log
from tests.flight_link_support import Bench, PI_OFFSET_S


def record_session(tmp_path, mode, seconds, **bench_kwargs):
    journal = SessionJournal(tmp_path/'journal')
    core = FlightLinkCore(CoreConfig(mode=mode), journal=journal)
    bench = Bench(core)
    bench.run(seconds, **bench_kwargs)
    return core, bench, journal, journal.close(core)


def stage_tuples(core):
    return [(r.seq, r.status, None if r.result is None else tuple(getattr(r.result['trace'], s) for s in
            ('network_pwm', 'coordinated_pwm', 'supervised_pwm', 'issued_pwm'))) for r in core.records]


def test_shadow_session_opens_in_the_demo_as_a_recording(tmp_path):
    core, bench, journal, path = record_session(tmp_path, 'SHADOW', 3.0)
    data = load_recording(path)                      # demo loader: gunzip + schema + frame validation
    assert data['schema'] == SCHEMA == 'chong-fly-demo-v1'
    assert len(data['frames']) == core.stats.counters['rx_datagrams'] == 150
    assert data['manifest']['backend'] == 'esp32_flight' and data['manifest']['mode'] == 'SHADOW'
    validate_recording(data)
    json.dumps(plain(data), allow_nan=False)         # what the demo server would send to the viewer
    assert replay_frame(data, 1.0)['time_s'] <= 1.0 + 1e-9
    frame = data['frames'][-1]
    assert frame['request'] == 'SHADOW' and frame['trace']['network_pwm'] is not None
    assert frame['trace']['issued_pwm'] is None and frame['plant_source'] == 'manual'
    assert set(frame['sensors']) == {'flow', 'tof', 'altitude', 'attitude'}
    assert len(frame['sensors']['tof']['value']) == 64 and 0 <= frame['sensors']['tof']['timestamp_s'] <= frame['time_s']
    assert all(1000 <= v <= 2000 for v in frame['trace']['coordinated_pwm'])
    assert (path.parent/'session.cfraw').is_file() and (path.parent/'session.stats.json').is_file()


def test_manifest_labels_what_is_not_ground_truth_and_what_is_unconfirmed(tmp_path):
    _, _, _, path = record_session(tmp_path, 'SHADOW', 1.0)
    m = load_recording(path)['manifest']
    assert 'NOT ground truth' in m['position_source'] and 'dead-reckoned' in m['position_source']
    assert any('ground-truth' in x for x in m['limitations'])
    assert m['adapter']['unconfirmed'] and m['adapter']['gyro_deg_s_per_lsb'] == pytest.approx(2000/32768)
    assert m['system']['experiment']['profile'] == 'phased_failed_exit'


def test_auto_session_marks_plant_authority_from_telemetry(tmp_path):
    core, bench, journal, path = record_session(tmp_path, 'AUTO', 3.0)
    data = load_recording(path)
    auto_frames = [f for f in data['frames'] if f['plant_source'] == 'auto']
    assert auto_frames and all(f['authority'] == 'AUTO' for f in auto_frames)
    issued = [f for f in data['frames'] if f['trace']['issued_pwm'] is not None]
    assert issued and all(f['request'] == 'AUTO' for f in issued)
    assert data['frames'][0]['plant_source'] == 'manual'


def test_skipped_ticks_are_journaled_not_hidden(tmp_path):
    journal = SessionJournal(tmp_path/'j')
    core = FlightLinkCore(CoreConfig(mode='AUTO'), journal=journal)
    bench = Bench(core)
    bench.run(1.5)
    bench.step(extra_delay_s=0.08)
    bench.run(0.5)
    data = load_recording(journal.close(core))
    skipped = [f for f in data['frames'] if f['esp']['tick_status'].startswith('skipped:')]
    assert len(skipped) == 1 and skipped[0]['sensors'] is None and skipped[0]['trace']['issued_pwm'] is None


def test_raw_log_keeps_exact_datagrams_and_replays_to_identical_commands(tmp_path):
    core, bench, journal, path = record_session(tmp_path, 'AUTO', 4.0)
    raw = path.parent/'session.cfraw'
    assert raw.read_bytes()[:8] == RAW_MAGIC
    records = read_raw_log(raw)
    rx = [r for r in records if r[1] == 'rx']
    tx = [r for r in records if r[1] == 'tx']
    assert len(rx) == 200 and len(tx) == core.stats.counters['setpoints_sent']+core.stats.counters.get('revokes_sent', 0)
    assert all(len(d) == P.TELEMETRY_SIZE for _, _, d in rx) and all(len(d) == P.AUTO_SETPOINT_SIZE for _, _, d in tx)
    assert rx[0][0] == pytest.approx(PI_OFFSET_S+bench.delay_s)              # arrival time on the Pi clock
    again = FlightLinkCore(CoreConfig(mode='AUTO'))
    outgoing = reprocess_raw_log(raw, again)
    assert stage_tuples(again) == stage_tuples(core)                         # bit-identical commands from the raw bytes
    assert [o.data for o in outgoing] == [d for t, k, d in tx]


def test_truncated_raw_log_is_rejected(tmp_path):
    core, bench, journal, path = record_session(tmp_path, 'SHADOW', 0.5)
    raw = path.parent/'session.cfraw'
    raw.write_bytes(raw.read_bytes()[:-5])
    with pytest.raises(ValueError):
        read_raw_log(raw)


def test_the_demo_server_serves_the_session_as_a_replay(tmp_path, monkeypatch):
    """Same HTTP path the viewer uses: /api/catalog lists the file, /api/replay returns the validated recording."""
    import shutil, socket, threading, time
    from urllib.request import urlopen
    import demo.server as server
    core, _, _, path = record_session(tmp_path, 'SHADOW', 1.5)
    recordings = tmp_path/'served'
    recordings.mkdir()
    shutil.copy(path, recordings/'esp32_session.json.gz')
    monkeypatch.setattr(server, 'RECORDINGS', recordings)
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0)); port = probe.getsockname()[1]
    threading.Thread(target=server.serve, kwargs=dict(port=port), daemon=True).start()
    for _ in range(100):
        try:
            catalog = json.loads(urlopen(f'http://127.0.0.1:{port}/api/catalog', timeout=2).read())
            break
        except OSError:
            time.sleep(0.05)
    assert catalog['recordings'] == ['esp32_session.json.gz']
    replay = json.loads(urlopen(f'http://127.0.0.1:{port}/api/replay?name=esp32_session.json.gz', timeout=5).read())
    assert replay['schema'] == SCHEMA and len(replay['frames']) == len(core.records)
    assert replay['manifest']['backend'] == 'esp32_flight'
