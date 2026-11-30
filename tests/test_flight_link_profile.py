"""A: one MVP assembly for the demo and the Pi; commands stay bit-identical."""
import json
from pathlib import Path

import pytest

from edge.mvp_profile import DEFAULT_PROFILE, build_mvp_system
from edge.sensors import Measurement, SensorSnapshot
from demo.recording import load_recording
from tests import flight_link_support as S

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = json.loads((ROOT/'tests/fixtures/flight_link/standalone_phased_failed_exit_v1.json').read_text(encoding='utf-8'))


@pytest.fixture(scope='module')
def captured():
    return {name: S.capture_standalone(name) for name in S.SCENARIOS}


def test_default_edge_profile_is_the_mvp_coordinator():
    system = build_mvp_system(session_id='profile-check')
    assert DEFAULT_PROFILE == 'phased_failed_exit'
    assert type(system.runtime.coordinator).__name__ == 'FailedExitCoordinator'
    assert system.manifest['experiment']['profile'] == 'phased_failed_exit'
    assert system.manifest['experiment']['active_bundle_unchanged'] is True


def test_demo_and_edge_share_one_install():
    import demo.controllers, edge.mvp_profile, demo.profiles
    assert demo.controllers.install is edge.mvp_profile.install
    assert demo.profiles.OVERLAY_PROFILES is edge.mvp_profile.OVERLAY_PROFILES
    from edge.mvp_pi_adapter import MvpPiHardwareAdapter
    from edge.pi_hardware_adapter import PiHardwareAdapter
    assert issubclass(MvpPiHardwareAdapter, PiHardwareAdapter)


@pytest.mark.parametrize('name', sorted(S.SCENARIOS))
def test_standalone_commands_did_not_change_with_the_refactor(name, captured):
    """The fingerprint was recorded from the demo BEFORE demo/controllers.py moved into edge/mvp_profile.py."""
    ticks, _ = captured[name]
    assert len(ticks) == GOLDEN[name]['ticks']
    assert sum(t['result']['lease'] is not None for t in ticks) == GOLDEN[name]['lease_ticks']
    assert S.fingerprint(ticks) == GOLDEN[name]['sha256']


@pytest.mark.parametrize('name', sorted(S.SCENARIOS))
def test_edge_path_reproduces_standalone_commands_bit_for_bit(name, captured):
    ticks, seed = captured[name]
    edge = build_mvp_system(session_id='edge-replay-0', seed=seed)
    results = S.replay(edge, ticks)
    assert any(r['lease'] is not None for r in results)
    for original, again in zip(ticks, results):
        assert S.stages(again) == S.stages(original['result'])      # exact float equality, all four stages
        assert again['reason'] == original['result']['reason']
        assert again['lease'] == original['result']['lease']
        assert again['trace'].coordinator_reasons == original['result']['trace'].coordinator_reasons
        assert again['trace'].behavior_state == original['result']['trace'].behavior_state


def test_edge_replay_would_notice_a_different_coordinator(captured):
    ticks, seed = captured['room_20261025']
    other = build_mvp_system(session_id='edge-replay-1', controller_mode='candidate_a', seed=seed)
    results = S.replay(other, ticks)
    assert [S.stages(r) for r in results] != [S.stages(t['result']) for t in ticks]


def test_mvp_pi_hardware_adapter_installs_the_overlay_without_touching_the_protected_adapter(captured):
    from edge.mvp_pi_adapter import MvpPiHardwareAdapter
    from edge.hardware_wire import ClockMapping
    from edge.system import RunConfig
    from edge.mvp_profile import CANDIDATE_A_CONFIG
    ticks, seed = captured['obstacle_left']
    adapter = MvpPiHardwareAdapter(RunConfig.from_json(CANDIDATE_A_CONFIG), session_id='adapter-0',
                                   clock_mapping=ClockMapping(1_000_000, 10., 0., 0., 20.))
    assert type(adapter.system.runtime.coordinator).__name__ == 'FailedExitCoordinator'
    assert adapter.system.runtime.coordinator.seed == seed  # same seed source as the demo (RunConfig.seed)
    for original, again in zip(ticks[:60], S.replay(adapter.system, ticks[:60])):
        assert S.stages(again) == S.stages(original['result'])


def _control_ticks(data):
    rows = data['frames']
    index = [i for i, r in enumerate(rows) if r['sensors'] is not None and i % 5 == 0 and r['trace'].get('tick_time_s') is not None]
    for i in index:
        row = rows[i]
        sequence = round(row['time_s']/.02)
        channels = {n: Measurement(m['sample_id'], m['timestamp_s'], tuple(m['value']), m['valid'])
                    for n, m in row['sensors'].items()}
        tripped = i > 0 and bool(rows[i-1]['receiver']['tripped'])
        request = 'SHADOW' if row['request'] == 'AUTO' and tripped else row['request']
        yield dict(frame=SensorSnapshot(sequence, sequence*.02, **channels),
                   kwargs=dict(now_s=row['time_s'], request=request, manual_pwm=row['manual_pwm'],
                               stop_requested=row['stop_requested']), recorded=row['trace'])


@pytest.mark.parametrize('name', ['01_manual', '02_shadow', '03_auto_stop_takeover', '04_denied_near_obstacle'])
def test_shipped_demo_recordings_replay_through_the_edge_path(name):
    data = load_recording(ROOT/f'demo/recordings/{name}.json.gz')
    session = data['manifest']['system']['run_config']
    edge = build_mvp_system(session_id=session['session_id'], controller_mode='original', seed=session['seed'])
    compared = 0
    for tick in _control_ticks(data):
        result = edge.tick(tick['frame'], **tick['kwargs'])
        recorded = tick['recorded']
        for stage in ('network_pwm', 'coordinated_pwm', 'supervised_pwm', 'issued_pwm'):
            got = getattr(result['trace'], stage)
            want = recorded[stage]
            assert (None if got is None else list(got)) == want, (name, tick['kwargs']['now_s'], stage)
        compared += 1
    assert compared > 50
