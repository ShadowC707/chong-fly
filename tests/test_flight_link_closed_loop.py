"""F: the host closed loop (Standalone physics behind a mock ESP) is deterministic and sees transport effects."""
import pytest

from evaluate import flight_link_closed_loop as F

SCENE = 'mvp_9d5431c1_native'


def short(condition, seconds=9.0, perturbation=0):
    scenario = F.perturbed(F.scenario_by_id(SCENE), F.PERTURBATIONS[perturbation])
    scenario['horizon_s'] = seconds
    return F.run_packets(scenario, F.LINK_PRESETS[condition], link_seed=4)


@pytest.fixture(scope='module')
def runs():
    return {c: short(c) for c in ('packets', 'link')}


def test_ideal_packet_link_flies_safely_and_the_pi_engages(runs):
    r = runs['packets']
    assert r['contacts'] == 0 and r['completed'] and r['min_clearance_m'] > 0.1
    assert r['leases_accepted'] > 100 and r['network_share'] is not None
    assert r['esp']['setpoints_bad_crc'] == 0 and r['pi']['rx_datagrams'] == r['telemetry_sent']
    assert not r['pi'].get('bridge_faults')


def test_delay_and_loss_cost_authority_through_the_bridge_step_window(runs):
    ideal, link = runs['packets'], runs['link']
    assert link['dropped'] > 0 and link['pi'].get('gaps', 0) > 0
    assert link['leases_accepted'] < ideal['leases_accepted']
    assert link['auto_uptime'] < ideal['auto_uptime']
    assert link['contacts'] == 0                       # losing AUTO falls back to the firmware's M2 hover, not a crash


def test_the_harness_is_deterministic(runs):
    again = short('packets')
    for key in ('contacts', 'min_clearance_m', 'network_share', 'leases_accepted', 'auto_uptime', 'phase_counts'):
        assert again[key] == runs['packets'][key]


def test_perturbation_changes_the_initial_state_only():
    base = F.scenario_by_id(SCENE)
    moved = F.perturbed(base, F.PERTURBATIONS[3])
    assert moved['scene']['start'][1] == pytest.approx(base['scene']['start'][1]+0.15)
    assert moved['scene']['boxes'] == base['scene']['boxes'] and moved['id'].endswith('@y+0.15')
