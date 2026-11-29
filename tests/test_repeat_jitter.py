import numpy as np
import pytest

from simulation.failed_exit import FailedExitCoordinator
from simulation.repeat_jitter import RepeatJitterCoordinator


def step(c, tof=.7, flow=(0, 0), stop=False):
    return c.apply([1213, 1500, 1530, 1500], flow_xy=list(flow), tof_m=np.full(64, tof), dt=.02, stop_requested=stop)


def episode(c, turn_ticks, cruise_ticks):
    """Obstacle -> BRAKE -> TURN (obstacle for turn_ticks), clear -> RECOVER -> CRUISE for cruise_ticks."""
    for _ in range(60):
        step(c)
        if c.phase == 'TURN':
            break
    assert c.phase == 'TURN'
    for _ in range(turn_ticks):
        step(c)
    n = 0
    while c.phase == 'TURN':
        step(c, tof=2.)
        n += 1
    for _ in range(400):
        if c.phase == 'CRUISE':
            break
        step(c, tof=2.)
    for _ in range(cruise_ticks):
        step(c, tof=2.)
    return n


def force_direction(c, direction):
    c.next_tie = direction  # equal ToF halves: the tie rule picks next_tie


def test_repeat_same_direction_similar_duration_short_cruise_fires_overturn():
    c = RepeatJitterCoordinator(stop_hover=True, seed=11)
    force_direction(c, 1)
    first = episode(c, 50, 300)  # +1 turn, then 6 s of CRUISE
    force_direction(c, -1)
    episode(c, 10, 300)          # -1 turn in between (the shuttle alternates)
    force_direction(c, 1)
    second = episode(c, 52, 100)  # +1, 1.04 s vs 1.0 s, CRUISE between 12 s <= 20 s
    assert c.repeat_detections == 1
    t, direction, duration, previous, cruise, extra, end = c.repeat_log[0]
    assert direction == 1 and abs(duration-previous) <= .3*previous and 0 < cruise <= 20
    assert end == 'RECOVER' and 0 <= extra < 45
    assert second == pytest.approx(first + extra/(.40*140)/.02, abs=1.01)


@pytest.mark.parametrize('turn_ticks, cruise_ticks, why', [(100, 300, 'duration'), (50, 1100, 'cruise')])
def test_no_detection_when_duration_or_cruise_out_of_bounds(turn_ticks, cruise_ticks, why):
    c = RepeatJitterCoordinator(stop_hover=True, seed=11)
    force_direction(c, 1)
    episode(c, 50, cruise_ticks)
    force_direction(c, 1)
    episode(c, turn_ticks, 10)
    assert c.repeat_detections == 0, why


def test_identical_to_failed_exit_until_a_repeat_fires():
    a, b = FailedExitCoordinator(stop_hover=True, seed=2), RepeatJitterCoordinator(stop_hover=True, seed=2)
    for c in (a, b):
        force_direction(c, 1)
    for c in (a, b):
        episode(c, 50, 300)
    rng = np.random.default_rng(4)
    for _ in range(300):
        args = dict(flow_xy=list(rng.normal(0, .03, 2)), tof_m=rng.uniform(.6, 3., 64), dt=.02)
        np.testing.assert_array_equal(a.apply([1213, 1500, 1510, 1490], **args), b.apply([1213, 1500, 1510, 1490], **args))
        if b.repeat_detections:
            break


def test_draws_seeded_from_scene_and_attempt():
    def extra(seed, attempt):
        c = RepeatJitterCoordinator(stop_hover=True, seed=seed)
        c.set_attempt(attempt)
        force_direction(c, 1); episode(c, 50, 300)
        force_direction(c, 1); episode(c, 50, 10)
        return c.repeat_log[0][5]
    assert extra(20261021, 0) == extra(20261021, 0)
    assert extra(20261021, 0) != extra(20261021, 1)
    assert extra(20261021, 0) != extra(20261022, 0)


def test_demo_profile_registered_and_reproducible():
    from contextlib import closing
    from demo.runner import DemoRunner

    def run():
        with closing(DemoRunner(controller_mode='phased_failed_exit_repeat_jitter', scene='random_room', seed=20261021,
                                scene_options=dict(obstacle_density_pct=20, layout_style='clustered'), max_duration_s=180.)) as r:
            c = r.system.runtime.coordinator
            assert type(c) is RepeatJitterCoordinator and c.seed == 20261021
            assert r.manifest()['controller_role'] == 'standalone-repeat-jitter-experiment'
            r.resume(); r.event(dict(type='mode', mode='AUTO')); r.advance(1500)
            return [row['position_m'] for row in r.rows]
    assert run() == run()
