import numpy as np
import pytest

from simulation.failed_exit import FailedExitCoordinator
from simulation.turn_jitter import TurnJitterCoordinator


def step(c, tof=.7, flow=(0, 0), stop=False):
    return c.apply([1213, 1500, 1530, 1500], flow_xy=list(flow), tof_m=np.full(64, tof), dt=.02, stop_requested=stop)


def into_turn(c):
    for _ in range(40):  # obstacle at 0.7 m: BRAKE, quiet flow, TURN
        step(c)
        if c.phase == 'TURN':
            return
    raise AssertionError('no TURN')


def ticks_to_recover(c, limit=400):
    for i in range(1, limit):
        step(c, tof=2.)
        if c.phase != 'TURN':
            return i, c.phase
    raise AssertionError('TURN did not end')


def test_extra_turn_continues_same_direction_for_drawn_angle_then_recovers():
    a, b = FailedExitCoordinator(stop_hover=True, seed=7), TurnJitterCoordinator(stop_hover=True, seed=7)
    into_turn(a), into_turn(b)
    assert b.jitter_draws == 1 and 0 <= b.jitter_extra_deg < 45
    expected_s = b.jitter_extra_deg/(.40*b.phased_config.yaw_pwm)
    assert b.jitter_extra_s == pytest.approx(expected_s)
    na, pa = ticks_to_recover(a)
    direction = b.direction
    yaws = []
    for i in range(1, 400):
        out = step(b, tof=2.)
        if b.phase != 'TURN':
            break
        yaws.append(out[3])
    assert pa == b.phase == 'RECOVER'
    assert i == pytest.approx(na + expected_s/.02, abs=1.01)  # longer by the drawn angle, in ticks
    assert all(np.sign(y-1500) == direction for y in yaws[na:])  # same turn direction during the extra turn


def test_extra_turn_keeps_turn_damping_and_timeout():
    c = TurnJitterCoordinator(stop_hover=True, seed=3)
    into_turn(c)
    c.jitter_extra_s = 10.  # far beyond the turn budget
    for _ in range(400):
        out = step(c, tof=2., flow=(.05, -.02))
        if c.phase != 'TURN':
            break
        assert out[1] != 1500 and out[2] != 1500  # roll/pitch damping of TURN still active
    assert c.phase == 'FAILED'  # the existing turn timeout ends an over-long extra turn


def test_stop_preempts_extra_turn():
    c = TurnJitterCoordinator(stop_hover=True, seed=3)
    into_turn(c)
    for _ in range(12):
        step(c, tof=2.)
    step(c, tof=2., stop=True)
    assert c.phase == 'STOP'


def test_draws_are_reproducible_from_scene_seed_and_attempt():
    def draws(seed, attempt):
        c = TurnJitterCoordinator(stop_hover=True, seed=seed)
        c.set_attempt(attempt)
        out = []
        for _ in range(3):
            into_turn(c)
            out.append(c.jitter_extra_deg)
            c.reset(); c.set_attempt(attempt)
        return out
    assert draws(20261021, 0) == draws(20261021, 0)
    assert draws(20261021, 0) != draws(20261021, 1)
    assert draws(20261021, 0) != draws(20261022, 0)
    c = TurnJitterCoordinator(stop_hover=True, seed=5)
    into_turn(c); first = c.jitter_extra_deg
    c.reset(); into_turn(c)
    assert c.jitter_extra_deg == first  # reset re-seeds the stream
    with pytest.raises(ValueError):
        c.set_attempt(-1)


def test_identical_to_failed_exit_without_turns():
    a, b = FailedExitCoordinator(stop_hover=True, seed=1), TurnJitterCoordinator(stop_hover=True, seed=1)
    rng = np.random.default_rng(3)
    for _ in range(300):
        args = dict(flow_xy=list(rng.normal(0, .03, 2)), tof_m=rng.uniform(1.1, 3., 64), dt=.02)
        np.testing.assert_array_equal(a.apply([1213, 1500, 1510, 1490], **args), b.apply([1213, 1500, 1510, 1490], **args))
    assert b.jitter_draws == 0


def test_demo_profile_seeded_from_scene_and_reproducible():
    from contextlib import closing
    from demo.runner import DemoRunner
    def run():
        with closing(DemoRunner(controller_mode='phased_failed_exit_jitter', scene='random_room', seed=20261021,
                                scene_options=dict(obstacle_density_pct=20, layout_style='clustered'),
                                max_duration_s=180.)) as r:
            c = r.system.runtime.coordinator
            assert type(c) is TurnJitterCoordinator and c.seed == 20261021 and c.jitter_attempt == 0
            assert r.manifest()['controller_role'] == 'standalone-turn-jitter-experiment'
            r.resume(); r.event(dict(type='mode', mode='AUTO')); r.advance(2500)
            return [row['position_m'] for row in r.rows], c.jitter_draws
    (a, na), (b, nb) = run(), run()
    assert a == b and na == nb and na > 0
