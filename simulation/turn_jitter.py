"""Seeded over-turn at the exit of a phased turn, on top of phased_failed_exit (author decision, round 1).

Purpose: break limit cycles (a shuttle between two obstacles) that the deterministic exit angle of the
phased turn produces. When TURN would end because the front is clear, the turn continues in the same
direction for an extra angle drawn from U(0, max_extra_deg). The coordinator has no heading, so the angle
is converted to time with the measured yaw response to the TURN command: 0.40 deg/s per PWM
(Standalone 55.8 deg/s at 140 PWM on seed 20261021; SITL step 7: 0.394). In practice the extra turn is a
longer clear dwell inside the same TURN phase: the same flow damping on roll/pitch, the same turn and
episode timeouts (FAILED), the same critical and STOP priorities and yaw shaping apply during it. If the
front closes during the extra turn, the dwell restarts, exactly as in TURN.

Reproducibility: a separate generator seeded from the scene seed (the coordinator seed of the run
configuration), the attempt number (perturbation index in an evaluation, 0 in the demo) and a fixed
stream tag; one draw per TURN entry. Reset re-seeds it.
"""
import numpy as np

from .failed_exit import FailedExitCoordinator

STREAM_TAG = 0x7A17


class TurnJitterCoordinator(FailedExitCoordinator):
    max_extra_deg = 45.0
    yaw_rate_deg_s_per_pwm = 0.40

    def __init__(self, *, jitter_attempt=0, **kwargs):
        self._check_attempt(jitter_attempt)
        self.jitter_attempt = jitter_attempt
        super().__init__(**kwargs)

    @staticmethod
    def _check_attempt(attempt):
        if type(attempt) is not int or attempt < 0:
            raise ValueError('Jitter attempt must be a nonnegative integer')

    def _seed_jitter(self):
        self.jitter_rng = np.random.default_rng([self.seed, self.jitter_attempt, STREAM_TAG])
        self.jitter_extra_deg = 0.0
        self.jitter_extra_s = 0.0
        self.jitter_draws = 0

    def reset(self):
        super().reset()
        self._seed_jitter()

    def set_attempt(self, attempt):
        """Evaluation hook: attempt number (perturbation index) for the jitter stream. Re-seeds only it."""
        self._check_attempt(attempt)
        self.jitter_attempt = attempt
        self._seed_jitter()

    def contract(self):
        return super().contract() | dict(turn_jitter='seeded-exit-overturn-v1',
            turn_jitter_extra_deg=f'U(0, {self.max_extra_deg:g}) per TURN entry',
            turn_jitter_yaw_rate_deg_s_per_pwm=self.yaw_rate_deg_s_per_pwm,
            turn_jitter_mechanism='clear dwell of TURN extended by extra_deg / (rate * yaw_pwm); same damping, '
                                  'timeouts, critical/STOP priority and yaw shaping',
            turn_jitter_seed='default_rng([scene seed, attempt, 0x7A17]); attempt 0 in the demo')

    def _enter(self, phase):
        super()._enter(phase)
        if phase == 'TURN':
            self.jitter_extra_deg = float(self.jitter_rng.uniform(0.0, self.max_extra_deg))
            self.jitter_extra_s = self.jitter_extra_deg/(self.yaw_rate_deg_s_per_pwm*self.phased_config.yaw_pwm)
            self.jitter_draws += 1

    def _clear_dwell_s(self):
        base = super()._clear_dwell_s()
        return base + self.jitter_extra_s if self.phase == 'TURN' else base

    def apply(self, network_pwm, *, flow_xy, tof_m, dt, stop_requested=False):
        action = super().apply(network_pwm, flow_xy=flow_xy, tof_m=tof_m, dt=dt, stop_requested=stop_requested)
        d = self.last_decision
        base = super()._clear_dwell_s()
        overturn = self.phase == 'TURN' and self.open_elapsed > base + 1e-9
        if overturn:
            d['reasons'].append('turn_jitter_overturn')
        d.update(turn_jitter_deg=self.jitter_extra_deg, turn_jitter_s=self.jitter_extra_s,
                 turn_jitter_draws=self.jitter_draws, turn_jitter_overturn=overturn)
        return action
