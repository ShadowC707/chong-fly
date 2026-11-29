"""Seeded over-turn only on a detected repeated turn, on top of phased_failed_exit (author decision, round 2).

Round 1 (turn_jitter.py) over-turned at every TURN exit and was rejected. Here the same over-turn
(Delta ~ U(0, 45 deg), converted to time with 0.40 deg/s per PWM, extra clear dwell inside TURN, same
damping/timeouts/priorities) is enabled only when the current turn repeats an earlier one:

- the same direction as the last earlier turn in that direction;
- its duration (turn time at the moment the clear dwell is satisfied) within +-30 % of that turn's;
- between the two turns there was CRUISE, at most repeat_cruise_max_s in total (0 < CRUISE <= N).

The previous turn is the last one in the same direction, not the immediately previous one: the limit
cycle on seed 20261021 alternates directions (east end +1 ~3.1 s, west end -1 ~0.2 s), so consecutive
turns never match. N = 20 s from that cycle: CRUISE between same-direction repeats 17.0-17.7 s.

The FAILED side effect of the over-turn (front closing during it -> turn timeout) is not changed in this
round; each fired detection is logged with the phase the turn ended in.
RNG: default_rng([scene seed, attempt, 0x7A17]) as in round 1, one draw per fired detection.
"""
import math

import numpy as np

from .failed_exit import FailedExitCoordinator
from .turn_jitter import STREAM_TAG, TurnJitterCoordinator


class RepeatJitterCoordinator(FailedExitCoordinator):
    max_extra_deg = TurnJitterCoordinator.max_extra_deg
    yaw_rate_deg_s_per_pwm = TurnJitterCoordinator.yaw_rate_deg_s_per_pwm
    repeat_duration_tolerance = .30
    repeat_cruise_max_s = 20.0

    def __init__(self, *, jitter_attempt=0, **kwargs):
        TurnJitterCoordinator._check_attempt(jitter_attempt)
        self.jitter_attempt = jitter_attempt
        super().__init__(**kwargs)

    def _seed_jitter(self):
        self.jitter_rng = np.random.default_rng([self.seed, self.jitter_attempt, STREAM_TAG])

    def reset(self):
        super().reset()
        self._seed_jitter()
        self.turn_memory = {}          # direction -> [duration_s, cruise_since_end_s]
        self.turn_decided = False      # exit decision of the current TURN already taken
        self.turn_base_s = None        # duration of the current TURN at its clear decision
        self.repeat_fired = False      # the current TURN was detected as a repeat
        self.repeat_extra_deg = 0.0
        self.repeat_extra_s = 0.0
        self.repeat_detections = 0
        self.repeat_log = []           # (time_s, direction, duration_s, previous_s, cruise_s, extra_deg, end_phase)
        self.clock_s = 0.0

    def set_attempt(self, attempt):
        TurnJitterCoordinator._check_attempt(attempt)
        self.jitter_attempt = attempt
        self._seed_jitter()

    def contract(self):
        return super().contract() | dict(turn_jitter='repeat-gated-exit-overturn-v1',
            turn_jitter_extra_deg=f'U(0, {self.max_extra_deg:g}) per detected repeat',
            turn_jitter_yaw_rate_deg_s_per_pwm=self.yaw_rate_deg_s_per_pwm,
            repeat_rule=f'same direction as the last turn in that direction, duration within '
                        f'+-{100*self.repeat_duration_tolerance:g} %, 0 < CRUISE between <= {self.repeat_cruise_max_s:g} s',
            turn_jitter_seed='default_rng([scene seed, attempt, 0x7A17]); attempt 0 in the demo')

    def _enter(self, phase):
        if self.phase == 'TURN' and phase != 'TURN':
            duration = self.turn_base_s if self.turn_base_s is not None else self.turn_elapsed
            if self.direction:
                self.turn_memory[self.direction] = [duration, 0.0]
            if self.repeat_fired:
                self.repeat_log[-1] = self.repeat_log[-1][:-1] + (phase,)
        super()._enter(phase)
        if phase == 'TURN':
            self.turn_decided = False
            self.turn_base_s = None
            self.repeat_fired = False
            self.repeat_extra_deg = self.repeat_extra_s = 0.0

    def _clear_dwell_s(self):
        base = super()._clear_dwell_s()
        if self.phase != 'TURN':
            return base
        if not self.turn_decided and self.open_elapsed + 1e-9 >= base:
            self.turn_decided = True
            self.turn_base_s = self.turn_elapsed
            previous = self.turn_memory.get(self.direction)
            if previous is not None:
                duration, cruise = previous
                if (abs(self.turn_elapsed - duration) <= self.repeat_duration_tolerance*duration + 1e-9
                        and 0.0 < cruise <= self.repeat_cruise_max_s + 1e-9):
                    self.repeat_fired = True
                    self.repeat_detections += 1
                    self.repeat_extra_deg = float(self.jitter_rng.uniform(0.0, self.max_extra_deg))
                    self.repeat_extra_s = self.repeat_extra_deg/(self.yaw_rate_deg_s_per_pwm*self.phased_config.yaw_pwm)
                    self.repeat_log.append((round(self.clock_s, 2), self.direction, round(self.turn_elapsed, 3),
                                            round(duration, 3), round(cruise, 2), round(self.repeat_extra_deg, 2), None))
        return base + self.repeat_extra_s

    def apply(self, network_pwm, *, flow_xy, tof_m, dt, stop_requested=False):
        action = super().apply(network_pwm, flow_xy=flow_xy, tof_m=tof_m, dt=dt, stop_requested=stop_requested)
        self.clock_s += dt
        if self.phase == 'CRUISE':
            for memory in self.turn_memory.values():
                memory[1] += dt
        d = self.last_decision
        overturn = self.phase == 'TURN' and self.repeat_fired and self.open_elapsed > super()._clear_dwell_s() + 1e-9
        if overturn:
            d['reasons'].append('repeat_jitter_overturn')
        d.update(repeat_detections=self.repeat_detections, repeat_fired=self.repeat_fired,
                 repeat_jitter_deg=self.repeat_extra_deg, repeat_jitter_overturn=overturn,
                 repeat_last=list(self.repeat_log[-1]) if self.repeat_log else None)
        return action
