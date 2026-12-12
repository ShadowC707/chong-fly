"""Gym-test admission profile for M5 at 0.50 m on a <= 0.7 m tether, applied IN MEMORY ONLY (runner `--gym-profile`).

Why. The bridge issues a lease only when its admission envelope (`FlightBridge.tick`, `eligible`) holds for 0.5 s. That envelope was written for
the simulator: hover at 1.0 m, throttle on the simulator's 1100..1400 scale. In M5 the ESP flies the throttle itself and holds 0.50 m
(`flight_modes.hpp`, `out_thr = step_altitude_managed_throttle(alt_sample, now_s, safe_dt, 0.50f)`); `auto_in.trpy_pwm[0]` is never read.
So at 0.50 m the height window and the throttle clauses can never pass, although they gate nothing the ESP uses.

What this changes on the bridge INSTANCE (the factory runs again on every system rebuild, so it survives an ESP restart):
  1. admission height window: centre 1.00 m -> 0.50 m (`bridge.target_height_m`); the tolerance (0.10 m) is NOT touched;
  2. `|T_target - T_manual| <= 15 us` -> switched off (`max_throttle_difference_pwm` 15 -> 1000, larger than any difference of two 1000..2000 values);
  3. the manual throttle handed to the bridge is clipped to the altitude controller's own range (1100..1400). NOT in the request, but the same
     throttle-scale problem: in `freeze_sync_v1` admission also requires `min_pwm <= manual[0] <= max_pwm`, and on engagement
     `AltitudeHold.synchronize_output(manual[0])` raises outside that range (-> bridge FAULT exactly when the lease would start). The real throttle
     in M5/M2 is the ESP's AltitudeHold output, about 1590..1660.
Not touched: the ToF clearance (>= 0.95 m), the flow limit, |vz|, tilt, the R/P (35 us) and yaw (20 us) agreement, the 0.5 s dwell, the slews,
the sensor budgets, the runtime's own altitude target (still 1.0 m: it only shapes the lease throttle that the ESP ignores), and every file.

Once AUTO, the admission is not checked again (`FlightBridge`: "Only admission uses this envelope; AUTO reflexes remain allowed to exceed it").
"""
from dataclasses import replace
import math

GYM_HEIGHT_M = 0.50
THROTTLE_DIFFERENCE_OFF_PWM = 1000.0


def _clip_manual(bridge, manual_pwm):
    """manual_pwm with its throttle clipped to the controller's range; anything that is not a plain 4-vector is left for the bridge to reject."""
    try:
        values = [float(v) for v in manual_pwm]
    except (TypeError, ValueError):
        return manual_pwm
    if len(values) != 4 or not all(math.isfinite(v) for v in values):
        return manual_pwm
    config = bridge.runtime.altitude.config
    values[0] = min(max(values[0], config.min_pwm), config.max_pwm)
    return tuple(values)


def patch_bridge(bridge):
    """Apply the gym profile to one FlightBridge instance; returns the description lines (what changed, old -> new)."""
    c = bridge.config
    altitude = bridge.runtime.altitude.config
    old_center, old_diff = bridge.target_height_m, c.max_throttle_difference_pwm
    bridge.target_height_m = GYM_HEIGHT_M
    bridge.config = replace(c, max_throttle_difference_pwm=THROTTLE_DIFFERENCE_OFF_PWM)
    lines = [
        f'admission height window: centre {old_center:.2f} m -> {GYM_HEIGHT_M:.2f} m, tolerance +-{c.height_tolerance_m:.2f} m '
        f'(unchanged) => {GYM_HEIGHT_M-c.height_tolerance_m:.2f}..{GYM_HEIGHT_M+c.height_tolerance_m:.2f} m',
        f'|T_target - T_manual| check: {old_diff:.0f} us -> OFF ({THROTTLE_DIFFERENCE_OFF_PWM:.0f} us). The ESP ignores the lease throttle '
        f'(flight_modes.hpp:478 `out_thr = step_altitude_managed_throttle(alt_sample, now_s, safe_dt, 0.50f)`; trpy_pwm[0] is never read)',
    ]
    if bridge.handover_mode == 'freeze_sync_v1':
        inner = bridge.tick

        def tick(frame, *, now_s, request, manual_pwm, stop_requested=False):
            return inner(frame, now_s=now_s, request=request, manual_pwm=_clip_manual(bridge, manual_pwm), stop_requested=stop_requested)
        bridge.tick = tick   # this instance only
        lines.append(
            f'manual throttle given to the bridge: clipped to {altitude.min_pwm:.0f}..{altitude.max_pwm:.0f} us (real M5 throttle is ~1590..1660). '
            f'ADDED beyond the request: freeze_sync_v1 admission needs min_pwm <= manual[0] <= max_pwm and engagement calls '
            f'AltitudeHold.synchronize_output(manual[0]), which raises outside that range')
    else:
        lines.append(f'handover_mode is {bridge.handover_mode!r}: no manual-throttle range clause, nothing to clip')
    lines.append(f'UNCHANGED: ToF clearance >= {c.clear_m:.2f} m, filtered flow <= {c.max_flow}, |vz| <= {c.max_vertical_speed_mps} m/s, '
                 f'tilt <= {c.max_tilt_rad} rad, R/P agreement {c.max_attitude_difference_pwm:.0f} us, yaw {c.max_yaw_difference_pwm:.0f} us, '
                 f'dwell {c.ready_dwell_s} s; the runtime altitude target stays {bridge.runtime.altitude.config.target_height_m:.2f} m '
                 f'(only the lease throttle, which the ESP ignores)')
    return lines


class GymProfileSystemFactory:
    """`system_factory` for FlightLinkCore: `base(session_id)` (default: the pinned system) with the gym profile applied to its bridge.

    Compose with `RelaxedSystemFactory` by passing it as `base`."""

    def __init__(self, base=None, profile=None):
        self.base, self.profile = base, profile
        self.lines = []

    def __call__(self, session_id):
        if self.base is not None:
            system = self.base(session_id)
        else:
            from edge.mvp_profile import build_mvp_system
            from .core import CoreConfig
            system = build_mvp_system(session_id=session_id, controller_mode=self.profile or CoreConfig().profile)
        lines = patch_bridge(system.bridge)
        if not self.lines: self.lines = lines
        return system


def describe(factory):
    """The exact lines the runner prints at start (after the relaxed-budgets block, if any)."""
    lines = ['GYM PROFILE (in memory only; no file is changed): M5 at 0.50 m, tether <= 0.7 m',
             *('  '+line for line in (factory.lines or ['(bridge not built yet)'])),
             '  WARNING: with a lease the network\'s R/P/Y reach the motors. Flow signs and the VL53L5CX orientation are UNCONFIRMED on the bench;',
             '           flow is v/h (doubles at 0.50 m vs the 1.0 m it was trained at); once AUTO the admission is not checked again.',
             '           Exits: any R/P/Y stick movement -> M2, KILL, link gap / bridge fault. Keep KILL under your hand.']
    return lines
