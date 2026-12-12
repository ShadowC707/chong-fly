"""Relaxed sensor-freshness budgets for the live gym test, applied IN MEMORY ONLY (runner `--relaxed-budgets`).

Why two places. A telemetry frame is judged twice: by the adapter (`AdapterConfig.budgets`, decides whether a tick happens at all) and
again by the bridge's own `SensorTracker` (`edge/flight_bridge.py`, budgets come from the pinned config, 40 ms by default) which FAULTS
on a sample the adapter let through. Relaxing only the adapter turns skipped ticks into bridge faults (replay of the 12.12 23:12 log:
+98 'attitude: stale/future measurement', +34 'flow: ...'), so both are changed together.

Nothing on disk is touched: no file of `edge/` or `simulation/` is edited, the pinned config and its hash are not read for writing.
`FlightBridge` admission (height window, clearance, throttle / attitude / yaw agreement) is NOT changed here: see `describe()`.
"""
from dataclasses import replace

from .core import CoreConfig
from .sensors import AdapterConfig

# Same numbers as logs/gym_1211_adapter_budgets.json (attitude 60 ms, flow 50 ms). Altitude and ToF keep their pinned values.
RELAXED = dict(attitude_max_age_s=0.06, flow_max_age_s=0.05)


def _fmt(budgets):
    return ', '.join(f'{name.replace("_max_age_s", "")} {getattr(budgets, name)*1e3:.0f} ms'
                     for name in ('attitude_max_age_s', 'flow_max_age_s', 'altitude_max_age_s', 'tof_max_age_s'))


def relax_adapter_config(adapter_config=None):
    """A copy of `adapter_config` (default AdapterConfig) with the relaxed budgets; the argument is not modified."""
    config = adapter_config or AdapterConfig()
    return replace(config, budgets=replace(config.budgets, **RELAXED))


class RelaxedSystemFactory:
    """`system_factory` for FlightLinkCore: the pinned system, with the bridge's SensorTracker rebuilt on the relaxed budgets.

    Called again on every system rebuild (ESP restart), so the relaxed budgets survive it. `lines` records what was changed."""

    def __init__(self, profile=None):
        self.profile = profile or CoreConfig().profile
        self.lines = []

    def __call__(self, session_id):
        from edge.mvp_profile import build_mvp_system
        from edge.sensors import SensorTracker
        system = build_mvp_system(session_id=session_id, controller_mode=self.profile)
        tracker = system.bridge.sensor_tracker
        if tracker is None:
            raise RuntimeError('the bridge has no SensorTracker: relaxed budgets would change its sensor mode, refusing')
        before, after = tracker.budgets, replace(tracker.budgets, **RELAXED)
        system.bridge.sensor_tracker = SensorTracker(after)   # this instance only; altitude budget unchanged (the bridge's own
        #                                                      altitude <= controller check is not re-run, it is not raised)
        if not self.lines:
            self.lines = [f'bridge SensorTracker (edge/flight_bridge.py:80): {_fmt(before)}  ->  {_fmt(after)}']
        return system


def describe(adapter_before, adapter_after, factory, *, gym=False):
    """The exact lines the runner prints at start. `gym`: the gym profile (gym_profile.py) is on too, which changes the admission lines."""
    if gym:
        admission = [
            '  NOT changed here: edge/sensors.py, edge/flight_bridge.py, edge/mvp_profile.py, the pinned config, the altitude/ToF budgets.',
            '  The bridge admission is changed separately, in memory, by --gym-profile (next block).',
        ]
    else:
        admission = [
            '  NOT changed: edge/sensors.py, edge/flight_bridge.py, edge/mvp_profile.py, the pinned config, the altitude/ToF budgets,',
            '               and the bridge admission (|h-1.0| <= 0.10 m, ToF clearance >= 0.95 m, throttle/attitude/yaw agreement).',
            '  WARNING: relaxed budgets alone do not make the bridge issue a lease; at the 0.50 m of M5 the admission still refuses (docs section 11.1).',
        ]
    return [
        'RELAXED BUDGETS (in memory only; no file is changed):',
        f'  adapter AdapterConfig.budgets: {_fmt(adapter_before.budgets)}  ->  {_fmt(adapter_after.budgets)}',
        '  ' + (factory.lines[0] if factory.lines else 'bridge SensorTracker: (not built yet)'),
        *admission,
    ]
