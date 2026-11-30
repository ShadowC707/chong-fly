"""Shared assembly of the validated MVP controller: pinned system + coordinator overlay.

One implementation for the Standalone demo (demo/runner.py through demo/controllers.py) and for the Pi
(edge/flight_link, edge/mvp_pi_adapter.py), so a recorded sensor stream produces bit-identical commands on
both. This is a pure move of demo/controllers.py::install and demo/profiles.py's config table: the model
bundle, the network config files and the coordinator classes are untouched. The overlay profile that the
Standalone demo uses by default (and the MVP tag mvp-v1.0 ships) is `phased_failed_exit`.
"""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from edge.runtime import sha256
from edge.system import FlightSystem, RunConfig
from edge.pinned_system import build_pinned_system
from simulation.phased_coordinator import PhasedCoordinator

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROFILE = 'phased_failed_exit'

_CONFIGS = ROOT/'configs'
ORIGINAL_CONFIG = _CONFIGS/'mvp_runtime_v3.json'
CANDIDATE_A_CONFIG = _CONFIGS/'candidate_a_adaptive_tau_v1.json'
HISTORICAL_CANDIDATE_A_CONFIG = _CONFIGS/'demo_candidate_a.json'
PIPELINE_V1_CONFIG = _CONFIGS/'pipeline_v1.json'
PIPELINE_CONFIGS = {'pipeline_v1': PIPELINE_V1_CONFIG,
                    'pipeline_v1_r1': _CONFIGS/'pipeline_v1_r1.json',
                    'pipeline_v1_r2': _CONFIGS/'pipeline_v1_r2.json',
                    'pipeline_v1_r3': _CONFIGS/'pipeline_v1_r3.json',
                    'pipeline_v1_r3b': _CONFIGS/'pipeline_v1_r3b.json',
                    'pipeline_v1_r3b2': _CONFIGS/'pipeline_v1_r3b2.json',
                    'pipeline_v1_r4': _CONFIGS/'pipeline_v1_r4.json',
                    'pipeline_v1_r5': _CONFIGS/'pipeline_v1_r5.json',
                    'pipeline_v1_r6': _CONFIGS/'pipeline_v1_r6.json',
                    'pipeline_v1_r6b': _CONFIGS/'pipeline_v1_r6b.json',
                    'pipeline_v1_r7': _CONFIGS/'pipeline_v1_r7.json'}

OVERLAY_PROFILES = ('candidate_a_brake', 'phased_v2', 'phased_smooth', 'phased_recovery',
                    'phased_escape', 'phased_side_guard', 'phased_failed_exit', 'phased_failed_exit_jitter', 'phased_failed_exit_repeat_jitter', 'phased_swath', 'pipeline_v1',
                    'pipeline_v1_r1', 'pipeline_v1_r2', 'pipeline_v1_r3',
                    'pipeline_v1_r3b', 'pipeline_v1_r3b2', 'pipeline_v1_r4',
                    'pipeline_v1_r5', 'pipeline_v1_r6', 'pipeline_v1_r6b',
                    'pipeline_v1_r7')
PHASED_PROFILES = tuple(p for p in OVERLAY_PROFILES if p.startswith('phased_'))


def profile_config(mode, recorded_config_sha256=None):
    if mode == 'original':
        return ORIGINAL_CONFIG
    if (recorded_config_sha256 is not None and HISTORICAL_CANDIDATE_A_CONFIG.is_file()
            and sha256(HISTORICAL_CANDIDATE_A_CONFIG) == recorded_config_sha256):
        return HISTORICAL_CANDIDATE_A_CONFIG
    return CANDIDATE_A_CONFIG


def build_mvp_system(*, session_id, controller_mode=DEFAULT_PROFILE, seed=None, base_config=None,
                     config_path=None, recorded_config_sha256=None):
    """Pinned system for `controller_mode`, with the coordinator overlay installed when the mode is one.

    The demo calls it with its already loaded `base_config` and its seed; the Pi calls it with defaults.
    """
    if controller_mode not in ('original', 'candidate_a', *OVERLAY_PROFILES):
        raise ValueError('Unknown simulator controller')
    if base_config is None:
        base_config = RunConfig.from_json(config_path or profile_config(controller_mode, recorded_config_sha256))
    changes = dict(session_id=session_id)
    if seed is not None: changes['seed'] = seed
    system = build_pinned_system(replace(base_config, **changes))
    if controller_mode in OVERLAY_PROFILES:
        system = install(system, profile=controller_mode)
    return system


def install(system, *, profile='phased_v2', turn_envelope=None):
    if profile not in OVERLAY_PROFILES or (turn_envelope is not None and profile != 'phased_v2'):
        raise ValueError('Unknown or incompatible coordinator overlay')
    old=system.runtime.coordinator
    system_class = FlightSystem
    sources = ['edge/mvp_profile.py', 'demo/controllers.py']
    navigation = None
    options = dict(anti_rollback=old.anti_rollback, turn_latch=old.turn_latch, config=old.config,
                   stop_hover=old.stop_hover, behavior_config=old.behavior_config, seed=old.seed)
    if profile in PIPELINE_CONFIGS:
        from simulation.navigation_pipeline import NavigationPipeline, PipelineConfig
        from demo.pipeline_system import PipelineSystem
        pipeline_config = PipelineConfig.from_json(PIPELINE_CONFIGS[profile])
        options.update(anti_rollback=pipeline_config.anti_rollback, turn_latch=pipeline_config.turn_latch)
        new = NavigationPipeline(reference_id=system.config.session_id+'-mem', pipeline_config=pipeline_config,
                                 **options)
        navigation = new
        system_class = PipelineSystem
        overlay = 'navigation-pipeline-v1'
        sources.extend(('simulation/navigation_pipeline.py', 'demo/pipeline_system.py', 'demo/pipeline_adapter.py',
            'configs/'+PIPELINE_CONFIGS[profile].name, 'edge/empirical_corridor.py', 'edge/survey_heading.py',
            'edge/survey_memory.py', 'simulation/survey_heading_sensor.py'))
    elif profile == 'candidate_a_brake':
        from simulation.threat_gated_xy import ThreatGatedXYCoordinator
        new = ThreatGatedXYCoordinator(**options)
        overlay = 'threat-gated-brake-v1'
        sources.append('simulation/threat_gated_xy.py')
    else:
        sources.append('simulation/phased_coordinator.py')
        options['phased_config'] = getattr(old, 'phased_config', None)
        if profile == 'phased_v2':
            new = PhasedCoordinator(**options)
            overlay = 'brake-turn-clear-v2'
        else:
            from demo.yaw_experiment import YawHandoverSystem
            from simulation.phased_yaw import SmoothPhasedCoordinator
            from simulation.phased_recovery import RecoveryPhasedCoordinator, PocketEscapeCoordinator
            from simulation.side_clearance import SideClearanceCoordinator
            from simulation.failed_exit import FailedExitCoordinator
            from simulation.turn_jitter import TurnJitterCoordinator
            from simulation.repeat_jitter import RepeatJitterCoordinator
            cls = {'phased_smooth': SmoothPhasedCoordinator, 'phased_recovery': RecoveryPhasedCoordinator,
                   'phased_escape': PocketEscapeCoordinator, 'phased_side_guard': SideClearanceCoordinator,
                   'phased_failed_exit': FailedExitCoordinator, 'phased_failed_exit_jitter': TurnJitterCoordinator,
                   'phased_failed_exit_repeat_jitter': RepeatJitterCoordinator,
                   'phased_swath': SideClearanceCoordinator}[profile]
            new = cls(**options)
            overlay = {'phased_smooth': 'cosine-bounded-v1', 'phased_recovery': 'bounded-wait-retry-v1',
                       'phased_escape': 'consistent-direction-v1',
                       'phased_side_guard': 'recent-edge-yaw-restraint-v2',
                       'phased_failed_exit': 'bounded-failed-retry-v2',
                       'phased_failed_exit_jitter': 'seeded-exit-overturn-v1',
                       'phased_failed_exit_repeat_jitter': 'repeat-gated-exit-overturn-v1',
                       'phased_swath': 'observed-expansion-v1'}[profile]
            system_class = YawHandoverSystem
            sources.extend(('simulation/phased_yaw.py', 'demo/yaw_experiment.py'))
            if profile != 'phased_smooth':
                sources.append('simulation/phased_recovery.py')
            if profile in ('phased_side_guard', 'phased_failed_exit', 'phased_failed_exit_jitter', 'phased_failed_exit_repeat_jitter', 'phased_swath'):
                sources.append('simulation/side_clearance.py')
            if profile in ('phased_failed_exit', 'phased_failed_exit_jitter', 'phased_failed_exit_repeat_jitter'):
                sources.append('simulation/failed_exit.py')
            if profile in ('phased_failed_exit_jitter', 'phased_failed_exit_repeat_jitter'):
                sources.append('simulation/turn_jitter.py')
            if profile == 'phased_failed_exit_repeat_jitter':
                sources.append('simulation/repeat_jitter.py')
            if profile == 'phased_swath':
                from simulation.swath_navigation import SwathNavigation
                from demo.swath_system import SwathSystem
                navigation = SwathNavigation(new, system.config.session_id)
                system_class = SwathSystem
                sources.extend(('simulation/swath_navigation.py', 'edge/free_space_swath.py',
                    'edge/empirical_corridor.py', 'edge/survey_heading.py', 'edge/survey_memory.py',
                    'demo/swath_system.py', 'demo/swath_adapter.py', 'simulation/survey_heading_sensor.py'))
    envelope_contract=None
    if turn_envelope is not None:
        from simulation.turn_envelope import resolve_turn_config
        envelope_contract=turn_envelope.contract(new.phased_config)
        new.phased_config=resolve_turn_config(new.phased_config,turn_envelope)
    m=deepcopy(system.manifest)
    m['version'] = {'phased_v2': 'flight-system-phased-experiment-v2',
                    'phased_smooth': 'flight-system-yaw-shaping-experiment-v1'}.get(
                        profile, 'flight-system-standalone-navigation-v1')
    m['experiment']=dict(research_only=True,profile=profile,overlay=overlay,active_bundle_unchanged=True)
    if system_class is not FlightSystem and profile not in PIPELINE_CONFIGS:
        m['experiment']['handover_sync'] = 'After bridge engagement: issued reference yaw'
    if envelope_contract is not None:
        m['version']='flight-system-turn-envelope-experiment-v1'
        m['experiment']['turn_envelope']=envelope_contract
        m['experiment']['overlay']='brake-turn-clear-v2-with-turn-envelope'
        sources.append('simulation/turn_envelope.py')
    for name in sources:
        p = ROOT/name
        m['executed_modules'][p.name] = dict(path=str(p), sha256=sha256(p))
    m['resolved']['coordinator']=new.contract()
    m['limitations'].append('Experimental coordinator overlay; not deployment admission.')
    system.runtime.coordinator=new
    result = system_class(system.config,system.runtime,m)
    if navigation is not None:
        result.navigation = navigation
    return result

