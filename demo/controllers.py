"""Explicit simulator-only assembly of the validated research controller.

The implementation moved to edge/mvp_profile.py so that the Pi runner builds the very same system; this module
keeps the historical import path (`demo.controllers.install`, `OVERLAY_PROFILES`, `PIPELINE_CONFIGS`).
"""
from edge.mvp_profile import OVERLAY_PROFILES, PIPELINE_CONFIGS, ROOT, build_mvp_system, install  # noqa: F401
