"""PiHardwareAdapter (wire v1 / CFHW frames) with the MVP coordinator overlay.

edge/pi_hardware_adapter.py is a protected, hash-pinned module (.gitattributes `-text`) that assembles the base
XYCoordinator system. This subclass leaves it untouched and installs the same overlay the Standalone demo uses
(edge/mvp_profile.py), so the wire-v1 path and the esp32_flight path run the same brain.
"""
from .mvp_profile import DEFAULT_PROFILE, install
from .pi_hardware_adapter import PiHardwareAdapter


class MvpPiHardwareAdapter(PiHardwareAdapter):
    def __init__(self, config, *, session_id, clock_mapping, controller_mode=DEFAULT_PROFILE):
        super().__init__(config, session_id=session_id, clock_mapping=clock_mapping)
        self.controller_mode = controller_mode
        self.system = install(self.system, profile=controller_mode)
