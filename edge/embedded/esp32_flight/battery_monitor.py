"""Battery watchdog for gpw70_udp_sender.py: pure assessment logic + a non-blocking beeper.

Two independent ladders, a level is raised when EITHER one reaches it:

  consumed capacity (the FC's mAh counter from telemetry, as a share of --battery-mah):
      >= 60 %  WARN    yellow banner + one beep every 5 s
      >= 70 %  LAND    "СІДАЙ" banner + continuous beeping (only while armed)
      >= 80 %  NO-ARM  arming is refused
  per-cell voltage, compensated for the sag under load:  vcell_rest = (vbat + I * R) / cells
      <  3.60 V  WARN,   < 3.50 V  NO-ARM,   < 3.30 V  LAND

Notes that matter when you rely on it:
  * The FC's mAh counter starts from 0 every time the battery is connected: it does NOT know that a pack was
    already used. For a used pack only the voltage ladder (and your own bookkeeping) protects you.
  * R is the pack's total internal resistance. A TOO HIGH R makes the voltage alarms fire LATER than the raw
    reading (the compensation only ever adds to the voltage); a lower R is the safe side. mAh is the primary guard.
  * The voltage in the MSP telemetry is smoothed by the FC (it lags a load step), so the compensated value is an
    estimate, not a measurement.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Callable

VCELL_MAX_DETECT = 4.40       # LiHV: cells = int(vbat / 4.40) + 1
VCELL_WARN = 3.60
VCELL_NO_ARM = 3.50
VCELL_LAND_NOW = 3.30
MAH_WARN_PCT = 60.0
MAH_LAND_PCT = 70.0
MAH_NO_ARM_PCT = 80.0
DEFAULT_CAPACITY_MAH = 450      # EFFECTIVE capacity for this pack (nominal 550; the 06.12 pack collapsed at 464 counted mAh)
DEFAULT_R_MOHM = 60.0         # whole pack; fitted on the 06.12 flight (Blackbox 61, MSP CSV 60; per-bin fits 45..75)

BEEP_WARN_PERIOD_S = 5.0
BEEP_CONTINUOUS_PERIOD_S = 0.6
SOUND_CANDIDATES = (
    "/usr/share/sounds/freedesktop/stereo/dialog-warning.oga",
    "/usr/share/sounds/freedesktop/stereo/bell.oga",
    "/usr/share/sounds/freedesktop/stereo/alarm-clock-elapsed.oga",
)


def detect_cells(vbat: float, forced_cells: int) -> int:
    if forced_cells > 0:
        return forced_cells
    if vbat < 2.0:
        return 0
    return max(1, min(6, int(vbat / VCELL_MAX_DETECT) + 1))


class CellLatch:
    """Cell count for the whole session: auto-detection can only go UP.

    Detecting per frame (vbat / 4.40 V) flips a 3S pack that has sagged below 8.8 V to "2S at 4.35 V/cell", i.e.
    exactly when it is in trouble. The count is taken from the first readings (a healthy pack) and then kept.
    Start the sender with --cells 3 if it may be started on a deeply discharged pack.
    """

    def __init__(self, forced: int = 0) -> None:
        self.forced = forced
        self.count = 0

    def update(self, vbat: float) -> int:
        if self.forced > 0:
            return self.forced
        self.count = max(self.count, detect_cells(vbat, 0))
        return self.count


@dataclass(frozen=True)
class BatteryStatus:
    cells: int                 # 0 = unknown (no voltage yet): the voltage ladder is skipped
    vbat: float
    vcell: float               # raw, per cell (0 when cells == 0)
    vcell_rest: float          # compensated for the sag, per cell (0 when cells == 0)
    amps: float
    mah: int
    mah_pct: float | None      # None when the capacity is 0 (mAh ladder disabled)
    warn: bool                 # always True when land or no_arm is
    land: bool
    no_arm: bool
    reasons: tuple[str, ...]   # which ladder step(s) are active, for the HUD / notices

    def describe(self) -> str:
        parts = []
        if self.cells > 0:
            parts.append(f"{self.vbat:.2f}V ({self.vcell:.2f}V/c, rest {self.vcell_rest:.2f}V/c at {self.amps:.0f}A)")
        if self.mah_pct is not None:
            parts.append(f"{self.mah}mAh = {self.mah_pct:.0f}%")
        return ", ".join(parts) + (f" [{'; '.join(self.reasons)}]" if self.reasons else "")


def assess_battery(vbat: float, amps: float, mah: int, forced_cells: int = 0,
                   capacity_mah: int = DEFAULT_CAPACITY_MAH, r_mohm: float = DEFAULT_R_MOHM) -> BatteryStatus:
    cells = detect_cells(vbat, forced_cells)
    amps_c = max(0.0, float(amps))                    # a negative reading (sensor offset) never lowers the estimate
    vcell = (vbat / cells) if cells > 0 else 0.0
    vrest = ((vbat + amps_c * (r_mohm / 1000.0)) / cells) if cells > 0 else 0.0
    pct = (100.0 * mah / capacity_mah) if capacity_mah > 0 else None

    warn = land = no_arm = False
    reasons: list[str] = []
    if pct is not None:                               # one reason per ladder: only the highest step reached
        for step_pct in (MAH_NO_ARM_PCT, MAH_LAND_PCT, MAH_WARN_PCT):
            if pct >= step_pct:
                reasons.append(f"mAh {pct:.0f}% (>={step_pct:.0f}%)")
                break
        no_arm = pct >= MAH_NO_ARM_PCT
        land = pct >= MAH_LAND_PCT
        warn = pct >= MAH_WARN_PCT
    if cells > 0:
        for step_v in (VCELL_LAND_NOW, VCELL_NO_ARM, VCELL_WARN):
            if vrest < step_v:
                reasons.append(f"{vrest:.2f} V/c rest (<{step_v:.2f})")
                break
        land = land or vrest < VCELL_LAND_NOW
        no_arm = no_arm or vrest < VCELL_NO_ARM
        warn = warn or vrest < VCELL_WARN
    warn = warn or land or no_arm
    return BatteryStatus(cells, float(vbat), vcell, vrest, amps_c, int(mah), pct, warn, land, no_arm, tuple(reasons))


class Beeper:
    """The terminal bell (\\a) plus, if available, a short sound through paplay (or `beep`).

    Never blocks: the player is started with Popen and not waited for; at most one player runs at a time, a
    finished one is reaped on the next call. Every alarm has its own `key`, so a fast alarm does not starve a slow one.
    """

    def __init__(self, write: Callable[[str], None], audio: bool = True, sound: str | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 popen: Callable[..., subprocess.Popen] = subprocess.Popen,
                 which: Callable[[str], str | None] = shutil.which,
                 exists: Callable[[str], bool] | None = None) -> None:
        self._write = write
        self._clock = clock
        self._popen = popen
        self._last: dict[str, float] = {}
        self._proc: subprocess.Popen | None = None
        self.player: list[str] | None = None
        self.bells = 0
        self.spawns = 0
        if audio:
            exists = exists or os.path.exists
            paplay = which("paplay")
            if paplay:
                files = ([sound] if sound else list(SOUND_CANDIDATES))
                found = next((f for f in files if exists(f)), None)
                if found:
                    self.player = [paplay, found]
            if self.player is None and which("beep"):
                self.player = [which("beep") or "beep", "-f", "1000", "-l", "150"]

    def beep(self) -> None:
        self._write("\a")
        self.bells += 1
        self._reap()
        if self.player is not None and self._proc is None:
            try:
                self._proc = self._popen(self.player, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL)
                self.spawns += 1
            except OSError:
                self.player = None                  # the player vanished / is not executable: bell only from now on

    def pulse(self, key: str, period_s: float, now: float | None = None) -> bool:
        """Beep if `period_s` has passed since this key last beeped. Returns True when it beeped."""
        now = self._clock() if now is None else now
        last = self._last.get(key)
        if last is not None and now - last < period_s:
            return False
        self._last[key] = now
        self.beep()
        return True

    def silence(self, key: str) -> None:
        """The alarm is over: its next occurrence beeps at once instead of waiting out the old period."""
        self._last.pop(key, None)

    def _reap(self) -> None:
        if self._proc is not None and self._proc.poll() is not None:
            self._proc = None

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.terminate()
            except OSError:
                pass
            self._proc = None
