"""
edge/embedded/esp32_main/sensor_hub_client.py
=============================================
Python client and live 8x8 radar dashboard for reading pre-filtered sensor
frames streamed by the ESP32-S3 C++ Sensor Hub firmware over USB CDC (/dev/ttyACM*).

Usage for teammates (on Raspberry Pi 4 or PC):
----------------------------------------------
    from edge.embedded.esp32_main.sensor_hub_client import ESP32SensorHubClient

    with ESP32SensorHubClient() as hub:
        frame = hub.read_frame()
        vec_67d = frame.to_chong_fly_67d()   # Ready for Drosophila connectome policy!
"""

from __future__ import annotations

from dataclasses import dataclass, field
import glob
import json
import sys
from typing import List, Optional, Sequence
import serial

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    HAS_NUMPY = False


@dataclass
class CleanESP32SensorFrame:
    timestamp_ms: int
    sensors_ok: List[int]        # [vl53l0x_ok, vl53l5cx_ok, pmw3901_ok]
    alt_m: float                 # Filtered downward distance (m)
    alt_valid: bool              # True if VL53L0X reading is valid
    velocity_z_mps: float        # Filtered vertical velocity dz/dt (m/s)
    flow_x_norm: float           # Filtered optical flow X in [-1.0, 1.0]
    flow_y_norm: float           # Filtered optical flow Y in [-1.0, 1.0]
    flow_valid: bool             # True if PMW3901 surface quality >= threshold
    surface_quality: int         # Raw PMW3901 SQUAL (0..255)
    light_norm: float            # Filtered GL5528 ambient light in [0.0, 1.0]
    light_adc_raw: int           # Raw 12-bit ADC value (0..4095)
    is_low_light: bool           # Hysteresis warning flag for low ambient light
    tof_depth_norm: Sequence[float]  # 64 normalized distances in [0.0, 1.0] (1.0 = clear 3.5m)
    flow_dx_raw: int = 0         # Raw pixel displacement count X
    flow_dy_raw: int = 0         # Raw pixel displacement count Y
    target_status: Sequence[int] = field(default_factory=list)      # 64 ST ULD status codes (0..255)
    raw_distance_mm: Sequence[int] = field(default_factory=list)    # 64 raw distances (mm)

    @property
    def alt_norm(self) -> float:
        val = self.alt_m / 6.0
        return max(0.0, min(1.0, float(val)))

    def tof_grid_8x8(self, as_meters: bool = False):
        """Returns 8x8 matrix of depths.

        If as_meters=True, values are scaled to physical meters in [0.02, 3.50].
        If as_meters=False (default), values are normalized in [0.0, 1.0].
        """
        raw = list(self.tof_depth_norm)
        if as_meters:
            raw = [x * 3.5 for x in raw]
        grid = [raw[r * 8 : (r + 1) * 8] for r in range(8)]
        if HAS_NUMPY:
            return np.asarray(grid, dtype=np.float32)
        return grid

    def to_chong_fly_66d(self):
        """Returns [FlowX, FlowY, ToF_00 ... ToF_63] (66-D vector)."""
        vec = [self.flow_x_norm, self.flow_y_norm] + list(self.tof_depth_norm)
        if HAS_NUMPY:
            return np.asarray(vec, dtype=np.float32)
        return vec

    def to_chong_fly_67d(self):
        """Returns [FlowX, FlowY, LaserAltNorm, ToF_00 ... ToF_63] (67-D vector)."""
        vec = [self.flow_x_norm, self.flow_y_norm, self.alt_norm] + list(self.tof_depth_norm)
        if HAS_NUMPY:
            return np.asarray(vec, dtype=np.float32)
        return vec


class ESP32SensorHubClient:
    """Serial client that parses 50 Hz filtered JSON frames from ESP32-S3."""

    def __init__(self, port: Optional[str] = None, baudrate: int = 921600, timeout: float = 1.0):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self._ser: Optional[serial.Serial] = None

    @staticmethod
    def auto_detect_port() -> str:
        candidates = sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))
        if not candidates:
            raise FileNotFoundError("No /dev/ttyACM* or /dev/ttyUSB* serial ports found")
        return candidates[0]

    def open(self) -> None:
        if self._ser is None or not self._ser.is_open:
            target_port = self.port or self.auto_detect_port()
            self._ser = serial.Serial(target_port, self.baudrate, timeout=self.timeout)
            self._ser.reset_input_buffer()

    def close(self) -> None:
        if self._ser is not None and self._ser.is_open:
            try:
                self._ser.close()
            except Exception:
                pass

    def __enter__(self) -> ESP32SensorHubClient:
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def read_frame(self, max_retries: int = 60) -> CleanESP32SensorFrame:
        """Reads and parses the next valid filtered sensor frame from the ESP32-S3."""
        import time

        for _ in range(max_retries):
            try:
                if self._ser is None or not self._ser.is_open:
                    self.open()
                assert self._ser is not None
                raw_line = self._ser.readline()
            except (serial.SerialException, OSError):
                self.close()
                time.sleep(0.3)
                continue
            if not raw_line:
                continue
            line = raw_line.decode("utf-8", errors="ignore").strip()
            brace_idx = line.find("{")
            if brace_idx > 0:
                line = line[brace_idx:]
            if not line.startswith("{") or not line.endswith("}"):
                continue
            try:
                data = json.loads(line)
                tof_list = [float(x) for x in data["tof"]]
                if len(tof_list) != 64:
                    continue
                tof_arr = np.asarray(tof_list, dtype=np.float32) if HAS_NUMPY else tof_list
                return CleanESP32SensorFrame(
                    timestamp_ms=int(data["ts"]),
                    sensors_ok=list(data.get("ok", [1, 1, 1])),
                    alt_m=float(data["alt_m"]),
                    alt_valid=bool(data["alt_v"]),
                    velocity_z_mps=float(data["vz"]),
                    flow_x_norm=float(data["fx"]),
                    flow_y_norm=float(data["fy"]),
                    flow_valid=bool(data["fv"]),
                    surface_quality=int(data.get("squal", 0)),
                    light_norm=float(data["light"]),
                    light_adc_raw=int(data.get("adc", 0)),
                    is_low_light=bool(data["dark"]),
                    tof_depth_norm=tof_arr,
                    flow_dx_raw=int(data.get("dx", 0)),
                    flow_dy_raw=int(data.get("dy", 0)),
                    target_status=[int(x) for x in data.get("st", [])],
                    raw_distance_mm=[int(x) for x in data.get("raw", [])],
                )
            except (KeyError, ValueError, json.JSONDecodeError):
                continue
        raise TimeoutError("No valid JSON sensor frame received from ESP32-S3")


def _format_tof_cell(norm_val: float) -> str:
    """Formats a single zone of the 8x8 ToF matrix with ANSI color & distance in cm."""
    dist_cm = int(round(norm_val * 350.0))
    if dist_cm <= 25:
        # Red alert: very close (< 25 cm)
        return f"\033[1;41;97m {dist_cm:3d}cm \033[0m"
    if dist_cm <= 60:
        # Orange/Yellow: close hand/obstacle (25..60 cm)
        return f"\033[1;43;30m {dist_cm:3d}cm \033[0m"
    if dist_cm <= 150:
        # Green: medium range (60..150 cm)
        return f"\033[1;42;30m {dist_cm:3d}cm \033[0m"
    if dist_cm < 340:
        # Cyan/Blue: far range (150..340 cm)
        return f"\033[0;36m {dist_cm:3d}cm \033[0m"
    # Clear sky (>= 3.4 m)
    return "\033[2;37m  ---  \033[0m"


def _render_dashboard(frame: CleanESP32SensorFrame) -> str:
    """Builds an interactive terminal radar dashboard for all 4 sensors."""
    lines = ["\033[H"]  # Move cursor to top-left without flicker
    lines.append("╔════════════════════════════════════════════════════════════════════╗")
    lines.append(
        f"║  CHONG-FLY ESP32-S3 SENSOR HUB  |  Uptime: {frame.timestamp_ms / 1000.0:7.2f} s  |  50 Hz    ║"
    )
    lines.append("╠════════════════════════════════════════════════════════════════════╣")

    # 1. Altimeter (VL53L0X)
    alt_cm = frame.alt_m * 100.0
    alt_bar_len = int(max(0.0, min(1.0, frame.alt_m / 1.5)) * 25)
    alt_bar = "█" * alt_bar_len + "░" * (25 - alt_bar_len)
    alt_status = "\033[92mOK\033[0m" if frame.alt_valid else "\033[91mOUT\033[0m"
    lines.append(
        f"║ 1. VL53L0X (Висотомір): {alt_cm:6.1f} cm [{alt_bar}] ({alt_status}, vz={frame.velocity_z_mps:+.2f}m/s) ║"
    )

    fx, fy = frame.flow_x_norm, frame.flow_y_norm
    if frame.flow_valid:
        if frame.surface_quality >= 80:
            squal_tag = "\033[92mEXCELLENT\033[0m"
        elif frame.surface_quality >= 50:
            squal_tag = "\033[92mGOOD\033[0m"
        else:
            squal_tag = "\033[93mFAIR\033[0m"
        flow_status = f"\033[92mOK\033[0m ({squal_tag})"
    elif frame.alt_valid and frame.alt_m < 0.06:
        flow_status = "\033[94mGROUND (focal floor)\033[0m"
    else:
        flow_status = "\033[91mLOW_Q\033[0m"
    lines.append(
        f"║ 2. PMW3901 (Опт.Потік): X={fx:+6.3f}  Y={fy:+6.3f} (dx={frame.flow_dx_raw:+3d}, dy={frame.flow_dy_raw:+3d}) SQUAL={frame.surface_quality:3d} [{flow_status}] ║"
    )

    # 3. Photoresistor (GL5528)
    light_pct = frame.light_norm * 100.0
    l_bar_len = int(max(0.0, min(1.0, frame.light_norm)) * 20)
    l_bar = "▓" * l_bar_len + "░" * (20 - l_bar_len)
    dark_str = "\033[93mDARK\033[0m" if frame.is_low_light else "\033[92mBRIGHT\033[0m"
    lines.append(
        f"║ 3. GL5528  (Світло)   : {light_pct:5.1f}%   [{l_bar}] ADC={frame.light_adc_raw:4d} ({dark_str})   ║"
    )

    lines.append("╠════════════════════════════════════════════════════════════════════╣")
    lines.append("║ 4. VL53L5CX (Матриця 8x8 — піднеси долоню перед датчиком!):        ║")
    lines.append("║    [Червоний <25см] [Жовтий <60см] [Зелений <150см] [--- Чисто]    ║")
    lines.append("╟────────────────────────────────────────────────────────────────────╢")

    tof = list(frame.tof_depth_norm)
    for r in range(8):
        row_cells = [_format_tof_cell(tof[r * 8 + c]) for c in range(8)]
        lines.append("║    " + "".join(row_cells) + "        ║")

    lines.append("╚════════════════════════════════════════════════════════════════════╝")
    lines.append(" Натисни Ctrl+C для виходу (або запусти з --raw для звичайного логу) ")
    return "\n".join(lines)


def _render_diagnostics(frame: CleanESP32SensorFrame) -> str:
    """Renders comprehensive hardware diagnostics (filtered, raw mm, and status codes)."""
    lines = ["\033[H"]
    lines.append("╔═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════╗")
    lines.append(
        f"║ CHONG-FLY HARDWARE DIAGNOSTICS | Uptime: {frame.timestamp_ms / 1000.0:7.2f}s | Alt={frame.alt_m * 100.0:5.1f}cm | SQUAL={frame.surface_quality:3d} ║"
    )
    lines.append("╠═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════╣")
    lines.append("║ FILTERED DEPTH (cm)               │ RAW DISTANCE (mm) [<60mm = lens xtalk] │ ST STATUS CODES [5=100%, 9=50%]    ║")
    lines.append("╟───────────────────────────────────┼────────────────────────────────────────┼────────────────────────────────────╢")
    for r in range(8):
        f_cells = " ".join(f"{int(round(frame.tof_depth_norm[r * 8 + c] * 350.0)):4d}" for c in range(8))
        raw_cells = " ".join(
            f"{frame.raw_distance_mm[r * 8 + c]:4d}" if frame.raw_distance_mm else "   -" for c in range(8)
        )
        st_cells = " ".join(
            f"{frame.target_status[r * 8 + c]:4d}" if frame.target_status else "   -" for c in range(8)
        )
        lines.append(f"║ {f_cells}  │  {raw_cells}  │  {st_cells}  ║")
    lines.append("╚═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════╝")
    lines.append(" Підказка: Якщо в RAW стовпчики 0..2 мають < 60 мм (7..30 мм) при ST=5 — це перевідбиття пластикової лінзи! ")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Live monitor for Chong-Fly ESP32-S3 Sensor Hub")
    parser.add_argument("-n", "--count", type=int, default=0, help="Number of frames to read (0 = infinite)")
    parser.add_argument("-p", "--port", type=str, default=None, help="Serial port (default: auto-detect)")
    parser.add_argument("--raw", action="store_true", help="Print line-by-line text instead of 8x8 dashboard")
    parser.add_argument("--matrix", action="store_true", help="Display 8x8 dashboard mode even with -n COUNT")
    parser.add_argument("--diag", action="store_true", help="Display 8x8 side-by-side hardware diagnostics (filtered, raw mm, ST status)")
    args = parser.parse_args()

    show_diag = args.diag
    show_matrix = (args.matrix or (not args.raw and args.count == 0)) and not show_diag

    try:
        with ESP32SensorHubClient(port=args.port) as client:
            if show_matrix or show_diag:
                sys.stdout.write("\033[2J\033[H")  # Clear screen once for dashboard
            idx = 0
            while args.count <= 0 or idx < args.count:
                frame = client.read_frame()
                if show_diag:
                    sys.stdout.write(_render_diagnostics(frame))
                    sys.stdout.flush()
                elif show_matrix:
                    sys.stdout.write(_render_dashboard(frame))
                    sys.stdout.flush()
                else:
                    tof_min = min(frame.tof_depth_norm)
                    tof_max = max(frame.tof_depth_norm)
                    print(
                        f"[{frame.timestamp_ms:7d} ms] ok={frame.sensors_ok} | "
                        f"Alt: {frame.alt_m:.3f}m (v={int(frame.alt_valid)}, vz={frame.velocity_z_mps:+.2f}m/s) | "
                        f"Flow: ({frame.flow_x_norm:+.3f}, {frame.flow_y_norm:+.3f}, dx={frame.flow_dx_raw:+3d}, dy={frame.flow_dy_raw:+3d}) SQUAL={frame.surface_quality:3d} | "
                        f"Light: {frame.light_norm:.2f} (ADC={frame.light_adc_raw:4d}, dark={int(frame.is_low_light)}) | "
                        f"ToF 8x8: [{tof_min:.2f} .. {tof_max:.2f}]"
                    )
                idx += 1
    except KeyboardInterrupt:
        print("\nЗупинено користувачем.")
