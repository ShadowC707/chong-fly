"""Unit tests for 282-byte FlightTelemUdpPacket decoding, plot_flight link panel, and sender yaw curve."""
from __future__ import annotations

import csv
import struct
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT / "tools" / "bench", REPO_ROOT / "edge" / "embedded" / "esp32_flight"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import flight_logger  # noqa: E402
import gpw70_udp_sender  # noqa: E402


def _make_v2_packet(
    seq: int = 42,
    esp_ts_us: int = 123_456_000,
    echo_us: int = 100_000,
    uptime_ms: int = 123_456,
    boot_count: int = 7,
    reset_reason: int = 1,
    wifi_rssi_dbm: int = -48,
    link_loss_total: int = 0,
    link_loss_while_armed: int = 0,
    rc_gap_ms: int = 20,
    max_rc_gap_1s_ms: int = 21,
    max_rc_gap_ms: int = 24,
    status_flags: int = 0x05,
    active_mode: int = 3,
) -> bytes:
    fields = [
        flight_logger.FLIGHT_TELEM_MAGIC,
        seq,
        esp_ts_us,
        echo_us,
        20000,  # crsf_period_us
        0,      # msp_crc_errors
        active_mode,
        0,      # prev_mode
        1,      # mode_reason = USER_REQ
        status_flags,
        1300,   # hover_cal_pwm
        1310,   # hover_est_pwm
        25,     # hover_est_samples
        500,    # target_height_mm
        4, 5, 12, 15, 45,       # ages ms
        15, -20, 180,           # roll_x10, pitch_x10, yaw
        0, 0, 2048,             # acc_raw
        1, -1, 0,               # gyro_raw
        1500, 1500, 1250, 1500, # crsf_ch
        1500, 1500, 1500, 1250, 1900,  # msp_rc
        1220, 1230, 1225, 1228,        # motor_out
        12000, 12100, 11980, 12050,    # rpm
        0, 0, 0, 0,                    # dshot_err_x100
        1245, 340, 85,                 # vbat_cv, amps_ca, mah
        482, 500, 5, 100,              # alt
        0, 0, 0, 0, 110,               # flow + squal
        50,                            # tof_sample_id
        *([1200] * 64),                # tof_dist_mm
        uptime_ms,
        boot_count,
        reset_reason,
        wifi_rssi_dbm,
        link_loss_total,
        link_loss_while_armed,
        rc_gap_ms,
        max_rc_gap_1s_ms,
        max_rc_gap_ms,
        0,                             # placeholder crc16
    ]
    raw = flight_logger.FLIGHT_TELEM_STRUCT.pack(*fields)
    crc = flight_logger.crc16_ccitt(raw[:-2])
    return raw[:-2] + struct.pack("<H", crc)


def test_decode_telem_282b_diag_fields() -> None:
    pkt = _make_v2_packet(
        seq=77,
        uptime_ms=98_765,
        boot_count=12,
        reset_reason=9,  # BROWNOUT
        wifi_rssi_dbm=-53,
        link_loss_total=3,
        link_loss_while_armed=1,
        rc_gap_ms=22,
        max_rc_gap_1s_ms=25,
        max_rc_gap_ms=215,
    )
    assert len(pkt) == 282
    row = flight_logger.decode_telem(pkt, rx_mono_us=104_200)
    assert row is not None
    assert row["seq"] == 77
    assert row["rtt_ms"] == 4.2
    assert row["uptime_ms"] == 98_765
    assert row["uptime_s"] == 98.765
    assert row["boot_count"] == 12
    assert row["reset_reason_code"] == 9
    assert row["reset_reason"] == "BROWNOUT"
    assert row["wifi_rssi_dbm"] == -53
    assert row["link_loss_total"] == 3
    assert row["link_loss_while_armed"] == 1
    assert row["rc_gap_ms"] == 22
    assert row["max_rc_gap_1s_ms"] == 25
    assert row["max_rc_gap_ms"] == 215
    assert row["armed"] == 1
    assert row["hover_cal_src"] == "none"

    pkt_nvs = _make_v2_packet(status_flags=(1 << 7) | (1 << 12))
    pkt_snd = _make_v2_packet(status_flags=(1 << 7))
    assert flight_logger.decode_telem(pkt_nvs, 104_200)["hover_cal_src"] == "NVS"
    assert flight_logger.decode_telem(pkt_snd, 104_200)["hover_cal_src"] == "sender"

    # STAGE1 RC HOLD (status bit 13) is exposed as rc_hold and is independent of the other flags
    assert row["rc_hold"] == 0
    pkt_hold = _make_v2_packet(status_flags=0x01 | (1 << 13))
    assert flight_logger.decode_telem(pkt_hold, 104_200)["rc_hold"] == 1
    assert flight_logger.decode_telem(pkt_hold, 104_200)["armed"] == 1


def test_decode_telem_264b_legacy_compat() -> None:
    v2 = _make_v2_packet(seq=10, esp_ts_us=50_000_000)
    legacy_body = v2[:-20]  # Strip 18-byte diag block + 2-byte v2 CRC
    crc = flight_logger.crc16_ccitt(legacy_body)
    legacy_pkt = legacy_body + struct.pack("<H", crc)
    assert len(legacy_pkt) == 264
    row = flight_logger.decode_telem(legacy_pkt, rx_mono_us=105_000)
    assert row is not None
    assert row["seq"] == 10
    assert row["uptime_ms"] == 50_000
    assert row["wifi_rssi_dbm"] == -127
    assert row["link_loss_total"] == 0
    assert row["link_loss_while_armed"] == 0


def test_timing_summary_esp_health_and_reboot_detection() -> None:
    r1 = flight_logger.decode_telem(
        _make_v2_packet(
            seq=1, uptime_ms=10_000, boot_count=5, wifi_rssi_dbm=-46,
            link_loss_total=1, link_loss_while_armed=0, rc_gap_ms=20, max_rc_gap_ms=22,
        ),
        rx_mono_us=102_000,
    )
    r2 = flight_logger.decode_telem(
        _make_v2_packet(
            seq=2, uptime_ms=500, boot_count=6, reset_reason=4, wifi_rssi_dbm=-54,
            link_loss_total=3, link_loss_while_armed=1, rc_gap_ms=240, max_rc_gap_ms=240,
        ),
        rx_mono_us=122_000,
    )
    assert r1 is not None and r2 is not None
    s = flight_logger.compute_timing_summary([r1, r2])
    h = s["esp_health"]
    assert h["uptime_monotonic"] is False
    assert h["boot_count_start"] == 5 and h["boot_count_end"] == 6
    assert h["reboot_detected"] is True
    assert h["reset_reason"] == "PANIC"
    assert h["wifi_rssi_dbm_mean"] == -50.0
    assert h["wifi_rssi_dbm_min"] == -54
    assert h["link_loss_total_end"] == 3
    assert h["link_loss_total_in_session"] == 2
    assert h["link_loss_while_armed_end"] == 1
    assert h["max_rc_gap_ms_end"] == 240


def test_sender_yaw_deadband_and_expo_curve() -> None:
    assert gpw70_udp_sender.axis_to_us(0, deadband=0.08, expo=0.30) == 1500
    assert gpw70_udp_sender.axis_to_us(int(0.079 * 32767), deadband=0.08, expo=0.30) == 1500
    assert gpw70_udp_sender.axis_to_us(-int(0.079 * 32767), deadband=0.08, expo=0.30) == 1500

    just_above = gpw70_udp_sender.axis_to_us(int(0.085 * 32767), deadband=0.08, expo=0.30)
    assert 1500 <= just_above <= 1503

    raw_mid = int(round(0.54 * 32767))
    us_linear = gpw70_udp_sender.axis_to_us(raw_mid, deadband=0.08, expo=0.0)
    us_expo = gpw70_udp_sender.axis_to_us(raw_mid, deadband=0.08, expo=0.30)
    assert abs(us_linear - 1750) <= 1
    assert us_expo < us_linear - 50

    assert gpw70_udp_sender.axis_to_us(32767, deadband=0.08, expo=0.30) == 2000
    assert gpw70_udp_sender.axis_to_us(-32767, deadband=0.08, expo=0.30) == 1000


def test_plot_flight_link_panel_renders(tmp_path: Path) -> None:
    csv_path = tmp_path / "flight_link_test.csv"
    png_path = tmp_path / "flight_link_test.png"
    rows = []
    for k in range(6):
        loss_tot = 1 if k >= 3 else 0
        loss_arm = 1 if k >= 3 else 0
        gap = 225 if k == 3 else 20
        pkt = _make_v2_packet(
            seq=k + 1,
            uptime_ms=1000 + k * 20,
            boot_count=4,
            wifi_rssi_dbm=-48 - k,
            link_loss_total=loss_tot,
            link_loss_while_armed=loss_arm,
            rc_gap_ms=gap,
            max_rc_gap_1s_ms=max(20, gap),
            max_rc_gap_ms=225 if k >= 3 else 20,
        )
        r = flight_logger.decode_telem(pkt, rx_mono_us=1_000_000 + k * 20_000)
        assert r is not None
        r.update({
            "gp_thr_us": 1250, "gp_yaw_us": 1500, "gp_pitch_us": 1500, "gp_roll_us": 1500,
            "gp_btns": "3", "gp_rt": 1, "kill_latched": 0, "req_mode": 3,
        })
        rows.append(r)

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "bench" / "plot_flight.py"), str(csv_path), "--out", str(png_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert png_path.exists() and png_path.stat().st_size > 10_000
    assert "Підсумок по зв'язку Wi-Fi / RC" in res.stdout
    assert "link_loss_total=1" in res.stdout
    assert "link_loss_while_armed=1" in res.stdout


def _telem_row(status_flags: int, active_mode: int) -> dict:
    row = flight_logger.decode_telem(
        _make_v2_packet(status_flags=status_flags, active_mode=active_mode), rx_mono_us=104_200
    )
    assert row is not None and row["mode_id"] == active_mode
    return row


def test_hover_cmd_block_reason_mirrors_firmware_calibration_lock() -> None:
    armed = 1 << 0   # kStatusArmed
    block = gpw70_udp_sender.hover_cmd_block_reason

    # Armed in M1/M2/M4/M5 -> ignored, with the exact HUD text and the ESP-reported mode
    for mode in (1, 2, 4, 5):
        assert block("h", _telem_row(armed, mode), 0.05) == f"h ignored in M{mode}"
        assert block("c", _telem_row(armed, mode), 0.05) == f"c ignored in M{mode}"

    # Armed in M3 -> allowed (this is how `h` is used on the tether)
    assert block("h", _telem_row(armed, 3), 0.05) is None
    assert block("c", _telem_row(armed, 3), 0.05) is None

    # Disarmed in ANY mode -> allowed
    for mode in range(6):
        assert block("h", _telem_row(0, mode), 0.05) is None

    # No / stale telemetry: ESP state unknown -> refused (firmware lock is the real backstop)
    assert block("h", None, 0.0) == "h ignored: no fresh telemetry"
    assert block("c", _telem_row(0, 3), 0.5) == "c ignored: no fresh telemetry"
    assert block("c", _telem_row(0, 3), 0.49) is None
