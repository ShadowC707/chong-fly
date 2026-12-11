#pragma once
/**
 * @file flight_pins.hpp
 * @brief Unified hardware pinout, UART baud rates, and physical constants for `esp32_flight`.
 *
 * Confirmed ESP32-S3 N16R8 wiring:
 *   - I2C0 (VL53L0X downward altimeter) : SDA=GPIO 9,  SCL=GPIO 8  @ 400 kHz
 *   - I2C1 (VL53L5CX 8x8 forward ToF)   : SDA=GPIO 4,  SCL=GPIO 5, LPn=GPIO 7 @ 1 MHz (auto-fallback 400 kHz)
 *   - SPI  (PMW3901 downward opt. flow) : CS=GPIO 10,  MOSI=GPIO 11, SCK=GPIO 12, MISO=GPIO 13, VCC=GPIO 42
 *   - UART1 (CRSF RC -> AIO UART1)      : RX=GPIO 17,  TX=GPIO 18  @ 420000 baud (50 Hz)
 *   - UART2 (MSP v1 <-> AIO UART2)      : RX=GPIO 14,  TX=GPIO 6   @ 115200 baud (Variant A tiered schedule)
 *
 * Notes:
 *   - Never use GPIOs 35, 36, 37 (Octal PSRAM/Flash on N16R8).
 *   - GPIO 16 is physically damaged; GPIOs 15, 21, 38 suspect.
 */

#include <cstdint>

namespace chong_fly {
namespace config {

struct FlightHardwareConfig {
    // USB debug log
    uint32_t usb_serial_baud = 921600;

    // UART1: CRSF to Betaflight AIO
    int crsf_rx_pin = 17;
    int crsf_tx_pin = 18;
    uint32_t crsf_baud = 420000;

    // UART2: MSP v1 telemetry with Betaflight AIO
    // Default 115200 (Variant A tiered schedule); can be raised to 460800 later after CRC test.
    int msp_rx_pin = 14;
    int msp_tx_pin = 6;
    uint32_t msp_baud = 115200;

    // Wi-Fi & UDP ports
    uint32_t sta_connect_timeout_ms = 8000;
    uint16_t udp_rc_port = 4210;
    uint16_t udp_logger_port = 4211;  // Secondary port on laptop for flight_logger.py
    // Wi-Fi TX power cap for esp_wifi_set_max_tx_power(), in 0.25 dBm units (IDF range [8, 84]; the value is rounded DOWN to a
    // supported level, 34 -> 8.5 dBm). The default was 19.5-20 dBm. Why lower: the laptop sits metres away (RSSI -20..-30 dBm), the
    // ESP's TX peak is the largest single item in its current budget per the datasheet (v2.2: 283-340 mA at 18-21 dBm; not
    // measured on this board) and the ESP browned out / reset in flight (cause not proven). Only the ESP -> laptop direction changes (telemetry and the ACKs of the RC packets);
    // laptop -> ESP is unaffected, but re-run the 5-min link test (tools/bench/plot_link.py) after changing it.
    // No modem-sleep: the radio is never put to sleep (WiFi.setSleep(false) + esp_wifi_set_ps(WIFI_PS_NONE) in main.cpp).
    int8_t wifi_tx_power_qdbm = 34;

    // Control loop & failsafe timing
    uint32_t control_period_ms = 20;  // 50 Hz deterministic control & CRSF loop
    // Two-stage RC failsafe. "Silence" = time since the last valid RC packet (UDP 0xCF54):
    //   silence <= rc_hold_gap_ms                       -> normal flight
    //   rc_hold_gap_ms < silence <= rc_disarm_gap_ms    -> STAGE1 "RC HOLD": roll/pitch/yaw centred (Betaflight
    //                                                      ANGLE levels the craft), ARM kept; M3/M4 throttle slides
    //                                                      down, M1/M2/M5 AltitudeHold holds the current height
    //   silence > rc_disarm_gap_ms                      -> STAGE2: DISARM (LINK_LOSS_DISARM, no kill latch), then
    //                                                      the CRSF burst + silence below
    uint32_t rc_hold_gap_ms = 200;
    uint32_t rc_disarm_gap_ms = 800;
    float rc_hold_throttle_slide_us_per_s = 150.0f;  // STAGE1 throttle slide-down rate (floor = bf_motor_idle_pwm)
    uint8_t disarm_burst_frames = 5;  // 5 frames (100 ms) of DISARM before CRSF silence

    // Matched Betaflight configuration constants
    float bf_motor_idle_pwm = 1090.0f;  // Matches Betaflight `motor_idle = 900` (9.0%)
    float bf_angle_limit_deg = 25.0f;   // Matches Betaflight `angle_limit = 25` (profile 2)
    float bf_max_yaw_rate_dps = 170.0f; // Matches Betaflight `yaw_rc_rate=17, yaw_srate=17` (rateprofile 0)
    uint16_t bf_aux2_angle_pwm = 1900;  // Pure BOXANGLE (900..2100), outside BOXHORIZON (1300..1700)!
    float m3_throttle_slew_us_per_s = 1200.0f; // Manual M3 throttle slew limit (0.83 s full scale)

    // Auto take-off (flight_modes.hpp, TAKEOFF). Armed M3 on the ground -> throttle ramp -> AltitudeHold (M1, target 0.40 m).
    // The numbers come from the 06.12 tether flight (logs/flight_2026-12-06_005201.csv) and a plant model calibrated on ONE of its
    // lift-offs; they are NOT flight-proven. Why two ramp stages: a single 600 us/s ramp to the ceiling reaches 0.15 m ~200 us above
    // hover and AltitudeHold (0.5x gain, 150 us/s slew) cannot catch it in the model (peak ~2 m, faults); a slow final approach
    // leaves the throttle at lift-off only ~30 us above hover, which is what the seed needs (AltitudeHold cannot correct a hover
    // error of ~30 us at 0.5x gain: too low -> it sinks to the floor, 60 us too high -> it settles ~1.2 m).
    float takeoff_ramp_us_s = 600.0f;        // fast stage, up to the knee
    float takeoff_knee_us = 1400.0f;         // end of the fast stage (min(this, hover_cal - 100) when a hover_cal is valid)
    float takeoff_fine_ramp_us_s = 60.0f;    // slow stage from the knee until lift-off
    float takeoff_cap_uncal_us = 1750.0f;    // throttle ceiling without a valid hover_cal
    float takeoff_cap_max_us = 1800.0f;      // ceiling with a valid hover_cal: min(this, hover_cal + takeoff_cap_above_hover_us)
    float takeoff_cap_above_hover_us = 200.0f;
    float takeoff_cap_dwell_s = 2.5f;        // time at the ceiling without a valid height >= handoff -> TAKEOFF_TIMEOUT
    float takeoff_ground_m = 0.10f;          // "on the ground": valid altimeter height below this
    float takeoff_liftoff_dh_m = 0.02f;      // lift-off = height this far above the ground reference (2 ticks)
    float takeoff_hold_s = 0.7f;             // throttle held after lift-off (the fine ramp resumes if 0.15 m is not reached)
    float takeoff_handoff_m = 0.15f;         // valid height at which AltitudeHold takes over (3 ticks)
    float takeoff_target_m = 0.40f;          // M1 target after the take-off (until the pilot's target changes)
    float takeoff_seed_margin_us = 30.0f;    // AltitudeHold hover_pwm seed = throttle at hand-off - this
    float takeoff_alt_lost_s = 0.3f;         // altimeter invalid this long during the ramp -> TAKEOFF_ABORT_ALT_LOST
    float takeoff_abort_tilt_deg = 45.0f;
    float takeoff_abort_slide_us_s = 300.0f; // throttle slide-down after a timeout / abort (down to motor idle)
    float takeoff_target_release_mm = 30.0f; // the pilot's target must differ this much from the one at hand-off to take over

    // VL53L0X (I2C0)
    int l0x_sda_pin = 9;
    int l0x_scl_pin = 8;
    uint8_t l0x_addr = 0x29;
    uint32_t l0x_i2c_hz = 400000;
    uint16_t l0x_timing_budget_us = 20000;

    // VL53L5CX (I2C1)
    int l5cx_sda_pin = 4;
    int l5cx_scl_pin = 5;
    int l5cx_lpn_pin = 7;
    uint8_t l5cx_addr = 0x29;
    uint32_t l5cx_i2c_fast_hz = 1000000;     // 1 MHz primary
    uint32_t l5cx_i2c_fallback_hz = 400000;  // Automatic fallback on I2C errors
    uint8_t l5cx_ranging_hz = 15;
    uint8_t l5cx_sharpener_pct = 5;
    uint32_t l5cx_xtalk_kcps = 800;

    // PMW3901 (SPI)
    int pmw_cs_pin = 10;
    int pmw_mosi_pin = 11;
    int pmw_sck_pin = 12;
    int pmw_miso_pin = 13;
    int pmw_vcc_gpio = 42;
};

constexpr FlightHardwareConfig kDefaultFlightConfig{};

static_assert(kDefaultFlightConfig.takeoff_knee_us < kDefaultFlightConfig.takeoff_cap_uncal_us &&
                  kDefaultFlightConfig.takeoff_cap_uncal_us <= kDefaultFlightConfig.takeoff_cap_max_us &&
                  kDefaultFlightConfig.takeoff_cap_max_us <= 1900.0f,
              "takeoff: knee < ceiling <= 1900 us");
static_assert(kDefaultFlightConfig.takeoff_fine_ramp_us_s > 0.0f &&
                  kDefaultFlightConfig.takeoff_fine_ramp_us_s <= kDefaultFlightConfig.takeoff_ramp_us_s,
              "takeoff: the fine ramp is the slower one");
static_assert(kDefaultFlightConfig.takeoff_ground_m < kDefaultFlightConfig.takeoff_handoff_m,
              "takeoff: hand-off height must be above the 'on the ground' threshold");

static_assert(kDefaultFlightConfig.wifi_tx_power_qdbm >= 8 && kDefaultFlightConfig.wifi_tx_power_qdbm <= 84,
              "esp_wifi_set_max_tx_power(): 0.25 dBm units, valid range [8, 84]");

static_assert(kDefaultFlightConfig.rc_hold_gap_ms > 0 &&
                  kDefaultFlightConfig.rc_hold_gap_ms < kDefaultFlightConfig.rc_disarm_gap_ms,
              "RC failsafe: STAGE1 (hold) threshold must be positive and below the STAGE2 (disarm) threshold");

} // namespace config
} // namespace chong_fly
