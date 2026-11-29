#pragma once
/**
 * @file sensor_pins.hpp
 * @brief Modular per-sensor GPIO & hardware bus configuration for ESP32-S3 N16R8.
 *
 * How to change GPIO pins:
 * ------------------------
 * Edit `kDefaultHardwareConfig` below (or instantiate your own `HardwareConfig` struct).
 * Any optional power/control pin (`vcc_gpio`, `gnd_gpio`, `xshut_pin`, `lpn_pin`, `int_pin`)
 * can be set to `-1` if that wire is connected directly to physical 3V3/GND or left unconnected.
 *
 * IMPORTANT (ESP32-S3 N16R8):
 * Never assign GPIOs 35, 36, or 37 — they are used internally by Octal PSRAM & Flash.
 */

#include <cstdint>

namespace chong_fly {
namespace pins {

/**
 * @brief 1. VL53L0X (1D Downward ToF Altimeter) hardware & GPIO config.
 */
struct VL53L0XModuleConfig {
    bool enabled = true;
    int sda_pin = 9;                  // I2C0 SDA pin
    int scl_pin = 8;                  // I2C0 SCL pin
    int xshut_pin = -1;               // Optional XSHUT pin (-1 = not connected)
    int vcc_gpio = -1;                // Optional virtual 3.3V GPIO (-1 = wired to 3V3 pin)
    int gnd_gpio = -1;                // Optional virtual GND GPIO (-1 = wired to GND pin)
    uint8_t i2c_addr = 0x29;          // Default 7-bit I2C address
    uint32_t i2c_freq_hz = 400000;    // 400 kHz Fast-Mode I2C
    uint16_t timing_budget_ms = 20;   // 20 ms = 50 Hz continuous ranging
    float kalman_q_acc = 1.5f;        // Tuned process acceleration variance (m/s^2)^2 (avoids digit jitter)
    float kalman_r_dist = 0.0004f;    // Measurement noise variance in m^2 (20 mm stddev)
    float deadband_innov_m = 0.005f;  // 5 mm soft deadband on Kalman innovation (absorbs sensor noise floor)
    float deadband_vz_mps = 0.030f;   // 3.0 cm/s velocity deadband (resting/hover displays steady 0.00 m/s)
    float deadband_out_m = 0.0035f;   // 3.5 mm output deadband to stop millimeter digit jitter on telemetry
};

/**
 * @brief 2. VL53L5CX V2 (8x8 Forward Multi-Zone ToF Matrix) hardware & GPIO config.
 */
struct VL53L5CXModuleConfig {
    bool enabled = true;
    int sda_pin = 4;                  // I2C1 SDA pin
    int scl_pin = 5;                  // I2C1 SCL pin
    int lpn_pin = 7;                  // LPn enable pin (driven HIGH to wake sensor; -1 if tied to 3V3)
    int int_pin = -1;                 // Optional interrupt pin (-1 = polling mode)
    int i2c_rst_pin = -1;             // Optional I2C reset pin (-1 = not connected)
    uint8_t i2c_addr = 0x29;          // Default 7-bit I2C address
    uint32_t i2c_freq_hz = 1000000;   // 1 MHz Fast-Mode Plus for fast 8x8 frame transfer
    uint8_t ranging_freq_hz = 15;     // 15 Hz in 8x8 mode
    uint8_t sharpener_percent = 5;    // ST AN5561 recommendation (0..5%) for bundled lens/coverglass to prevent adjacent zone cancellation
    uint8_t target_order = 2;         // 2 = STRONGEST (essential with bundled lens to lock on true obstacle over lens reflection!)
    uint32_t xtalk_margin_kcps = 800; // Xtalk margin threshold (kcps/spad) to suppress coverglass reflection
    bool continuous_mode = true;      // Continuous ranging mode for full photon integration budget
    float min_range_m = 0.06f;        // 6 cm minimum distance (rejects 0..5 cm lens reflection crosstalk!)
    uint8_t dropout_hold_frames = 15; // Hold obstacle distance for 15 frames (~1000ms) before relaxing
    float dropout_decay_rate = 0.02f; // Slower, smoother relaxation toward clear sky
};

/**
 * @brief 3. PMW3901 (2D Downward Optical Flow Sensor) hardware & GPIO config.
 */
struct PMW3901ModuleConfig {
    bool enabled = true;
    int cs_pin = 10;                  // SPI Chip Select (CS / NCS)
    int mosi_pin = 11;                // SPI MOSI
    int sck_pin = 12;                 // SPI Clock (CLK / SCLK)
    int miso_pin = 13;                // SPI MISO
    int vcc_gpio = 42;                // Virtual 3.3V supply GPIO (driven HIGH; -1 if wired to 3V3 pin)
    int gnd_gpio = -1;                // Optional virtual GND GPIO (-1 = wired to GND pin)
    int rst_pin = -1;                 // Optional reset pin (-1 = not connected)
    int mot_pin = -1;                 // Optional motion interrupt pin (-1 = not connected)
    int16_t deadband_counts = 3;      // Ignore +-3 count CMOS thermal jitter when resting
    float deadband_innov_rads = 0.20f;// 0.20 rad/s soft innovation deadband (absorbs 100 Hz room light flicker)
    float deadband_norm = 0.025f;     // Deadband on normalized flow in [-1, 1] for dead-quiet resting state
    float kalman_q = 0.001f;          // Tuned process noise variance
    float kalman_r_base = 0.12f;      // Tuned measurement noise variance
    uint8_t min_squal = 25;           // Minimum surface quality threshold to trust reading
    float squal_cutoff_hz = 3.5f;     // Cutoff for smooth SQUAL display (suppresses 100 Hz room light jitter)
    float min_altitude_m = 0.06f;     // Minimum operating altitude (focal floor ~6..8 cm)
    bool lockout_below_min_alt = true;// Lock out flow when resting on ground/bench below focal distance
};

/**
 * @brief 4. GL5528 (Ambient Light Photoresistor) hardware & GPIO config.
 */
struct GL5528ModuleConfig {
    bool enabled = true;
    int adc_pin = 1;                  // Must be an ADC1 pin on ESP32-S3 (GPIO 1..10)
    int gnd_gpio = 2;                 // Virtual reference GPIO (driven HIGH=3.3V when use_internal_pullup=true, LOW=0V otherwise; -1 if wired directly)
    bool use_internal_pullup = true;  // true = bare photoresistor using ESP32 internal ~45k pull-down on adc_pin + 3.3V on gnd_gpio;
                                      // false = 3-pin board module with external divider resistor
    uint8_t oversample_count = 8;     // Number of ADC samples averaged per reading
};

/**
 * @brief Master hardware configuration aggregating all 4 sensor modules.
 */
struct HardwareConfig {
    uint32_t serial_baud = 921600;
    uint32_t loop_period_ms = 20;     // 20 ms = 50 Hz main telemetry rate
    VL53L0XModuleConfig vl53l0x{};
    VL53L5CXModuleConfig vl53l5cx{};
    PMW3901ModuleConfig pmw3901{};
    GL5528ModuleConfig gl5528{};
};

/// Default configuration matching the current bench wiring on ESP32-S3 N16R8
constexpr HardwareConfig kDefaultHardwareConfig{};

} // namespace pins
} // namespace chong_fly
