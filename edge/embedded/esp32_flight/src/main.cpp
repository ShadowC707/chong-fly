/**
 * @file main.cpp
 * @brief Unified Chong-Fly Flight Firmware (`edge/embedded/esp32_flight`).
 *
 * Dual-Core FreeRTOS Architecture on ESP32-S3 N16R8:
 *   - Core 1, Priority 24 (`TaskControl`, exact 50 Hz via `vTaskDelayUntil`):
 *       * ZERO blocking calls (no `delay()`, no I2C, no Wi-Fi lwIP, guarded USB CDC).
 *       * Runs 200 ms UDP watchdog, KILL switch, M0-M5 FlightModeManager, AltitudeHold.
 *       * Transmits CRSF RC (0x16 @ 50 Hz) + LINK_STATISTICS (0x14 @ 10 Hz) on Serial1 (420k).
 *       * Runs non-blocking MSP v1 parser + Variant A tiered scheduler on Serial2 (115200).
 *       * Pushes 282-byte FlightTelemUdpPacket into depth-1 FreeRTOS queue for Core 0.
 *   - Core 0, Priority 10 (`TaskNet`, 2 ms poll):
 *       * Non-blocking Wi-Fi UDP receive (0xCF54 / 0xCF50 / 0xCF53) & telemetry transmit (0xCF52)
 *         to both active sender port and `flight_logger.py` port (4211).
 *   - Core 0, Priority 5 (`TaskSensors`, 5 ms poll):
 *       * Polls VL53L0X (I2C0 400 kHz, ~50 Hz), PMW3901 (SPI 1 MHz, 50 Hz),
 *         and VL53L5CX 8x8 (I2C1 1 MHz with automatic fallback to 400 kHz on I2C errors).
 */

#include <Arduino.h>
#include <Preferences.h>
#include <SPI.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <Wire.h>
#include <esp_system.h>
#include <esp_timer.h>
#include <esp_wifi.h>
#include <Adafruit_VL53L0X.h>
#include <SparkFun_VL53L5CX_Library.h>
#include <vl53l5cx_plugin_xtalk.h>
#include <atomic>
#include <cstring>

#include "altitude_hold.hpp"
#include "flight_modes.hpp"
#include "flight_pins.hpp"
#include "flight_protocol.hpp"
#include "secrets.h"
#include "sensor_filters.hpp"

using namespace chong_fly;
using namespace chong_fly::config;
using namespace chong_fly::protocol;
using namespace chong_fly::control;
using namespace chong_fly::filters;

static constexpr FlightHardwareConfig CFG = kDefaultFlightConfig;

// ──MSP Command IDs (Betaflight MSP API 1.47) ──────────────────────────────────
static constexpr uint8_t kMspRawImuCmd         = 102;
static constexpr uint8_t kMspMotorCmd          = 104;
static constexpr uint8_t kMspRcCmd             = 105;
static constexpr uint8_t kMspAttitudeCmd       = 108;
static constexpr uint8_t kMspAnalogCmd         = 110;
static constexpr uint8_t kMspMotorTelemetryCmd = 139;
static constexpr uint8_t kMspStatusExCmd       = 150;

// ── Hardware Peripherals (Core 0: I2C/SPI/UDP | Core 1: Serial1/Serial2) ─────
static TwoWire I2C_Altimeter(0);
static TwoWire I2C_Matrix(1);
static Adafruit_VL53L0X lox;
static SparkFun_VL53L5CX l5cx;
static WiFiUDP udp;
static bool wifi_is_sta = false;
static String wifi_ip_str = "0.0.0.0";
static uint8_t  g_boot_reset_reason = 0;
static uint16_t g_boot_count = 0;
static uint16_t g_boot_nvs_hover_pwm = 0;
static std::atomic<uint16_t> g_desired_nvs_hover_pwm{0};
static std::atomic<bool> g_armed_now{false};  // Core 1 -> Core 0: no NVS flash writes while armed
static int64_t  g_boot_mono_us = 0;

// ── Cross-Core Synchronization (`portMUX` spinlocks < 2 us, no blocking!) ────
static portMUX_TYPE g_rc_mux     = portMUX_INITIALIZER_UNLOCKED;
static portMUX_TYPE g_sensor_mux = portMUX_INITIALIZER_UNLOCKED;
static portMUX_TYPE g_gyro_mux   = portMUX_INITIALIZER_UNLOCKED;
static QueueHandle_t g_telem_queue = nullptr;

struct SharedRcState {
    uint16_t ch[8] = {1500, 1500, 1000, 1500, 1000, 1900, 1000, 1000};
    FlightMode req_mode = FlightMode::M0_SENSORS;
    uint8_t flags = 0;
    uint16_t hover_cal_pwm = 0;
    int16_t target_alt_mm = 500;
    uint32_t client_ts_us = 0;
    uint32_t last_rx_ms = 0;
    uint32_t max_pkt_gap_since_read_ms = 0;
    bool ever_received = false;
    int8_t wifi_rssi_dbm = -127;

    AutoLeaseInput auto_lease{};
};

struct SharedSensorState {
    AltimeterOutput alt{};
    OpticalFlowOutput flow{};
    std::array<uint16_t, 64> tof_mm{};
    bool tof_valid = false;
    bool tof_i2c_400k_fallback = false;

    uint32_t alt_ts_us = 0;
    int64_t  alt_ts_mono_us = 0;
    uint32_t flow_ts_us = 0;
    uint32_t tof_ts_us = 0;
    bool has_alt_ts = false;
    bool has_flow_ts = false;
    bool has_tof_ts = false;
    uint16_t alt_sample_id = 0;
    uint16_t tof_sample_id = 0;
    int16_t raw_dx = 0;
    int16_t raw_dy = 0;
};

struct SharedGyroState {
    float p_rads = 0.0f;
    float q_rads = 0.0f;
};

static SharedRcState g_rc{};
static SharedSensorState g_sensors{};
static SharedGyroState g_gyro{};

// ── CRSF Helpers (Core 1) ────────────────────────────────────────────────────
static uint8_t crc8_dvb_s2(const uint8_t* data, size_t len) {
    uint8_t crc = 0;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 0x80u) ? static_cast<uint8_t>((crc << 1) ^ 0xD5u)
                                : static_cast<uint8_t>(crc << 1);
        }
    }
    return crc;
}

static uint16_t us_to_crsf(uint16_t us) {
    const int32_t clamped = std::clamp<int32_t>(us, 1000, 2000);
    const int32_t ticks = ((clamped - 1500) * 8) / 5 + 992;
    return static_cast<uint16_t>(std::clamp<int32_t>(ticks, 172, 1811));
}

static void send_crsf_channels(const uint16_t ch[8]) {
    uint16_t c[16];
    for (int i = 0; i < 16; ++i) {
        c[i] = (i < 8) ? us_to_crsf(ch[i]) : 992;
    }
    uint8_t pkt[26];
    pkt[0] = 0xC8;
    pkt[1] = 24;
    pkt[2] = 0x16;
    std::memset(&pkt[3], 0, 22);
    uint32_t bit_pos = 0;
    for (int i = 0; i < 16; ++i) {
        const uint32_t val = c[i] & 0x7FFu;
        for (int b = 0; b < 11; ++b) {
            if (val & (1u << b)) {
                pkt[3 + (bit_pos >> 3)] |= static_cast<uint8_t>(1u << (bit_pos & 7u));
            }
            ++bit_pos;
        }
    }
    pkt[25] = crc8_dvb_s2(&pkt[2], 23);
    Serial1.write(pkt, sizeof(pkt));
}

static void send_crsf_link_stats() {
    uint8_t pkt[14] = {0xC8, 12, 0x14, 50, 50, 100, 10, 0, 2, 1, 50, 100, 10, 0};
    pkt[13] = crc8_dvb_s2(&pkt[2], 11);
    Serial1.write(pkt, sizeof(pkt));
}

// ── Non-blocking MSP v1 Client (Core 1, Serial2) ─────────────────────────────
struct MspBoardState {
    int16_t roll_deg_x10 = 0;
    int16_t pitch_deg_x10 = 0;
    int16_t yaw_deg = 0;
    uint32_t att_rx_us = 0;
    bool has_att = false;

    int16_t acc_raw[3] = {0, 0, 0};
    int16_t gyro_raw[3] = {0, 0, 0};
    uint32_t imu_rx_us = 0;
    bool has_imu = false;

    uint16_t msp_rc[5] = {1500, 1500, 1500, 1000, 1000}; // RPYT + AUX1
    uint16_t motor_out[4] = {1000, 1000, 1000, 1000};
    uint32_t rpm[4] = {0, 0, 0, 0};
    uint16_t dshot_err_x100[4] = {0, 0, 0, 0};

    uint16_t vbat_cv = 0;
    int16_t amps_ca = 0;
    uint16_t mah = 0;
    uint32_t last_any_rx_us = 0;
    bool has_any_rx = false;
    uint16_t crc_errors = 0;
};

class NonBlockingMspParser {
public:
    static void send_req(uint8_t cmd) {
        const uint8_t req[6] = {'$', 'M', '<', 0, cmd, cmd};
        Serial2.write(req, sizeof(req));
    }

    void poll(MspBoardState& st, uint32_t now_us) {
        while (Serial2.available() > 0) {
            const uint8_t b = static_cast<uint8_t>(Serial2.read());
            switch (state_) {
                case State::IDLE:
                    if (b == '$') state_ = State::M;
                    break;
                case State::M:
                    state_ = (b == 'M') ? State::DIR : State::IDLE;
                    break;
                case State::DIR:
                    state_ = (b == '>') ? State::LEN : State::IDLE;
                    break;
                case State::LEN:
                    len_ = b;
                    crc_ = b;
                    idx_ = 0;
                    state_ = (len_ <= sizeof(buf_)) ? State::CMD : State::IDLE;
                    break;
                case State::CMD:
                    cmd_ = b;
                    crc_ ^= b;
                    state_ = (len_ > 0) ? State::PAYLOAD : State::CRC;
                    break;
                case State::PAYLOAD:
                    buf_[idx_++] = b;
                    crc_ ^= b;
                    if (idx_ >= len_) state_ = State::CRC;
                    break;
                case State::CRC:
                    if (b == crc_) {
                        decode(cmd_, buf_, len_, st, now_us);
                    } else {
                        ++st.crc_errors;
                    }
                    state_ = State::IDLE;
                    break;
            }
        }
    }

private:
    enum class State : uint8_t { IDLE, M, DIR, LEN, CMD, PAYLOAD, CRC };
    State state_ = State::IDLE;
    uint8_t len_ = 0;
    uint8_t cmd_ = 0;
    uint8_t crc_ = 0;
    uint8_t idx_ = 0;
    uint8_t buf_[96]{};

    static void decode(uint8_t cmd, const uint8_t* d, uint8_t len, MspBoardState& st, uint32_t now_us) {
        st.last_any_rx_us = now_us;
        st.has_any_rx = true;
        if (cmd == kMspAttitudeCmd && len >= 6) {
            st.roll_deg_x10  = static_cast<int16_t>(d[0] | (d[1] << 8));
            st.pitch_deg_x10 = static_cast<int16_t>(d[2] | (d[3] << 8));
            st.yaw_deg       = static_cast<int16_t>(d[4] | (d[5] << 8));
            st.att_rx_us     = now_us;
            st.has_att       = true;
        } else if (cmd == kMspRawImuCmd && len >= 12) {
            for (int i = 0; i < 3; ++i) {
                st.acc_raw[i]  = static_cast<int16_t>(d[i * 2] | (d[i * 2 + 1] << 8));
                st.gyro_raw[i] = static_cast<int16_t>(d[6 + i * 2] | (d[6 + i * 2 + 1] << 8));
            }
            st.imu_rx_us = now_us;
            st.has_imu   = true;
            // Publish body roll/pitch gyro rates (rad/s) for PMW3901 derotation on Core 0
            // Betaflight MSP_RAW_IMU scales gyroADCf by ~1/16.4 dps/LSB (MPU legacy) or 1 dps/LSB;
            // 1/16.4 deg/s -> * (pi / (180 * 16.4)) rad/s
            constexpr float kLsbToRads = 3.14159265f / (180.0f * 16.4f);
            portENTER_CRITICAL(&g_gyro_mux);
            g_gyro.p_rads = st.gyro_raw[0] * kLsbToRads;
            g_gyro.q_rads = st.gyro_raw[1] * kLsbToRads;
            portEXIT_CRITICAL(&g_gyro_mux);
        } else if (cmd == kMspRcCmd && len >= 10) {
            for (int i = 0; i < 5; ++i) {
                st.msp_rc[i] = static_cast<uint16_t>(d[i * 2] | (d[i * 2 + 1] << 8));
            }
        } else if (cmd == kMspMotorCmd && len >= 8) {
            for (int i = 0; i < 4; ++i) {
                st.motor_out[i] = static_cast<uint16_t>(d[i * 2] | (d[i * 2 + 1] << 8));
            }
        } else if (cmd == kMspMotorTelemetryCmd && len >= 1 + 4 * 13) {
            for (int i = 0; i < 4; ++i) {
                const uint8_t off = 1 + i * 13;
                uint32_t rpm_val = 0;
                std::memcpy(&rpm_val, &d[off], sizeof(uint32_t));
                st.rpm[i] = rpm_val;
                st.dshot_err_x100[i] = static_cast<uint16_t>(d[off + 4] | (d[off + 5] << 8));
            }
        } else if (cmd == kMspAnalogCmd && len >= 7) {
            st.mah = static_cast<uint16_t>(d[1] | (d[2] << 8));
            st.amps_ca = static_cast<int16_t>(d[5] | (d[6] << 8));
            st.vbat_cv = (len >= 9) ? static_cast<uint16_t>(d[7] | (d[8] << 8))
                                    : static_cast<uint16_t>(d[0]) * 10u;
        }
    }
};

// ── PMW3901 & I2C Helpers (Core 0, `TaskSensors` ONLY) ───────────────────────
static void pmw3901_write(int cs, uint8_t reg, uint8_t val) {
    SPI.beginTransaction(SPISettings(1000000, MSBFIRST, SPI_MODE3));
    digitalWrite(cs, LOW);
    delayMicroseconds(50);
    SPI.transfer(reg | 0x80u);
    SPI.transfer(val);
    delayMicroseconds(50);
    digitalWrite(cs, HIGH);
    SPI.endTransaction();
    delayMicroseconds(200);
}

static uint8_t pmw3901_read(int cs, uint8_t reg) {
    SPI.beginTransaction(SPISettings(1000000, MSBFIRST, SPI_MODE3));
    digitalWrite(cs, LOW);
    delayMicroseconds(50);
    SPI.transfer(reg & ~0x80u);
    delayMicroseconds(50);
    const uint8_t v = SPI.transfer(0);
    delayMicroseconds(100);
    digitalWrite(cs, HIGH);
    SPI.endTransaction();
    return v;
}

static bool pmw3901_init_bus(int cs, int mosi, int sck, int miso) {
    SPI.end();
    pinMode(cs, OUTPUT);
    digitalWrite(cs, HIGH);
    SPI.begin(sck, miso, mosi, cs);
    delay(5);
    digitalWrite(cs, LOW);
    delay(2);
    digitalWrite(cs, HIGH);
    delay(2);
    const uint8_t pre = pmw3901_read(cs, 0x00);
    pmw3901_write(cs, 0x3A, 0x5A);
    delay(55);
    const uint8_t cid = pmw3901_read(cs, 0x00);
    if (cid != 0x49 && pre != 0x49) return false;

    for (uint8_t r = 0x02; r <= 0x06; ++r) pmw3901_read(cs, r);
    delay(1);
    const uint8_t seq1[][2] = {
        {0x7F,0x00},{0x61,0xAD},{0x7F,0x03},{0x40,0x00},{0x7F,0x05},{0x41,0xB3},{0x43,0xF1},
        {0x45,0x14},{0x5B,0x32},{0x5F,0x34},{0x7B,0x08},{0x7F,0x06},{0x44,0x1B},{0x40,0xBF},
        {0x4E,0x3F},{0x7F,0x08},{0x65,0x20},{0x6A,0x18},{0x7F,0x09},{0x4F,0xAF},{0x5F,0x40},
        {0x48,0x80},{0x49,0x80},{0x57,0x77},{0x60,0x78},{0x61,0x78},{0x62,0x08},{0x63,0x50},
        {0x7F,0x0A},{0x45,0x60},{0x7F,0x00},{0x4D,0x11},{0x55,0x80},{0x74,0x1F},{0x75,0x1F},
        {0x4A,0x78},{0x4B,0x78},{0x44,0x08},{0x45,0x50},{0x64,0xFF},{0x65,0x1F},{0x7F,0x14},
        {0x65,0x60},{0x66,0x08},{0x63,0x78},{0x7F,0x15},{0x48,0x58},{0x7F,0x07},{0x41,0x0D},
        {0x43,0x14},{0x4B,0x0E},{0x45,0x0F},{0x44,0x42},{0x4C,0x80},{0x7F,0x10},{0x5B,0x02},
        {0x7F,0x07},{0x40,0x41},{0x70,0x00}
    };
    for (const auto& p : seq1) pmw3901_write(cs, p[0], p[1]);
    delay(100);
    const uint8_t seq2[][2] = {
        {0x32,0x44},{0x7F,0x07},{0x40,0x40},{0x7F,0x06},{0x62,0xF0},{0x63,0x00},
        {0x7F,0x0D},{0x48,0xC0},{0x6F,0xD5},{0x7F,0x00},{0x5B,0xA0},{0x4E,0xA8},
        {0x5A,0x50},{0x40,0x80}
    };
    for (const auto& p : seq2) pmw3901_write(cs, p[0], p[1]);
    return true;
}

static void pmw3901_read_motion(int cs, int16_t* dx, int16_t* dy, uint8_t* squal) {
    const uint8_t mot = pmw3901_read(cs, 0x02);
    const uint8_t dxl = pmw3901_read(cs, 0x03);
    const uint8_t dxh = pmw3901_read(cs, 0x04);
    const uint8_t dyl = pmw3901_read(cs, 0x05);
    const uint8_t dyh = pmw3901_read(cs, 0x06);
    *squal = pmw3901_read(cs, 0x07);
    if (mot & 0x80u) {
        *dx = static_cast<int16_t>((static_cast<uint16_t>(dxh) << 8) | dxl);
        *dy = static_cast<int16_t>((static_cast<uint16_t>(dyh) << 8) | dyl);
    } else {
        *dx = *dy = 0;
    }
}

static void i2c_recover(int sda, int scl) {
    pinMode(sda, INPUT_PULLUP);
    pinMode(scl, OUTPUT_OPEN_DRAIN);
    digitalWrite(scl, HIGH);
    delayMicroseconds(10);
    for (int i = 0; i < 9; ++i) {
        digitalWrite(scl, LOW);
        delayMicroseconds(10);
        digitalWrite(scl, HIGH);
        delayMicroseconds(10);
    }
    pinMode(sda, OUTPUT_OPEN_DRAIN);
    digitalWrite(sda, LOW);
    delayMicroseconds(10);
    digitalWrite(scl, HIGH);
    delayMicroseconds(10);
    digitalWrite(sda, HIGH);
    delayMicroseconds(10);
}

// ── Core 0 Task: Sensor Hub (`VL53L0X` + `PMW3901` + `VL53L5CX` 1M->400k) ────
static void task_sensors_core0(void* /*arg*/) {
    static SensorHubFilter hub;  // Static BSS allocation (avoid task stack overflow)
    int active_pmw_cs = CFG.pmw_cs_pin;
    int active_pmw_mosi = CFG.pmw_mosi_pin;
    bool has_l0x = false;
    bool has_pmw = false;
    bool has_l5cx = false;
    bool i2c_400k_fallback = false;
    uint8_t l5cx_err_streak = 0;

    if (CFG.pmw_vcc_gpio >= 0) {
        pinMode(CFG.pmw_vcc_gpio, OUTPUT);
        digitalWrite(CFG.pmw_vcc_gpio, HIGH);
    }
    if (CFG.l5cx_lpn_pin >= 0) {
        pinMode(CFG.l5cx_lpn_pin, OUTPUT);
        digitalWrite(CFG.l5cx_lpn_pin, HIGH);
    }
    vTaskDelay(pdMS_TO_TICKS(100));

    // 1. VL53L0X init
    i2c_recover(CFG.l0x_sda_pin, CFG.l0x_scl_pin);
    I2C_Altimeter.begin(CFG.l0x_sda_pin, CFG.l0x_scl_pin, CFG.l0x_i2c_hz);
    if (lox.begin(CFG.l0x_addr, false, &I2C_Altimeter)) {
        lox.setMeasurementTimingBudgetMicroSeconds(CFG.l0x_timing_budget_us);
        lox.startRange();
        has_l0x = true;
    }

    // 2. PMW3901 init (with CS<->MOSI swap fallback)
    if (pmw3901_init_bus(active_pmw_cs, active_pmw_mosi, CFG.pmw_sck_pin, CFG.pmw_miso_pin)) {
        has_pmw = true;
    } else {
        std::swap(active_pmw_cs, active_pmw_mosi);
        if (pmw3901_init_bus(active_pmw_cs, active_pmw_mosi, CFG.pmw_sck_pin, CFG.pmw_miso_pin)) {
            has_pmw = true;
        }
    }

    // 3. VL53L5CX init (upload ULD @ 400 kHz, run @ 1 MHz with auto-fallback to 400 kHz)
    for (int attempt = 1; attempt <= 2 && !has_l5cx; ++attempt) {
        if (attempt > 1 && CFG.l5cx_lpn_pin >= 0) {
            I2C_Matrix.end();
            digitalWrite(CFG.l5cx_lpn_pin, LOW);
            vTaskDelay(pdMS_TO_TICKS(20));
            digitalWrite(CFG.l5cx_lpn_pin, HIGH);
            vTaskDelay(pdMS_TO_TICKS(50));
        }
        i2c_recover(CFG.l5cx_sda_pin, CFG.l5cx_scl_pin);
        I2C_Matrix.begin(CFG.l5cx_sda_pin, CFG.l5cx_scl_pin, CFG.l5cx_i2c_fallback_hz);
        if (l5cx.begin(CFG.l5cx_addr, I2C_Matrix)) {
            I2C_Matrix.setClock(CFG.l5cx_i2c_fast_hz);  // 1 MHz primary
            l5cx.setResolution(64);
            l5cx.setRangingFrequency(CFG.l5cx_ranging_hz);
            l5cx.setRangingMode(SF_VL53L5CX_RANGING_MODE::CONTINUOUS);
            l5cx.setSharpenerPercent(CFG.l5cx_sharpener_pct);
            l5cx.setTargetOrder(SF_VL53L5CX_TARGET_ORDER::STRONGEST);
            if (CFG.l5cx_xtalk_kcps > 0) {
                vl53l5cx_set_xtalk_margin(l5cx.Dev, CFG.l5cx_xtalk_kcps);
            }
            l5cx.startRanging();
            has_l5cx = true;
        }
    }

    uint32_t last_flow_us = micros();
    uint32_t last_alt_us  = micros();
    uint32_t last_tof_us  = micros();
    uint16_t alt_seq = 0;
    uint16_t tof_seq = 0;
    static VL53L5CX_ResultsData l5_results;

    TickType_t last_wake = xTaskGetTickCount();
    for (;;) {
        vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(5));  // 200 Hz non-blocking check
        const uint32_t now_us = micros();

        // A. VL53L0X (~50 Hz non-blocking completion)
        if (has_l0x && lox.isRangeComplete()) {
            const uint16_t mm = lox.readRangeResult();
            const uint8_t st  = lox.readRangeStatus();
            lox.startRange();
            const float dt_alt = std::clamp(safe_age_u32(now_us, last_alt_us) * 1e-6f, 0.005f, 0.200f);
            last_alt_us = now_us;
            hub.update_altimeter(mm, st, dt_alt);
            ++alt_seq;

            const AltimeterOutput& a = hub.frame().altimeter;
            const int64_t alt_mono_us = esp_timer_get_time();
            portENTER_CRITICAL(&g_sensor_mux);
            g_sensors.alt = a;
            if (a.valid) {
                g_sensors.alt_ts_us = now_us;
                g_sensors.alt_ts_mono_us = alt_mono_us;
                g_sensors.has_alt_ts = true;
                g_sensors.alt_sample_id = alt_seq;
            }
            portEXIT_CRITICAL(&g_sensor_mux);
        } else if (has_l0x && (safe_age_u32(now_us, last_alt_us) > 150000u)) {
            hub.handle_altimeter_dropout(0.02f);
            portENTER_CRITICAL(&g_sensor_mux);
            g_sensors.alt = hub.frame().altimeter;
            portEXIT_CRITICAL(&g_sensor_mux);
        }

        // B. PMW3901 (50 Hz = every 20 ms)
        if (has_pmw && (safe_age_u32(now_us, last_flow_us) >= 20000u)) {
            const float dt_flow = std::clamp(safe_age_u32(now_us, last_flow_us) * 1e-6f, 0.005f, 0.100f);
            last_flow_us = now_us;
            int16_t dx = 0, dy = 0;
            uint8_t sq = 0;
            pmw3901_read_motion(active_pmw_cs, &dx, &dy, &sq);

            float p_rads = 0.0f, q_rads = 0.0f;
            portENTER_CRITICAL(&g_gyro_mux);
            p_rads = g_gyro.p_rads;
            q_rads = g_gyro.q_rads;
            portEXIT_CRITICAL(&g_gyro_mux);

            hub.update_optical_flow(dx, dy, sq, dt_flow, p_rads, q_rads);
            const OpticalFlowOutput& fl = hub.frame().optical_flow;

            portENTER_CRITICAL(&g_sensor_mux);
            g_sensors.flow = fl;
            g_sensors.flow_ts_us = now_us;
            g_sensors.has_flow_ts = true;
            g_sensors.raw_dx = dx;
            g_sensors.raw_dy = dy;
            portEXIT_CRITICAL(&g_sensor_mux);
        }

        // C. VL53L5CX (15 Hz; automatic fallback from 1 MHz to 400 kHz on errors/stalls)
        if (has_l5cx) {
            if (l5cx.isDataReady()) {
                if (l5cx.getRangingData(&l5_results)) {
                    l5cx_err_streak = 0;
                    const float dt_tof = std::clamp(safe_age_u32(now_us, last_tof_us) * 1e-6f, 0.020f, 0.500f);
                    last_tof_us = now_us;
                    hub.update_tof_grid(l5_results.distance_mm, l5_results.target_status, dt_tof);
                    ++tof_seq;

                    const ToFGridOutput& tg = hub.frame().tof_grid;
                    std::array<uint16_t, 64> mm_out{};
                    for (size_t i = 0; i < 64; ++i) {
                        mm_out[i] = static_cast<uint16_t>(std::lround(tg.depth_m[i] * 1000.0f));
                    }
                    portENTER_CRITICAL(&g_sensor_mux);
                    g_sensors.tof_mm = mm_out;
                    g_sensors.tof_valid = tg.valid;
                    g_sensors.tof_ts_us = now_us;
                    g_sensors.has_tof_ts = true;
                    g_sensors.tof_sample_id = tof_seq;
                    g_sensors.tof_i2c_400k_fallback = i2c_400k_fallback;
                    portEXIT_CRITICAL(&g_sensor_mux);
                } else {
                    ++l5cx_err_streak;
                }
            } else if (safe_age_u32(now_us, last_tof_us) > 300000u) {
                ++l5cx_err_streak;
                last_tof_us = now_us;
            }

            if (!i2c_400k_fallback && l5cx_err_streak >= 3) {
                I2C_Matrix.setClock(CFG.l5cx_i2c_fallback_hz);
                i2c_400k_fallback = true;
                l5cx_err_streak = 0;
                portENTER_CRITICAL(&g_sensor_mux);
                g_sensors.tof_i2c_400k_fallback = true;
                portEXIT_CRITICAL(&g_sensor_mux);
            }
        }
    }
}

// ── Core 0 Task: Non-Blocking UDP RX/TX (`TaskNet`, Priority 10) ─────────────
static void task_net_core0(void* /*arg*/) {
    IPAddress sender_ip;
    uint16_t sender_port = 0;
    bool has_sender = false;
    uint32_t last_rssi_ms = 0;
    uint16_t persisted_hover_pwm = g_boot_nvs_hover_pwm;
    uint8_t rx_buf[64];
    FlightTelemUdpPacket tx_pkt{};

    TickType_t last_wake = xTaskGetTickCount();
    for (;;) {
        vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(2));  // 500 Hz UDP drain/tx
        const uint32_t poll_ms = millis();
        if (safe_age_u32(poll_ms, last_rssi_ms) >= 250u) {
            last_rssi_ms = poll_ms;
            int8_t rssi_dbm = -127;
            if (wifi_is_sta) {
                if (WiFi.status() == WL_CONNECTED) {
                    rssi_dbm = static_cast<int8_t>(std::clamp<int>(WiFi.RSSI(), -127, 0));
                }
            } else {
                wifi_sta_list_t sta_list{};
                if (esp_wifi_ap_get_sta_list(&sta_list) == ESP_OK && sta_list.num > 0) {
                    rssi_dbm = sta_list.sta[0].rssi;
                }
            }
            portENTER_CRITICAL(&g_rc_mux);
            g_rc.wifi_rssi_dbm = rssi_dbm;
            portEXIT_CRITICAL(&g_rc_mux);

            // Persist hover_cal_pwm changes to NVS on Core 0. A flash write/erase can stall the other
            // core's flash-executed code (milliseconds, a sector erase possibly tens of ms; not
            // measured here), so the write is deferred until DISARMED: the new value is live in RAM
            // at once, and reaches NVS within ~250 ms of disarm/KILL. (Power cut while still armed
            // -> the old NVS value stays.)
            const uint16_t target_hcal = g_desired_nvs_hover_pwm.load(std::memory_order_relaxed);
            if (target_hcal != persisted_hover_pwm && !g_armed_now.load(std::memory_order_relaxed)) {
                Preferences prefs;
                if (prefs.begin("cf_diag", false)) {
                    if (target_hcal >= 1120u && target_hcal <= 1850u) {
                        prefs.putUShort("hover_pwm", target_hcal);
                    } else {
                        prefs.remove("hover_pwm");
                    }
                    prefs.end();
                    persisted_hover_pwm = target_hcal;
                }
            }
        }

        int pkt_sz = 0;
        while ((pkt_sz = udp.parsePacket()) > 0) {
            if (pkt_sz > static_cast<int>(sizeof(rx_buf))) {
                udp.clear();
                continue;
            }
            const int n = udp.read(rx_buf, pkt_sz);
            if (n == static_cast<int>(sizeof(FlightRcUdpPacket))) {
                FlightRcUdpPacket p{};
                std::memcpy(&p, rx_buf, sizeof(p));
                if (p.magic == kFlightRcMagic &&
                    p.crc8 == xor_crc8(rx_buf, sizeof(p) - 1) &&
                    p.req_mode <= static_cast<uint8_t>(FlightMode::M5_AUTO)) {
                    sender_ip = udp.remoteIP();
                    sender_port = udp.remotePort();
                    has_sender = (sender_port != 0);
                    const uint32_t rx_ms = millis();

                    portENTER_CRITICAL(&g_rc_mux);
                    if (g_rc.ever_received) {
                        const uint32_t gap = safe_age_u32(rx_ms, g_rc.last_rx_ms);
                        if (gap > g_rc.max_pkt_gap_since_read_ms) g_rc.max_pkt_gap_since_read_ms = gap;
                    }
                    for (int i = 0; i < 8; ++i) g_rc.ch[i] = p.ch[i];
                    g_rc.req_mode = static_cast<FlightMode>(p.req_mode);
                    g_rc.flags = p.flags;
                    g_rc.hover_cal_pwm = p.hover_cal_pwm;
                    g_rc.target_alt_mm = p.target_alt_mm;
                    g_rc.client_ts_us = p.client_ts_us;
                    g_rc.last_rx_ms = rx_ms;
                    g_rc.ever_received = true;
                    portEXIT_CRITICAL(&g_rc_mux);
                }
            } else if (n == static_cast<int>(sizeof(LegacyRcUdpPacket))) {
                LegacyRcUdpPacket p{};
                std::memcpy(&p, rx_buf, sizeof(p));
                if (p.magic == kLegacyRcMagic && p.crc8 == xor_crc8(rx_buf, sizeof(p) - 1)) {
                    sender_ip = udp.remoteIP();
                    sender_port = udp.remotePort();
                    has_sender = (sender_port != 0);
                    const uint32_t rx_ms = millis();

                    portENTER_CRITICAL(&g_rc_mux);
                    if (g_rc.ever_received) {
                        const uint32_t gap = safe_age_u32(rx_ms, g_rc.last_rx_ms);
                        if (gap > g_rc.max_pkt_gap_since_read_ms) g_rc.max_pkt_gap_since_read_ms = gap;
                    }
                    for (int i = 0; i < 8; ++i) g_rc.ch[i] = p.ch[i];
                    g_rc.req_mode = FlightMode::M3_NORMAL;
                    g_rc.flags = p.flags & kRcFlagKill;
                    g_rc.last_rx_ms = rx_ms;
                    g_rc.ever_received = true;
                    portEXIT_CRITICAL(&g_rc_mux);
                }
            } else if (n == static_cast<int>(sizeof(AutoSetpointUdpPacket))) {
                AutoSetpointUdpPacket p{};
                std::memcpy(&p, rx_buf, sizeof(p));
                if (p.magic == kAutoSetptMagic && p.crc8 == xor_crc8(rx_buf, sizeof(p) - 1)) {
                    const uint32_t rx_us = micros();
                    portENTER_CRITICAL(&g_rc_mux);
                    g_rc.auto_lease.sensor_seq_echo = p.sensor_seq_echo;
                    g_rc.auto_lease.received_us = rx_us;
                    g_rc.auto_lease.ttl_ms = p.ttl_ms;
                    for (int i = 0; i < 4; ++i) g_rc.auto_lease.trpy_pwm[i] = p.trpy_pwm[i];
                    g_rc.auto_lease.valid = (p.flags & 0x01u) != 0;
                    portEXIT_CRITICAL(&g_rc_mux);
                }
            }
        }

        // Transmit latest queued telemetry frame to sender & flight_logger.py
        if (has_sender && xQueueReceive(g_telem_queue, &tx_pkt, 0) == pdTRUE) {
            udp.beginPacket(sender_ip, sender_port);
            udp.write(reinterpret_cast<const uint8_t*>(&tx_pkt), sizeof(tx_pkt));
            udp.endPacket();

            if (sender_port != CFG.udp_logger_port) {
                udp.beginPacket(sender_ip, CFG.udp_logger_port);
                udp.write(reinterpret_cast<const uint8_t*>(&tx_pkt), sizeof(tx_pkt));
                udp.endPacket();
            }
        }
    }
}

// ── Core 1 Task: Hard-RT 50 Hz Control, CRSF & MSP (`TaskControl`, Prio 24) ──
static void task_control_core1(void* /*arg*/) {
    static FlightModeManager mode_mgr(CFG);
    static NonBlockingMspParser msp;
    static MspBoardState board{};
    static FlightTelemUdpPacket telem_pkt{};
    static RcLinkMonitor link_mon{};

    uint32_t last_crsf_tx_us = micros();
    uint32_t last_step_us    = last_crsf_tx_us;
    uint32_t last_usb_log_ms = 0;
    uint32_t telem_seq       = 0;
    uint8_t  msp_slot        = 0;
    uint8_t  crsf_stats_div  = 0;
    uint8_t  disarm_burst    = 0;
    bool     prev_link_alive = false;
    bool     prev_step_armed = false;

    if (g_boot_nvs_hover_pwm >= 1120u && g_boot_nvs_hover_pwm <= 1850u) {
        mode_mgr.load_nvs_hover_pwm(g_boot_nvs_hover_pwm);
    }

    TickType_t last_wake = xTaskGetTickCount();
    for (;;) {
        // Wait 10 ms to send staggered CRSF LINK_STATISTICS (if active), then 10 ms to next 20 ms boundary
        vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(10));
        msp.poll(board, micros());
        if (prev_link_alive && (++crsf_stats_div >= 5)) {  // 10 Hz LINK_STATISTICS staggered +10 ms
            crsf_stats_div = 0;
            send_crsf_link_stats();
        }

        vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(10));  // Total loop = exact 20 ms (50 Hz)

        // Drain Serial1 RX (incoming CRSF telemetry from AIO) & Serial2 RX (MSP replies)
        while (Serial1.available() > 0) Serial1.read();
        msp.poll(board, micros());

        // 1. Snapshot RC & Sensor states (< 2 us spinlock) BEFORE reading `now_ms` / `now_us`
        SharedRcState rc_snap{};
        portENTER_CRITICAL(&g_rc_mux);
        rc_snap = g_rc;
        g_rc.max_pkt_gap_since_read_ms = 0;
        portEXIT_CRITICAL(&g_rc_mux);

        SharedSensorState sen_snap{};
        portENTER_CRITICAL(&g_sensor_mux);
        sen_snap = g_sensors;
        portEXIT_CRITICAL(&g_sensor_mux);

        // Sample clocks AFTER cross-core snapshots + pair with signed `safe_age_u32`
        const uint32_t now_us = micros();
        const uint32_t now_ms = millis();
        const int64_t  now_mono_us = esp_timer_get_time();
        const float dt_s = safe_age_u32(now_us, last_step_us) * 1e-6f;
        last_step_us = now_us;

        // 2. RC link statistics (counts every gap > rc_hold_gap_ms = STAGE1 event, armed or not, + max gaps).
        //    The failsafe decision itself (OK / STAGE1 HOLD / STAGE2 DISARM) is taken in FlightModeManager
        //    from the silence age below; thresholds live in flight_pins.hpp.
        const RcLinkStats rc_stats = link_mon.update(
            rc_snap.ever_received,
            now_ms,
            rc_snap.last_rx_ms,
            rc_snap.max_pkt_gap_since_read_ms,
            CFG.rc_hold_gap_ms,
            prev_step_armed);

        PilotInput pin{};
        for (int i = 0; i < 8; ++i) pin.raw_ch[i] = rc_snap.ch[i];
        pin.req_mode = rc_snap.req_mode;
        pin.flags = rc_snap.flags;
        pin.hover_cal_pwm = rc_snap.hover_cal_pwm;
        pin.target_alt_mm = rc_snap.target_alt_mm;
        // Silence age (cross-core safe); 0xFFFFFFFF before the first packet -> STAGE2 (disarmed anyway)
        pin.rc_silence_ms = rc_snap.ever_received ? safe_age_u32(now_ms, rc_snap.last_rx_ms) : 0xFFFFFFFFu;

        AttitudeFeedback att_fb{};
        att_fb.roll_deg = board.roll_deg_x10 * 0.1f;
        att_fb.pitch_deg = board.pitch_deg_x10 * 0.1f;
        att_fb.fresh = board.has_att && (safe_age_u32(now_us, board.att_rx_us) < 200000u);

        constexpr float kDegToRad = 3.14159265359f / 180.0f;
        const int64_t rel_now_us = std::max<int64_t>(0, now_mono_us - g_boot_mono_us);
        const int64_t rel_alt_us = std::clamp<int64_t>(
            sen_snap.alt_ts_mono_us - g_boot_mono_us, 0, rel_now_us);
        AltitudeSample alt_samp{};
        alt_samp.slant_range_m = sen_snap.alt.slant_range_m;
        alt_samp.roll_rad = att_fb.roll_deg * kDegToRad;
        alt_samp.pitch_rad = att_fb.pitch_deg * kDegToRad;
        alt_samp.timestamp_s = static_cast<float>(static_cast<double>(rel_alt_us) * 1e-6);
        alt_samp.valid = sen_snap.alt.valid && sen_snap.has_alt_ts && att_fb.fresh;

        const float now_s = static_cast<float>(static_cast<double>(rel_now_us) * 1e-6);
        const ModeStepOutput step_out = mode_mgr.step(
            pin, rc_snap.auto_lease, att_fb, alt_samp, sen_snap.flow,
            sen_snap.alt.velocity_z_mps, now_s, dt_s, telem_seq, now_us);
        prev_step_armed = step_out.armed;
        g_armed_now.store(step_out.armed, std::memory_order_relaxed);
        g_desired_nvs_hover_pwm.store(step_out.nvs_hover_pwm, std::memory_order_relaxed);

        const bool link_ok = (step_out.rc_stage == RcLinkStage::OK);

        // 3. Transmit CRSF RC frame on Serial1. STAGE1 RC HOLD keeps sending (held / centred) frames so Betaflight
        //    does not start its own failsafe; STAGE2 (or never linked) / KILL -> 5-frame DISARM burst, then silence.
        const bool active_tx = (step_out.rc_stage != RcLinkStage::DISARM) && !step_out.kill_latched;
        if (prev_link_alive && !active_tx) {
            disarm_burst = CFG.disarm_burst_frames;
        }
        prev_link_alive = active_tx;

        uint16_t crsf_period_us = static_cast<uint16_t>(
            std::min<uint32_t>(65535u, safe_age_u32(now_us, last_crsf_tx_us)));
        if (active_tx) {
            send_crsf_channels(step_out.crsf_ch);
            last_crsf_tx_us = now_us;
        } else if (disarm_burst > 0) {
            const uint16_t safe_ch[8] = {1500, 1500, 1000, 1500, 1000, CFG.bf_aux2_angle_pwm, 1000, 1000};
            send_crsf_channels(safe_ch);
            last_crsf_tx_us = now_us;
            --disarm_burst;
        }

        // 4. Variant A Tiered MSP Polling Schedule on Serial2 (115200 safe: <= 95 B RX per 20 ms!)
        //    Tier 1 (50 Hz): ATTITUDE + RAW_IMU every tick
        //    Tier 2 (10 Hz each): round-robin MOTOR, MOTOR_TELEMETRY, RC, ANALOG, STATUS_EX
        if (Serial2.availableForWrite() >= 24) {
            NonBlockingMspParser::send_req(kMspAttitudeCmd);
            NonBlockingMspParser::send_req(kMspRawImuCmd);
            static constexpr uint8_t kTier2Cmds[5] = {
                kMspMotorCmd, kMspMotorTelemetryCmd, kMspRcCmd, kMspAnalogCmd, kMspStatusExCmd
            };
            NonBlockingMspParser::send_req(kTier2Cmds[msp_slot]);
            msp_slot = (msp_slot + 1) % 5;
        }

        // 5. Pack 50 Hz FlightTelemUdpPacket & hand off non-blockingly to TaskNet
        ++telem_seq;
        telem_pkt.magic = kFlightTelemMagic;
        telem_pkt.seq = telem_seq;
        telem_pkt.esp_ts_us = now_us;
        telem_pkt.echo_client_ts_us = rc_snap.client_ts_us;
        telem_pkt.crsf_period_us = crsf_period_us;
        telem_pkt.msp_crc_errors = board.crc_errors;

        telem_pkt.active_mode = static_cast<uint8_t>(step_out.active_mode);
        telem_pkt.prev_mode = static_cast<uint8_t>(step_out.prev_mode);
        telem_pkt.mode_reason = static_cast<uint8_t>(step_out.reason);

        const bool msp_fresh = board.has_any_rx && (safe_age_u32(now_us, board.last_any_rx_us) < 500000u);
        uint16_t sflags = 0;
        if (step_out.armed)                         sflags |= kStatusArmed;
        if (step_out.kill_latched)                  sflags |= kStatusKillLatched;
        if (link_ok)                                sflags |= kStatusLinkOk;
        if (sen_snap.alt.valid)                     sflags |= kStatusAltValid;
        if (sen_snap.flow.valid)                    sflags |= kStatusFlowValid;
        if (sen_snap.tof_valid)                     sflags |= kStatusTofValid;
        if (msp_fresh)                              sflags |= kStatusMspFresh;
        if (mode_mgr.altitude_hold().calibrated())  sflags |= kStatusHoverCalibrated;
        if (step_out.alt_fail_hold)                 sflags |= kStatusAltFailHold;
        if (step_out.alt_fail_manual_latch)         sflags |= kStatusAltFailManualLatch;
        if (sen_snap.tof_i2c_400k_fallback)         sflags |= kStatusTofI2c400kFallback;
        if (rc_snap.flags & kRcFlagAltGain1x)       sflags |= kStatusAltGain1x;
        if (step_out.hover_from_nvs)                sflags |= kStatusHoverFromNvs;
        if (step_out.rc_hold)                       sflags |= kStatusRcHold;
        if (step_out.takeoff)                       sflags |= kStatusTakeoff;
        if (step_out.autocal)                       sflags |= kStatusAutoCal;
        telem_pkt.status_flags = sflags;

        telem_pkt.hover_cal_pwm = static_cast<uint16_t>(std::lround(mode_mgr.altitude_hold().hover_pwm()));
        telem_pkt.hover_est_pwm = step_out.hover_est_pwm;
        telem_pkt.hover_est_samples = step_out.hover_est_samples;
        telem_pkt.target_height_mm = step_out.target_height_mm;

        telem_pkt.msp_att_age_ms = safe_age_ms_u16(board.has_att, now_us, board.att_rx_us);
        telem_pkt.msp_imu_age_ms = safe_age_ms_u16(board.has_imu, now_us, board.imu_rx_us);
        telem_pkt.alt_age_ms     = safe_age_ms_u16(sen_snap.has_alt_ts, now_us, sen_snap.alt_ts_us);
        telem_pkt.flow_age_ms    = safe_age_ms_u16(sen_snap.has_flow_ts, now_us, sen_snap.flow_ts_us);
        telem_pkt.tof_age_ms     = safe_age_ms_u16(sen_snap.has_tof_ts, now_us, sen_snap.tof_ts_us);

        telem_pkt.roll_deg_x10  = board.roll_deg_x10;
        telem_pkt.pitch_deg_x10 = board.pitch_deg_x10;
        telem_pkt.yaw_deg       = board.yaw_deg;
        for (int i = 0; i < 3; ++i) {
            telem_pkt.acc_raw[i]  = board.acc_raw[i];
            telem_pkt.gyro_raw[i] = board.gyro_raw[i];
        }
        for (int i = 0; i < 4; ++i) {
            telem_pkt.crsf_ch[i]        = step_out.crsf_ch[i];
            telem_pkt.motor_out[i]      = board.motor_out[i];
            telem_pkt.rpm[i]            = board.rpm[i];
            telem_pkt.dshot_err_x100[i] = board.dshot_err_x100[i];
        }
        for (int i = 0; i < 5; ++i) {
            telem_pkt.msp_rc[i] = board.msp_rc[i];
        }
        telem_pkt.vbat_cv = board.vbat_cv;
        telem_pkt.amps_ca = board.amps_ca;
        telem_pkt.mah     = board.mah;

        telem_pkt.alt_slant_mm  = static_cast<uint16_t>(std::lround(sen_snap.alt.slant_range_m * 1000.0f));
        telem_pkt.alt_height_mm = step_out.computed_height_mm;
        telem_pkt.alt_vz_mms    = static_cast<int16_t>(std::lround(sen_snap.alt.velocity_z_mps * 1000.0f));
        telem_pkt.alt_sample_id = sen_snap.alt_sample_id;

        telem_pkt.flow_dx     = sen_snap.raw_dx;
        telem_pkt.flow_dy     = sen_snap.raw_dy;
        telem_pkt.flow_vx_mms = static_cast<int16_t>(std::lround(sen_snap.flow.velocity_x_mps * 1000.0f));
        telem_pkt.flow_vy_mms = static_cast<int16_t>(std::lround(sen_snap.flow.velocity_y_mps * 1000.0f));
        telem_pkt.flow_squal  = sen_snap.flow.surface_quality;

        telem_pkt.tof_sample_id = sen_snap.tof_sample_id;
        std::memcpy(telem_pkt.tof_dist_mm, sen_snap.tof_mm.data(), sizeof(telem_pkt.tof_dist_mm));

        telem_pkt.uptime_ms             = static_cast<uint32_t>(
            std::min<int64_t>(0xFFFFFFFFLL, std::max<int64_t>(0, now_mono_us) / 1000LL));
        telem_pkt.boot_count            = g_boot_count;
        telem_pkt.reset_reason          = g_boot_reset_reason;
        telem_pkt.wifi_rssi_dbm         = rc_snap.wifi_rssi_dbm;
        telem_pkt.link_loss_total       = rc_stats.link_loss_total;
        telem_pkt.link_loss_while_armed = rc_stats.link_loss_while_armed;
        telem_pkt.rc_gap_ms             = rc_stats.rc_gap_ms;
        telem_pkt.max_rc_gap_1s_ms      = rc_stats.max_rc_gap_1s_ms;
        telem_pkt.max_rc_gap_ms         = rc_stats.max_rc_gap_ms;

        telem_pkt.crc16 = crc16_ccitt(reinterpret_cast<const uint8_t*>(&telem_pkt),
                                      sizeof(telem_pkt) - sizeof(uint16_t));

        xQueueOverwrite(g_telem_queue, &telem_pkt);

        // 6. Strictly non-blocking 2 Hz USB CDC status summary
        if ((safe_age_u32(now_ms, last_usb_log_ms) >= 500u) && Serial && (Serial.availableForWrite() >= 176)) {
            last_usb_log_ms = now_ms;
            Serial.printf("[M%u|%s] T=%u A=%u E=%u R=%u | V=%.2f alt=%dmm rssi=%d gap=%u/%ums loss=%u(%u) crcErr=%u\n",
                          static_cast<unsigned>(step_out.active_mode),
                          step_out.rc_hold ? "HOLD" : (step_out.armed ? "ARM" : (step_out.kill_latched ? "KILL" : "DIS")),
                          step_out.crsf_ch[2], step_out.crsf_ch[0], step_out.crsf_ch[1], step_out.crsf_ch[3],
                          board.vbat_cv * 0.01f,
                          static_cast<int>(step_out.computed_height_mm),
                          static_cast<int>(rc_snap.wifi_rssi_dbm),
                          static_cast<unsigned>(rc_stats.max_rc_gap_1s_ms),
                          static_cast<unsigned>(rc_stats.max_rc_gap_ms),
                          static_cast<unsigned>(rc_stats.link_loss_total),
                          static_cast<unsigned>(rc_stats.link_loss_while_armed),
                          static_cast<unsigned>(board.crc_errors));
        }
    }
}

// Wi-Fi radio settings, re-applied after every mode switch because WiFi.mode() / disconnect(true) / softAP() MAY reset them
// (not verified which of them does): TX power cap (flight_pins.hpp) and no modem-sleep. Read back for the USB banner.
static int8_t g_wifi_txp_qdbm = -1;           // what esp_wifi_get_max_tx_power() returned (0.25 dBm units), -1 = unknown
static int g_wifi_ps = -1;                    // wifi_ps_type_t read back, -1 = unknown
static esp_err_t g_wifi_power_err = ESP_OK;   // first error of the set calls

static void apply_wifi_power_settings() {
    WiFi.setSleep(false);
    esp_err_t e = esp_wifi_set_max_tx_power(CFG.wifi_tx_power_qdbm);
    if (e != ESP_OK && g_wifi_power_err == ESP_OK) g_wifi_power_err = e;
    e = esp_wifi_set_ps(WIFI_PS_NONE);
    if (e != ESP_OK && g_wifi_power_err == ESP_OK) g_wifi_power_err = e;
    int8_t qdbm = -1;
    if (esp_wifi_get_max_tx_power(&qdbm) == ESP_OK) g_wifi_txp_qdbm = qdbm;
    wifi_ps_type_t ps = WIFI_PS_MAX_MODEM;
    if (esp_wifi_get_ps(&ps) == ESP_OK) g_wifi_ps = static_cast<int>(ps);
}

void setup() {
    g_boot_reset_reason = static_cast<uint8_t>(esp_reset_reason());
    g_boot_mono_us = esp_timer_get_time();
    {
        Preferences prefs;
        if (prefs.begin("cf_diag", false)) {
            const uint32_t next_boots = prefs.getUInt("boots", 0u) + 1u;
            prefs.putUInt("boots", next_boots);
            const uint16_t saved_hover = prefs.getUShort("hover_pwm", 0u);
            prefs.end();
            g_boot_count = static_cast<uint16_t>(std::min<uint32_t>(65535u, next_boots));
            if (saved_hover >= 1120u && saved_hover <= 1850u) {
                g_boot_nvs_hover_pwm = saved_hover;
            }
        }
        g_desired_nvs_hover_pwm.store(g_boot_nvs_hover_pwm, std::memory_order_relaxed);
    }

    Serial.begin(CFG.usb_serial_baud);
    Serial.setTxTimeoutMs(0);

    Serial1.setRxBufferSize(256);
    Serial1.begin(CFG.crsf_baud, SERIAL_8N1, CFG.crsf_rx_pin, CFG.crsf_tx_pin);

    Serial2.setRxBufferSize(512);
    Serial2.begin(CFG.msp_baud, SERIAL_8N1, CFG.msp_rx_pin, CFG.msp_tx_pin);

    g_telem_queue = xQueueCreate(1, sizeof(FlightTelemUdpPacket));

    // Bring up Wi-Fi STA (with SoftAP fallback) before starting hard-RT Core 1 loop
    WiFi.mode(WIFI_STA);
    apply_wifi_power_settings();
    WiFi.begin(WIFI_STA_SSID, WIFI_STA_PASS);
    const uint32_t t0 = millis();
    while (WiFi.status() != WL_CONNECTED && (safe_age_u32(millis(), t0) < CFG.sta_connect_timeout_ms)) {
        delay(200);
    }
    if (WiFi.status() == WL_CONNECTED) {
        wifi_is_sta = true;
        wifi_ip_str = WiFi.localIP().toString();
    } else {
        WiFi.disconnect(true);
        delay(50);
        WiFi.mode(WIFI_AP);
        WiFi.softAP(WIFI_AP_SSID, WIFI_AP_PASS, 6, 0, 2);
        wifi_ip_str = WiFi.softAPIP().toString();
    }
    apply_wifi_power_settings();  // after the FINAL mode: the mode switch / disconnect(true) above may have reset it
    udp.begin(CFG.udp_rc_port);

    if (Serial && Serial.availableForWrite() >= 128) {
        Serial.printf("\n=== esp32_flight [%s %s:%u] MSP=%lu boot=%u rst=%u hCal=%u ===\n",
                      wifi_is_sta ? "STA" : "AP", wifi_ip_str.c_str(),
                      CFG.udp_rc_port, static_cast<unsigned long>(CFG.msp_baud),
                      static_cast<unsigned>(g_boot_count),
                      static_cast<unsigned>(g_boot_reset_reason),
                      static_cast<unsigned>(g_boot_nvs_hover_pwm));
        // 0.25 dBm units -> "8.50"; a failed read-back (-1) prints "?" instead of a misleading number
        if (g_wifi_txp_qdbm >= 0) {
            Serial.printf("wifi: txp=%d.%02d dBm (asked %d.%02d) ps=%d (0 = NONE) err=0x%x\n",
                          g_wifi_txp_qdbm / 4, (g_wifi_txp_qdbm % 4) * 25,
                          CFG.wifi_tx_power_qdbm / 4, (CFG.wifi_tx_power_qdbm % 4) * 25, g_wifi_ps,
                          static_cast<unsigned>(g_wifi_power_err));
        } else {
            Serial.printf("wifi: txp=? (asked %d.%02d) ps=%d err=0x%x\n", CFG.wifi_tx_power_qdbm / 4,
                          (CFG.wifi_tx_power_qdbm % 4) * 25, g_wifi_ps, static_cast<unsigned>(g_wifi_power_err));
        }
    }

    // Core 0: Sensor Hub (prio 5) & UDP Network Pump (prio 10)
    xTaskCreatePinnedToCore(task_sensors_core0, "SensorsC0", 8192, nullptr, 5, nullptr, 0);
    xTaskCreatePinnedToCore(task_net_core0,     "NetC0",     6144, nullptr, 10, nullptr, 0);

    // Core 1: Hard Real-Time 50 Hz Control, CRSF & MSP (highest priority: configMAX_PRIORITIES - 1)
    xTaskCreatePinnedToCore(task_control_core1, "ControlC1", 8192, nullptr, configMAX_PRIORITIES - 1, nullptr, 1);
}

void loop() {
    // Arduino loopTask idles permanently so Core 1 belongs exclusively to ControlC1
    vTaskDelay(pdMS_TO_TICKS(1000));
}
