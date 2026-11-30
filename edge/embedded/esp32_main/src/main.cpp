/**
 * @file main.cpp
 * @brief ESP32-S3 N16R8 Sensor Hub Firmware for Chong-Fly.
 *
 * Uses modular per-sensor configuration from `include/sensor_pins.hpp` (`kDefaultHardwareConfig`)
 * and applies the `chong_fly::filters::SensorHubFilter` pipeline from `include/sensor_filters.hpp`.
 */

#include <Arduino.h>
#include <Wire.h>
#include <SPI.h>
#include <Adafruit_VL53L0X.h>
#include <SparkFun_VL53L5CX_Library.h>
#include <vl53l5cx_plugin_xtalk.h>
#include <driver/rtc_io.h>

#include "sensor_pins.hpp"
#include "sensor_filters.hpp"

using namespace chong_fly::pins;
using namespace chong_fly::filters;

// ── Active Hardware Configuration (edit include/sensor_pins.hpp to change GPIOs) ──
HardwareConfig HW = kDefaultHardwareConfig;

// ── Hardware Peripherals & Drivers ──────────────────────────────────────────
TwoWire I2C_Altimeter = TwoWire(0);
TwoWire I2C_Matrix    = TwoWire(1);

Adafruit_VL53L0X lox;
SparkFun_VL53L5CX l5cx;

// ── Filter Pipeline Instance ────────────────────────────────────────────────
SensorHubFilter sensor_hub;

bool has_vl53l0x  = false;
bool has_vl53l5cx = false;
bool has_pmw3901  = false;

uint32_t last_fast_ms = 0;
uint32_t last_alt_ms  = 0;
uint32_t last_grid_ms = 0;

/**
 * @brief Helper to configure optional virtual VCC (HIGH) or GND (LOW) GPIO pins.
 */
static void setup_optional_power_pin(int pin, uint8_t level) {
    if (pin >= 0) {
        pinMode(pin, OUTPUT);
        digitalWrite(pin, level);
    }
}

// ── Custom SPI Driver for PMW3901 (preserves custom ESP32-S3 SPI pins) ──────
static void pmw3901_write(int cs_pin, uint8_t reg, uint8_t value) {
    reg |= 0x80u;
    SPI.beginTransaction(SPISettings(1000000, MSBFIRST, SPI_MODE3));
    digitalWrite(cs_pin, LOW);
    delayMicroseconds(50);
    SPI.transfer(reg);
    SPI.transfer(value);
    delayMicroseconds(50);
    digitalWrite(cs_pin, HIGH);
    SPI.endTransaction();
    delayMicroseconds(200);
}

static uint8_t pmw3901_read(int cs_pin, uint8_t reg) {
    reg &= ~0x80u;
    SPI.beginTransaction(SPISettings(1000000, MSBFIRST, SPI_MODE3));
    digitalWrite(cs_pin, LOW);
    delayMicroseconds(50);
    SPI.transfer(reg);
    delayMicroseconds(50);
    const uint8_t value = SPI.transfer(0);
    delayMicroseconds(100);
    digitalWrite(cs_pin, HIGH);
    SPI.endTransaction();
    return value;
}

static bool pmw3901_try_bus(PMW3901ModuleConfig& cfg) {
    SPI.end();
    pinMode(cfg.cs_pin, OUTPUT);
    digitalWrite(cfg.cs_pin, HIGH);
    SPI.begin(cfg.sck_pin, cfg.miso_pin, cfg.mosi_pin, cfg.cs_pin);

    delay(5);
    digitalWrite(cfg.cs_pin, HIGH);
    delay(2);
    digitalWrite(cfg.cs_pin, LOW);
    delay(2);
    digitalWrite(cfg.cs_pin, HIGH);
    delay(2);

    const uint8_t pre_id = pmw3901_read(cfg.cs_pin, 0x00);

    // Power-on reset requires >= 50ms recovery per PixArt PMW3901 datasheet
    pmw3901_write(cfg.cs_pin, 0x3A, 0x5A);
    delay(55);

    const uint8_t chip_id = pmw3901_read(cfg.cs_pin, 0x00);
    const uint8_t inv_id  = pmw3901_read(cfg.cs_pin, 0x5F);
    Serial.printf("[INFO] PMW3901 probe (CS=%d, MOSI=%d, SCK=%d, MISO=%d): pre=0x%02X, id=0x%02X, inv=0x%02X\n",
                  cfg.cs_pin, cfg.mosi_pin, cfg.sck_pin, cfg.miso_pin, pre_id, chip_id, inv_id);

    if (chip_id != 0x49 && pre_id != 0x49) {
        return false;
    }

    // Clear motion registers once
    for (uint8_t r = 0x02; r <= 0x06; ++r) {
        pmw3901_read(cfg.cs_pin, r);
    }
    delay(1);

    // PixArt PMW3901 performance optimization registers
    const uint8_t init_seq[][2] = {
        {0x7F, 0x00}, {0x61, 0xAD}, {0x7F, 0x03}, {0x40, 0x00}, {0x7F, 0x05},
        {0x41, 0xB3}, {0x43, 0xF1}, {0x45, 0x14}, {0x5B, 0x32}, {0x5F, 0x34},
        {0x7B, 0x08}, {0x7F, 0x06}, {0x44, 0x1B}, {0x40, 0xBF}, {0x4E, 0x3F},
        {0x7F, 0x08}, {0x65, 0x20}, {0x6A, 0x18}, {0x7F, 0x09}, {0x4F, 0xAF},
        {0x5F, 0x40}, {0x48, 0x80}, {0x49, 0x80}, {0x57, 0x77}, {0x60, 0x78},
        {0x61, 0x78}, {0x62, 0x08}, {0x63, 0x50}, {0x7F, 0x0A}, {0x45, 0x60},
        {0x7F, 0x00}, {0x4D, 0x11}, {0x55, 0x80}, {0x74, 0x1F}, {0x75, 0x1F},
        {0x4A, 0x78}, {0x4B, 0x78}, {0x44, 0x08}, {0x45, 0x50}, {0x64, 0xFF},
        {0x65, 0x1F}, {0x7F, 0x14}, {0x65, 0x60}, {0x66, 0x08}, {0x63, 0x78},
        {0x7F, 0x15}, {0x48, 0x58}, {0x7F, 0x07}, {0x41, 0x0D}, {0x43, 0x14},
        {0x4B, 0x0E}, {0x45, 0x0F}, {0x44, 0x42}, {0x4C, 0x80}, {0x7F, 0x10},
        {0x5B, 0x02}, {0x7F, 0x07}, {0x40, 0x41}, {0x70, 0x00}
    };
    for (const auto& pair : init_seq) {
        pmw3901_write(cfg.cs_pin, pair[0], pair[1]);
    }
    delay(100);
    const uint8_t post_seq[][2] = {
        {0x32, 0x44}, {0x7F, 0x07}, {0x40, 0x40}, {0x7F, 0x06}, {0x62, 0xF0},
        {0x63, 0x00}, {0x7F, 0x0D}, {0x48, 0xC0}, {0x6F, 0xD5}, {0x7F, 0x00},
        {0x5B, 0xA0}, {0x4E, 0xA8}, {0x5A, 0x50}, {0x40, 0x80}
    };
    for (const auto& pair : post_seq) {
        pmw3901_write(cfg.cs_pin, pair[0], pair[1]);
    }
    return true;
}

static bool pmw3901_init(PMW3901ModuleConfig& cfg) {
    if (pmw3901_try_bus(cfg)) {
        return true;
    }
    // Fallback if CS and MOSI wires (e.g. GPIO 10 and 11) were swapped on the header
    std::swap(cfg.cs_pin, cfg.mosi_pin);
    if (pmw3901_try_bus(cfg)) {
        return true;
    }
    std::swap(cfg.cs_pin, cfg.mosi_pin);
    return false;
}

static void pmw3901_read_motion(const PMW3901ModuleConfig& cfg,
                                int16_t* dx, int16_t* dy, uint8_t* squal) {
    const uint8_t motion = pmw3901_read(cfg.cs_pin, 0x02);
    // Always read delta registers to unlatch PMW3901 internal hardware accumulator
    const uint8_t dxl = pmw3901_read(cfg.cs_pin, 0x03);
    const uint8_t dxh = pmw3901_read(cfg.cs_pin, 0x04);
    const uint8_t dyl = pmw3901_read(cfg.cs_pin, 0x05);
    const uint8_t dyh = pmw3901_read(cfg.cs_pin, 0x06);
    *squal = pmw3901_read(cfg.cs_pin, 0x07);

    if (motion & 0x80u) {
        *dx = static_cast<int16_t>((static_cast<uint16_t>(dxh) << 8) | dxl);
        *dy = static_cast<int16_t>((static_cast<uint16_t>(dyh) << 8) | dyl);
    } else {
        *dx = 0;
        *dy = 0;
    }
}

/**
 * @brief Reads multisampled 12-bit ADC value from GL5528 photoresistor.
 *
 * Uses GPIO 2 = 3.3V (HIGH) and internal ~45k pull-down on GPIO 1 (ADC1_CH0).
 * Crucially, we do NOT call pinMode() after analogRead() has initialized the ADC
 * channel, because pinMode() in Arduino-ESP32 detaches the ADC bus in periman
 * and causes the next analogRead() to wipe out the RTC pull-down/pull-up!
 */
uint16_t read_gl5528_adc(const GL5528ModuleConfig& cfg) {
    if (!cfg.enabled || cfg.adc_pin < 0) {
        return 0;
    }
    uint32_t acc = 0;
    const int samples = (cfg.oversample_count > 0) ? cfg.oversample_count : 1;
    for (int i = 0; i < samples; ++i) {
        if (cfg.use_internal_pullup) {
            // ESP-IDF 5.x adc_oneshot disables pad pull resistors during conversion.
            // Pre-settle the pin capacitance using the internal ~45k pull-down against
            // GPIO 2 = 3.3V (HIGH), then immediately sample with SAR ADC.
            pinMode(cfg.adc_pin, INPUT_PULLDOWN);
            delayMicroseconds(150);
        }
        acc += analogRead(cfg.adc_pin);
    }
    return static_cast<uint16_t>(acc / samples);
}

static void i2c_bus_recover(int sda_pin, int scl_pin) {
    pinMode(sda_pin, INPUT_PULLUP);
    pinMode(scl_pin, OUTPUT_OPEN_DRAIN);
    digitalWrite(scl_pin, HIGH);
    delayMicroseconds(10);
    for (int i = 0; i < 9; ++i) {
        digitalWrite(scl_pin, LOW);
        delayMicroseconds(10);
        digitalWrite(scl_pin, HIGH);
        delayMicroseconds(10);
    }
    pinMode(sda_pin, OUTPUT_OPEN_DRAIN);
    digitalWrite(sda_pin, LOW);
    delayMicroseconds(10);
    digitalWrite(scl_pin, HIGH);
    delayMicroseconds(10);
    digitalWrite(sda_pin, HIGH);
    delayMicroseconds(10);
}

void setup() {
    Serial.begin(HW.serial_baud);
    Serial.setTxTimeoutMs(0); // Never block the 50 Hz sensor loop if USB monitor is closed
    const uint32_t t_wait = millis();
    while (!Serial && (millis() - t_wait < 1500)) {
        delay(10);
    }
    delay(200);
    Serial.println("\n=== Chong-Fly ESP32-S3 Sensor Hub Initializing ===");

    // 1. Configure optional power/enable pins
    setup_optional_power_pin(HW.vl53l0x.vcc_gpio, HIGH);
    setup_optional_power_pin(HW.vl53l0x.gnd_gpio, LOW);
    setup_optional_power_pin(HW.vl53l0x.xshut_pin, HIGH);

    setup_optional_power_pin(HW.vl53l5cx.lpn_pin, HIGH);
    setup_optional_power_pin(HW.vl53l5cx.i2c_rst_pin, LOW);

    setup_optional_power_pin(HW.pmw3901.vcc_gpio, HIGH);
    setup_optional_power_pin(HW.pmw3901.gnd_gpio, LOW);
    setup_optional_power_pin(HW.pmw3901.rst_pin, HIGH);

    // For bare GL5528 between GPIO 1 and GPIO 2: drive GPIO 2 HIGH (3.3V) and
    // measure GPIO 1 (ADC1_CH0) with internal ~45k pull-down.
    setup_optional_power_pin(HW.gl5528.gnd_gpio, HW.gl5528.use_internal_pullup ? HIGH : LOW);
    analogReadResolution(12);

    delay(100); // Allow sensors to stabilize after power-up

    // 2. Initialize VL53L0X (1D Altimeter)
    if (HW.vl53l0x.enabled) {
        i2c_bus_recover(HW.vl53l0x.sda_pin, HW.vl53l0x.scl_pin);
        I2C_Altimeter.begin(HW.vl53l0x.sda_pin, HW.vl53l0x.scl_pin, HW.vl53l0x.i2c_freq_hz);
        if (lox.begin(HW.vl53l0x.i2c_addr, false, &I2C_Altimeter)) {
            lox.setMeasurementTimingBudgetMicroSeconds(20000);
            lox.startRange(); // Kick off first non-blocking measurement
            has_vl53l0x = true;
            Serial.printf("[OK] VL53L0X Altimeter on SDA=%d, SCL=%d\n",
                          HW.vl53l0x.sda_pin, HW.vl53l0x.scl_pin);
        } else {
            Serial.println("[WARN] VL53L0X not detected");
        }
    }

    // 3. Initialize PMW3901 (Optical Flow)
    if (HW.pmw3901.enabled) {
        if (pmw3901_init(HW.pmw3901)) {
            has_pmw3901 = true;
            Serial.printf("[OK] PMW3901 Optical Flow on CS=%d, MOSI=%d, SCK=%d, MISO=%d\n",
                          HW.pmw3901.cs_pin, HW.pmw3901.mosi_pin, HW.pmw3901.sck_pin, HW.pmw3901.miso_pin);
        } else {
            Serial.println("[WARN] PMW3901 not detected");
        }
    }

    // 4. Initialize VL53L5CX V2 (8x8 Depth Matrix)
    if (HW.vl53l5cx.enabled) {
        for (int attempt = 1; attempt <= 3 && !has_vl53l5cx; ++attempt) {
            if (attempt > 1) {
                Serial.printf("[INFO] Retrying VL53L5CX init (attempt %d)...\n", attempt);
                I2C_Matrix.end();
                setup_optional_power_pin(HW.vl53l5cx.lpn_pin, LOW);
                delay(20);
                setup_optional_power_pin(HW.vl53l5cx.lpn_pin, HIGH);
                delay(50);
            }
            i2c_bus_recover(HW.vl53l5cx.sda_pin, HW.vl53l5cx.scl_pin);
            // Use 400 kHz for reliable 84KB ULD firmware upload over Dupont wires
            I2C_Matrix.begin(HW.vl53l5cx.sda_pin, HW.vl53l5cx.scl_pin, 400000);
            I2C_Matrix.beginTransmission(HW.vl53l5cx.i2c_addr);
            const uint8_t ack = I2C_Matrix.endTransmission();
            Serial.printf("[INFO] VL53L5CX I2C probe 0x%02X on SDA=%d, SCL=%d -> ack=%u\n",
                          HW.vl53l5cx.i2c_addr, HW.vl53l5cx.sda_pin, HW.vl53l5cx.scl_pin, ack);
            if ( l5cx.begin(HW.vl53l5cx.i2c_addr, I2C_Matrix)) {
                I2C_Matrix.setClock(HW.vl53l5cx.i2c_freq_hz);
                l5cx.setResolution(8 * 8);
                l5cx.setRangingFrequency(HW.vl53l5cx.ranging_freq_hz);
                l5cx.setRangingMode(HW.vl53l5cx.continuous_mode ?
                                    SF_VL53L5CX_RANGING_MODE::CONTINUOUS :
                                    SF_VL53L5CX_RANGING_MODE::AUTONOMOUS);
                l5cx.setSharpenerPercent(HW.vl53l5cx.sharpener_percent);
                l5cx.setTargetOrder(HW.vl53l5cx.target_order == 2 ?
                                    SF_VL53L5CX_TARGET_ORDER::STRONGEST :
                                    SF_VL53L5CX_TARGET_ORDER::CLOSEST);
                if (HW.vl53l5cx.xtalk_margin_kcps > 0) {
                    vl53l5cx_set_xtalk_margin(l5cx.Dev, HW.vl53l5cx.xtalk_margin_kcps);
                }
                l5cx.startRanging();
                has_vl53l5cx = true;
                Serial.printf("[OK] VL53L5CX 8x8 Matrix on SDA=%d, SCL=%d (%d Hz, Sharpener=%u%%, TargetOrder=%s, XtalkMargin=%lu)\n",
                              HW.vl53l5cx.sda_pin, HW.vl53l5cx.scl_pin, HW.vl53l5cx.ranging_freq_hz,
                              HW.vl53l5cx.sharpener_percent,
                              (HW.vl53l5cx.target_order == 2) ? "STRONGEST" : "CLOSEST",
                              static_cast<unsigned long>(HW.vl53l5cx.xtalk_margin_kcps));
            }
        }
        if (!has_vl53l5cx) {
            Serial.println("[WARN] VL53L5CX not detected");
        }
    }

    last_fast_ms = millis();
    last_alt_ms  = millis();
    last_grid_ms = millis();
}

void loop() {
    const uint32_t now_ms = millis();

    if (now_ms - last_fast_ms >= HW.loop_period_ms) {
        const float dt = (now_ms - last_fast_ms) * 0.001f;
        last_fast_ms = now_ms;
        sensor_hub.set_timestamp_ms(now_ms);

        // 1. Update GL5528 Ambient Light Filter
        uint16_t raw_adc = 0;
        if (HW.gl5528.enabled) {
            raw_adc = read_gl5528_adc(HW.gl5528);
            sensor_hub.update_light(raw_adc, dt);
        }

        // 2. Update VL53L0X Altimeter Filter (non-blocking single-shot chain with true physical dt)
        if (has_vl53l0x && lox.isRangeComplete()) {
            const uint16_t range_mm = lox.readRangeResult();
            const uint8_t status = lox.readRangeStatus();
            lox.startRange(); // Immediately start next non-blocking measurement
            const float dt_alt = (last_alt_ms > 0) ? (now_ms - last_alt_ms) * 0.001f : dt;
            last_alt_ms = now_ms;
            sensor_hub.update_altimeter(range_mm, status, dt_alt);
        } else if (has_vl53l0x && last_alt_ms > 0 && (now_ms - last_alt_ms > 150)) {
            // Polling timeout (>150ms without completion): handle dropout cleanly
            sensor_hub.handle_altimeter_dropout(dt);
        }

        // 3. Update PMW3901 Optical Flow Filter
        int16_t last_dx = 0, last_dy = 0;
        if (has_pmw3901) {
            uint8_t squal = 0;
            pmw3901_read_motion(HW.pmw3901, &last_dx, &last_dy, &squal);
            sensor_hub.update_optical_flow(last_dx, last_dy, squal, dt);
        }

        // 4. Update VL53L5CX 8x8 Matrix Filter whenever a new frame is ready
        static uint8_t last_target_status[64] = {0};
        static int16_t last_raw_mm[64] = {0};
        if (has_vl53l5cx && l5cx.isDataReady()) {
            VL53L5CX_ResultsData results;
            if (l5cx.getRangingData(&results)) {
                const float dt_grid = (now_ms - last_grid_ms) * 0.001f;
                last_grid_ms = now_ms;
                memcpy(last_target_status, results.target_status, sizeof(last_target_status));
                memcpy(last_raw_mm, results.distance_mm, sizeof(last_raw_mm));
                sensor_hub.update_tof_grid(results.distance_mm, results.target_status, dt_grid);
            }
        }

        // 5. Emit Clean Telemetry Frame (JSON line at 50 Hz)
        const CleanSensorFrame& f = sensor_hub.frame();
        Serial.printf(
            "{\"ts\":%lu,\"ok\":[%d,%d,%d],\"alt_m\":%.3f,\"alt_v\":%d,\"vz\":%.3f,"
            "\"fx\":%.3f,\"fy\":%.3f,\"dx\":%d,\"dy\":%d,\"fv\":%d,\"squal\":%u,"
            "\"light\":%.2f,\"adc\":%u,\"dark\":%d,\"tof\":[",
            static_cast<unsigned long>(f.timestamp_ms),
            has_vl53l0x ? 1 : 0,
            has_vl53l5cx ? 1 : 0,
            has_pmw3901 ? 1 : 0,
            f.altimeter.distance_m,
            f.altimeter.valid ? 1 : 0,
            f.altimeter.velocity_z_mps,
            f.optical_flow.flow_x_norm,
            f.optical_flow.flow_y_norm,
            last_dx,
            last_dy,
            f.optical_flow.valid ? 1 : 0,
            static_cast<unsigned>(f.optical_flow.surface_quality),
            f.light.light_norm,
            static_cast<unsigned>(raw_adc),
            f.light.is_low_light ? 1 : 0
        );
        for (int i = 0; i < 64; ++i) {
            Serial.printf("%.4f%s", f.tof_grid.depth_norm[i], (i < 63) ? "," : "");
        }
        Serial.print("],\"st\":[");
        for (int i = 0; i < 64; ++i) {
            Serial.printf("%u%s", last_target_status[i], (i < 63) ? "," : "");
        }
        Serial.print("],\"raw\":[");
        for (int i = 0; i < 64; ++i) {
            Serial.printf("%d%s", last_raw_mm[i], (i < 63) ? "," : "");
        }
        Serial.println("]}");
    }
}
