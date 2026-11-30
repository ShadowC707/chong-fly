#pragma once
/**
 * @file flight_protocol.hpp
 * @brief Binary UDP wire protocol definitions between laptop (`gpw70_udp_sender.py`,
 *        `flight_logger.py`) and `esp32_flight`.
 */

#include <cstdint>

namespace chong_fly {
namespace protocol {

static constexpr uint16_t kLegacyRcMagic   = 0xCF50;  // 22-byte legacy RC packet
static constexpr uint16_t kFlightRcMagic   = 0xCF54;  // 31-byte M0-M5 RC + calibration packet
static constexpr uint16_t kAutoSetptMagic  = 0xCF53;  // 20-byte M5 AUTO neural setpoint lease
static constexpr uint16_t kFlightTelemMagic = 0xCF52; // 264-byte full flight + sensor telemetry

enum class FlightMode : uint8_t {
    M0_SENSORS   = 0,  // Motors locked, ARM impossible, sensor stream only
    M1_HOVER     = 1,  // AltitudeHold (0.5m +-0.3m), tilt <= 8 deg, flow P/D damping, yaw <= 45 deg/s
    M2_CALM      = 2,  // AltitudeHold, tilt <= 15 deg, yaw <= 90 deg/s, stick expo
    M3_NORMAL    = 3,  // Manual throttle slew <= 300 us/s + expo, tilt <= 25 deg, yaw <= 170 deg/s
    M4_UNLIMITED = 4,  // Direct pass-through (25 deg ANGLE, full rates, no slew), combo required
    M5_AUTO      = 5,  // Neural R/P/Y + AltitudeHold (disabled stub; stick overrides -> M2)
};

enum class ModeReason : uint8_t {
    BOOT                    = 0,
    USER_REQ                = 1,
    DENY_STICKS_NOT_CENTER  = 2,
    DENY_NO_HOVER_CAL       = 3,
    DENY_M4_COMBO_REQUIRED  = 4,
    DENY_AUTO_DISABLED      = 5,
    ALT_FAIL_HOLD_1S        = 6,
    ALT_FAIL_FALLBACK_M3    = 7,
    STICK_OVERRIDE_TO_M2    = 8,
    TILT_OVER_60_DISARM     = 9,
    LINK_LOSS_DISARM        = 10,
    KILL_SWITCH             = 11,
    AUTO_LEASE_EXPIRED      = 12,
};

// Control packet flags (`FlightRcUdpPacket::flags`)
static constexpr uint8_t kRcFlagKill          = 0x01;
static constexpr uint8_t kRcFlagM4UnlockCombo = 0x02;
static constexpr uint8_t kRcFlagSetHoverPwm   = 0x04;
static constexpr uint8_t kRcFlagAltGain1x     = 0x08;  // 0 = safe 0.5x kp/kd/ki; 1 = full 1.0x
static constexpr uint8_t kRcFlagEnableAuto    = 0x10;  // Explicit opt-in for M5 AUTO stub

// Telemetry status flags (`FlightTelemUdpPacket::status_flags`)
static constexpr uint16_t kStatusArmed              = (1u << 0);
static constexpr uint16_t kStatusKillLatched        = (1u << 1);
static constexpr uint16_t kStatusLinkOk             = (1u << 2);
static constexpr uint16_t kStatusAltValid           = (1u << 3);
static constexpr uint16_t kStatusFlowValid          = (1u << 4);
static constexpr uint16_t kStatusTofValid           = (1u << 5);
static constexpr uint16_t kStatusMspFresh           = (1u << 6);
static constexpr uint16_t kStatusHoverCalibrated    = (1u << 7);
static constexpr uint16_t kStatusAltFailHold        = (1u << 8);
static constexpr uint16_t kStatusAltFailManualLatch = (1u << 9);
static constexpr uint16_t kStatusTofI2c400kFallback = (1u << 10);
static constexpr uint16_t kStatusAltGain1x          = (1u << 11);

#pragma pack(push, 1)

struct LegacyRcUdpPacket {
    uint16_t magic;      // 0xCF50
    uint16_t seq;
    uint16_t ch[8];      // AETR1234
    uint8_t  flags;      // bit0 = KILL
    uint8_t  crc8;       // XOR of bytes [0..20]
};
static_assert(sizeof(LegacyRcUdpPacket) == 22, "LegacyRcUdpPacket must be 22 bytes");

struct FlightRcUdpPacket {
    uint16_t magic;          // 0xCF54
    uint16_t seq;
    uint32_t client_ts_us;   // Echoed back in telemetry for RTT measurement
    uint16_t ch[8];          // AETR1234 [1000..2000]
    uint8_t  req_mode;       // FlightMode (0..5)
    uint8_t  flags;          // kRcFlag*
    uint16_t hover_cal_pwm;  // Applied when kRcFlagSetHoverPwm is set (1120..1750)
    int16_t  target_alt_mm;  // Target height in mm for M1/M2 (200..800; 0 = 500mm default)
    uint8_t  crc8;           // XOR of bytes [0..29]
};
static_assert(sizeof(FlightRcUdpPacket) == 31, "FlightRcUdpPacket must be 31 bytes");

struct AutoSetpointUdpPacket {
    uint16_t magic;            // 0xCF53
    uint32_t sensor_seq_echo;  // Must match latest telemetry seq (CommandGate lease)
    uint16_t ttl_ms;           // Max 40 ms
    uint16_t trpy_pwm[4];      // Policy order: [Throttle(ignored), Roll, Pitch, Yaw]
    uint8_t  flags;            // bit0 = valid lease
    uint8_t  crc8;             // XOR of bytes [0..16]
};
static_assert(sizeof(AutoSetpointUdpPacket) == 18, "AutoSetpointUdpPacket must be 18 bytes");

struct FlightTelemUdpPacket {
    uint16_t magic;                 // 0xCF52
    uint32_t seq;                   // Monotonic telemetry sequence (also used by CommandGate)
    uint32_t esp_ts_us;             // ESP32 micros()
    uint32_t echo_client_ts_us;     // Latest received FlightRcUdpPacket::client_ts_us
    uint16_t crsf_period_us;        // Measured period between CRSF frames (~20000 us)
    uint16_t msp_crc_errors;        // Cumulative UART2 MSP CRC error count

    uint8_t  active_mode;           // FlightMode (0..5)
    uint8_t  prev_mode;             // Previous FlightMode
    uint8_t  mode_reason;           // ModeReason
    uint16_t status_flags;          // kStatus*
    uint16_t hover_cal_pwm;         // Active calibrated hover PWM (0 if uncalibrated)
    uint16_t hover_est_pwm;         // Live M3 hover estimator (|vz| < 0.10 m/s)
    uint16_t hover_est_samples;     // Number of M3 samples accumulated in hover estimator
    int16_t  target_height_mm;      // Active AltitudeHold target height in mm

    uint16_t msp_att_age_ms;        // Age of MSP_ATTITUDE
    uint16_t msp_imu_age_ms;        // Age of MSP_RAW_IMU
    uint16_t alt_age_ms;            // Age of VL53L0X sample
    uint16_t flow_age_ms;           // Age of PMW3901 sample
    uint16_t tof_age_ms;            // Age of VL53L5CX 8x8 frame

    int16_t  roll_deg_x10;          // 0.1 deg (FLU +right)
    int16_t  pitch_deg_x10;         // 0.1 deg (FLU +nose-down)
    int16_t  yaw_deg;               // 1 deg (CW from top)
    int16_t  acc_raw[3];            // MSP_RAW_IMU accelerometer
    int16_t  gyro_raw[3];           // MSP_RAW_IMU gyro

    uint16_t crsf_ch[4];            // Output AETR sent to Betaflight [Roll, Pitch, Thr, Yaw]
    uint16_t msp_rc[5];             // MSP_RC readback [Roll, Pitch, Yaw, Thr, AUX1]
    uint16_t motor_out[4];          // MSP_MOTOR [M1..M4]
    uint32_t rpm[4];                // MSP_MOTOR_TELEMETRY RPM [M1..M4]
    uint16_t dshot_err_x100[4];     // MSP_MOTOR_TELEMETRY invalid% * 100

    uint16_t vbat_cv;               // 0.01 V
    int16_t  amps_ca;               // 0.01 A
    uint16_t mah;                   // mAh drawn

    uint16_t alt_slant_mm;          // Median-despiked VL53L0X slant range (before cos)
    int16_t  alt_height_mm;         // Tilt-compensated height (single cos)
    int16_t  alt_vz_mms;            // Vertical speed in mm/s
    uint16_t alt_sample_id;         // Monotonic VL53L0X sample counter

    int16_t  flow_dx;               // Raw PMW3901 delta X
    int16_t  flow_dy;               // Raw PMW3901 delta Y
    int16_t  flow_vx_mms;           // Gyro-derotated ground speed X (mm/s)
    int16_t  flow_vy_mms;           // Gyro-derotated ground speed Y (mm/s)
    uint8_t  flow_squal;            // Smoothed surface quality (0..255)

    uint16_t tof_sample_id;         // Monotonic VL53L5CX frame counter
    uint16_t tof_dist_mm[64];       // Filtered 8x8 ToF distances in mm [60..3500]

    uint16_t crc16;                 // CRC16-CCITT over all preceding bytes
};
static_assert(sizeof(FlightTelemUdpPacket) == 264, "FlightTelemUdpPacket must be 264 bytes");

#pragma pack(pop)

inline uint8_t xor_crc8(const uint8_t* data, std::size_t len) {
    uint8_t c = 0;
    for (std::size_t i = 0; i < len; ++i) c ^= data[i];
    return c;
}

inline uint16_t crc16_ccitt(const uint8_t* data, std::size_t len) {
    uint16_t crc = 0xFFFFu;
    for (std::size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint16_t>(data[i]) << 8;
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 0x8000u) ? static_cast<uint16_t>((crc << 1) ^ 0x1021u)
                                  : static_cast<uint16_t>(crc << 1);
        }
    }
    return crc;
}

} // namespace protocol
} // namespace chong_fly
