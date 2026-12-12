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
static constexpr uint16_t kAutoSetptMagic  = 0xCF53;  // 18-byte M5 AUTO neural setpoint lease
static constexpr uint16_t kFlightTelemMagic = 0xCF52; // 282-byte full flight + sensor + link telemetry

enum class FlightMode : uint8_t {
    M0_SENSORS   = 0,  // Motors locked, ARM impossible, sensor stream only
    M1_HOVER     = 1,  // AltitudeHold (0.5m +-0.3m), tilt <= 8 deg, flow P/D damping, yaw <= 45 deg/s
    M2_CALM      = 2,  // AltitudeHold, tilt <= 15 deg, yaw <= 90 deg/s, stick expo
    M3_NORMAL    = 3,  // Manual throttle slew <= 1200 us/s + expo, tilt <= 25 deg, yaw <= 170 deg/s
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
    // TAKEOFF (auto take-off, see flight_modes.hpp). Values only ever appended: the sender / flight_logger tables and
    // edge/flight_link decode mode_reason as a plain number.
    TAKEOFF_START           = 13,  // ramp started (armed M3 on the ground)
    TAKEOFF_COMPLETE        = 14,  // altimeter >= handoff height: AltitudeHold took over in M1 (hover seeded from the ramp)
    TAKEOFF_TIMEOUT         = 15,  // no valid height >= handoff after takeoff_cap_dwell_s at the throttle ceiling -> M3, slide down
    TAKEOFF_ABORT_STICKS    = 16,  // roll / pitch / yaw stick moved -> M3
    TAKEOFF_ABORT_TILT      = 17,  // tilt > takeoff_abort_tilt_deg -> M3
    TAKEOFF_ABORT_ALT_LOST  = 18,  // altimeter invalid for > takeoff_alt_lost_s -> M3
    DENY_TAKEOFF            = 19,  // takeoff / M1 / M2 / M5 / arm-in-M1/M2 refused: not on the ground, sticks, tilt, ...
    TAKEOFF_ABORT_USER      = 20,  // the pilot requested M3 during the takeoff
    TAKEOFF_ABORT_RC_HOLD   = 21,  // STAGE1 RC HOLD during the takeoff (STAGE1 slides the throttle down itself)
    // AUTOCAL (automatic hover calibration at cal_target_m, see flight_modes.hpp). Appended after TAKEOFF_*: same plain-number decoding.
    CAL_START               = 22,  // calibration started (armed M3 on the ground): take-off ramp, then the closed-loop climb
    CAL_COMPLETE            = 23,  // hover throttle measured and applied (RAM now, NVS at disarm); M1 holds cal_target_m
    CAL_TIMEOUT             = 24,  // no steady window within cal_timeout_s of the hand-off -> M3, slide down
    CAL_ABORT_HIGH          = 25,  // height > cal_abort_high_m (the tether is 0.7 m) -> M3, slide down
    CAL_RESULT_BAD          = 26,  // the measured hover throttle is outside the sane range / at the ceiling -> M3, slide down, NVS untouched
};

// Control packet flags (`FlightRcUdpPacket::flags`)
static constexpr uint8_t kRcFlagKill          = 0x01;
static constexpr uint8_t kRcFlagM4UnlockCombo = 0x02;
static constexpr uint8_t kRcFlagSetHoverPwm   = 0x04;
static constexpr uint8_t kRcFlagAltGain1x     = 0x08;  // 0 = safe 0.5x kp/kd/ki; 1 = full 1.0x
static constexpr uint8_t kRcFlagEnableAuto    = 0x10;  // Explicit opt-in for M5 AUTO stub
static constexpr uint8_t kRcFlagClearHoverPwm = 0x20;  // Clear hover_pwm calibration (RAM + NVS)
static constexpr uint8_t kRcFlagTakeoff       = 0x40;  // Auto take-off request: acts on the RISING edge only (armed M3, on the ground)
static constexpr uint8_t kRcFlagAutoCal       = 0x80;  // Automatic hover calibration request (like kRcFlagTakeoff: rising edge + M1 request); the LAST free flag bit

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
static constexpr uint16_t kStatusHoverFromNvs       = (1u << 12); // 1 = loaded from NVS, 0 = set by sender
static constexpr uint16_t kStatusRcHold             = (1u << 13); // 1 = ARMED and in STAGE1 RC HOLD (RC silent > rc_hold_gap_ms)
static constexpr uint16_t kStatusTakeoff            = (1u << 14); // 1 = auto take-off ramp in progress (armed, active mode M3)
static constexpr uint16_t kStatusAutoCal            = (1u << 15); // 1 = the running take-off is a hover calibration (bit 14 is set too); the LAST status bit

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
    uint16_t hover_cal_pwm;  // Applied when kRcFlagSetHoverPwm is set (1120..1850)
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

    uint32_t uptime_ms;             // Monotonic ESP32 uptime in ms (esp_timer_get_time / 1000)
    uint16_t boot_count;            // Persistent NVS boot counter (detects any reboot)
    uint8_t  reset_reason;          // esp_reset_reason_t code at boot
    int8_t   wifi_rssi_dbm;         // STA or connected SoftAP client RSSI in dBm (-127 if N/A)
    uint16_t link_loss_total;       // RC gaps > rc_hold_gap_ms (200 ms) = STAGE1 RC HOLD events, any arm state
    uint16_t link_loss_while_armed; // Same gaps while ARMED (STAGE1 hold; STAGE2 disarm shows as reason LINK_LOSS_DISARM)
    uint16_t rc_gap_ms;             // Current 20 ms tick RC packet gap / silence age in ms
    uint16_t max_rc_gap_1s_ms;      // Rolling 1.0 s (50-tick) peak RC gap in ms
    uint16_t max_rc_gap_ms;         // All-time uptime peak RC gap since first RC packet in ms

    uint16_t crc16;                 // CRC16-CCITT over all preceding bytes
};
static_assert(sizeof(FlightTelemUdpPacket) == 282, "FlightTelemUdpPacket must be 282 bytes");

#pragma pack(pop)

/**
 * @brief Cross-core & 32-bit wraparound-safe elapsed age in ticks (ms or us).
 *
 * Uses modular signed difference `int32_t(now - ts)`:
 *   - If `ts` was written on Core 0 right after `now` was sampled on Core 1
 *     (`diff < 0`, e.g. `last_rx = now + 1`), clamps to `0` instead of
 *     underflowing to `0xFFFFFFFF`.
 *   - Correctly spans 32-bit rollover (`0xFFFFFFFF -> 0x00000000`) for any
 *     elapsed interval up to `INT32_MAX` (~24.8 days in ms / ~35.8 min in us).
 */
inline constexpr uint32_t safe_age_u32(uint32_t now, uint32_t ts) {
    const int32_t diff = static_cast<int32_t>(now - ts);
    return (diff < 0) ? 0u : static_cast<uint32_t>(diff);
}

inline constexpr uint16_t safe_age_ms_u16(bool has_sample, uint32_t now_us, uint32_t ts_us) {
    if (!has_sample) return 65535u;
    const uint32_t age_ms = safe_age_u32(now_us, ts_us) / 1000u;
    return (age_ms > 65535u) ? 65535u : static_cast<uint16_t>(age_ms);
}

inline constexpr bool is_rc_link_alive(bool ever_received,
                                       uint32_t now_ms,
                                       uint32_t last_rx_ms,
                                       uint32_t timeout_ms) {
    return ever_received && (safe_age_u32(now_ms, last_rx_ms) <= timeout_ms);
}

struct RcLinkStats {
    bool     link_ok = false;
    uint16_t rc_gap_ms = 0;
    uint16_t max_rc_gap_1s_ms = 0;
    uint16_t max_rc_gap_ms = 0;
    uint16_t link_loss_total = 0;
    uint16_t link_loss_while_armed = 0;
};

/**
 * @brief 50 Hz RC Watchdog & Gap Tracker (shared between Core 1 and host tests).
 *
 * Counts EVERY watchdog trip (`> timeout_ms` without RC packet) regardless of
 * arm state (`link_loss_total`), separately tracks trips while armed
 * (`link_loss_while_armed`), and maintains both all-time `max_rc_gap_ms` and
 * rolling 1-second (50-tick) `max_rc_gap_1s_ms`.
 */
class RcLinkMonitor {
public:
    static constexpr std::size_t kWindowTicks = 50;  // 50 * 20 ms = 1.00 s

    RcLinkStats update(bool ever_received,
                       uint32_t now_ms,
                       uint32_t last_rx_ms,
                       uint32_t max_inter_pkt_gap_ms,
                       uint32_t timeout_ms,
                       bool was_armed) {
        RcLinkStats out{};
        if (!ever_received) {
            was_link_ok_ = false;
            return out;
        }

        const uint32_t age_ms = safe_age_u32(now_ms, last_rx_ms);
        const bool alive = (age_ms <= timeout_ms);
        if (was_link_ok_ && (!alive || max_inter_pkt_gap_ms > timeout_ms)) {
            if (loss_total_ < 65535u) ++loss_total_;
            if (was_armed && loss_armed_ < 65535u) ++loss_armed_;
        }
        was_link_ok_ = alive;

        const uint32_t raw_gap = (age_ms > max_inter_pkt_gap_ms) ? age_ms : max_inter_pkt_gap_ms;
        const uint16_t gap_u16 = (raw_gap > 65535u) ? 65535u : static_cast<uint16_t>(raw_gap);

        if (gap_u16 > max_all_ms_) {
            max_all_ms_ = gap_u16;
        }

        ring_[head_] = gap_u16;
        head_ = (head_ + 1u) % kWindowTicks;
        if (filled_ < kWindowTicks) ++filled_;

        uint16_t max_1s = 0;
        for (std::size_t i = 0; i < filled_; ++i) {
            if (ring_[i] > max_1s) max_1s = ring_[i];
        }

        out.link_ok = alive;
        out.rc_gap_ms = gap_u16;
        out.max_rc_gap_1s_ms = max_1s;
        out.max_rc_gap_ms = max_all_ms_;
        out.link_loss_total = loss_total_;
        out.link_loss_while_armed = loss_armed_;
        return out;
    }

private:
    uint16_t ring_[kWindowTicks]{};
    std::size_t head_ = 0;
    std::size_t filled_ = 0;
    uint16_t max_all_ms_ = 0;
    uint16_t loss_total_ = 0;
    uint16_t loss_armed_ = 0;
    bool was_link_ok_ = false;
};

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
