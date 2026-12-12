#pragma once
/**
 * @file altitude_hold.hpp
 * @brief Direct C++17 port of `simulation/altitude_control.py` (`AltitudeHold`, `range-altitude-v1`).
 *
 * Hardware safety rules enforced:
 *   1. `hover_pwm`, `min_pwm`, and `max_pwm` are NEVER taken from simulation (`1213`).
 *      Controller starts UNCALIBRATED (`calibrated() == false`).
 *   2. Once `configure_hover(measured_hover_pwm, motor_idle_pwm, gain_scale)` is called:
 *        max_pwm = min(1950, hover_pwm + 250)
 *        min_pwm = max(motor_idle_pwm, hover_pwm - 150)
 *        kp = 4.0 * gain_scale, kd = 3.0 * gain_scale, ki = 0.8 * gain_scale
 *      (Initial flights use `gain_scale = 0.5f`).
 *   3. Expects `slant_range_m` (median-despiked VL53L0X range BEFORE tilt compensation)
 *      and applies `cos(roll) * cos(pitch)` ONCE AND ONLY ONCE.
 *   4. Exception-free for hard real-time embedded execution on ESP32-S3 Core 1.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace chong_fly {
namespace control {

enum class AltFault : uint8_t {
    NONE                = 0,
    NOT_CALIBRATED      = 1,
    INVALID_SAMPLE      = 2,
    STALE_TELEMETRY     = 3,
    OUT_OF_RANGE        = 4,
    EXCESSIVE_TILT      = 5,
    NONMONOTONIC_GAP    = 6,
    ABRUPT_RANGE_JUMP   = 7,
};

struct AltitudeSample {
    float slant_range_m = 0.0f;  // Uncompensated slant laser distance (m)
    float roll_rad      = 0.0f;  // FLU roll (rad)
    float pitch_rad     = 0.0f;  // FLU pitch (rad)
    float timestamp_s   = 0.0f;  // Monotonic capture timestamp (s)
    bool  valid         = false;
};

struct AltitudeConfig {
    float base_kp = 4.0f;
    float base_kd = 3.0f;
    float base_ki = 0.8f;

    float kp = 2.0f;                         // Default 0.5x until full gain enabled
    float kd = 1.5f;
    float ki = 0.4f;
    float integral_limit = 0.5f;
    float velocity_filter_tau_s = 0.12f;
    float max_acceleration_mps2 = 3.0f;
    float gravity_mps2 = 9.81f;

    float hover_pwm = 0.0f;                  // Must be set via configure_hover()
    float min_pwm = 1090.0f;
    float max_pwm = 1340.0f;
    float slew_pwm_per_s = 150.0f;

    float min_range_m = 0.08f;
    float max_range_m = 1.90f;               // Physical VL53L0X ceiling (~1.8..1.9 m)
    float min_tilt_cosine = 0.70f;           // ~45.6 deg max tilt for valid laser cone
    float emitter_below_center_m = 0.018f;
    float max_age_s = 0.120f;                // a sample older than this is LATE (was 60 ms; one 73 ms sample ended an M1 hold on 12.12)
    int   stale_ticks_to_fault = 3;          // STALE_TELEMETRY only after this many CONSECUTIVE late update() calls (a fresh one resets).
                                             // Counted per control tick, NOT per distinct sample: a frozen altimeter never delivers a new
                                             // sample and still faults after 3 late ticks (~175 ms sample age at 20 ms ticks).
    float max_sample_gap_s = 0.100f;         // 100 ms max gap between samples
    float max_vertical_speed_mps = 3.0f;
    float range_jump_slack_m = 0.03f;
};

struct AltitudeCommand {
    float throttle_pwm = 1000.0f;
    float height_m = 0.0f;
    float vertical_speed_mps = 0.0f;
    bool  limited = false;
    bool  ok = false;
    AltFault fault = AltFault::NONE;
};

class AltitudeHold {
public:
    AltitudeHold() { reset(); }

    void reset() {
        has_prev_ = false;
        time_s_ = 0.0f;
        now_s_ = 0.0f;
        height_m_ = 0.0f;
        has_pwm_ = false;
        pwm_ = 1000.0f;
        velocity_mps_ = 0.0f;
        integral_ = 0.0f;
        stale_ticks_ = 0;
        fault_ = AltFault::NONE;
        last_cmd_ = AltitudeCommand{};
    }

    static constexpr float kHoverPwmMin = 1120.0f;
    static constexpr float kHoverPwmMax = 1850.0f;

    bool configure_hover(float measured_hover_pwm,
                         float motor_idle_pwm = 1090.0f,
                         float gain_scale = 0.5f) {
        if (!std::isfinite(measured_hover_pwm) ||
            measured_hover_pwm < kHoverPwmMin || measured_hover_pwm > kHoverPwmMax) {
            return false;
        }
        const float gs = std::clamp(gain_scale, 0.2f, 1.0f);
        cfg_.hover_pwm = measured_hover_pwm;
        cfg_.max_pwm = std::min(1950.0f, measured_hover_pwm + 250.0f);
        cfg_.min_pwm = std::max(motor_idle_pwm, measured_hover_pwm - 150.0f);
        if (cfg_.min_pwm >= cfg_.hover_pwm) {
            cfg_.min_pwm = std::max(1050.0f, measured_hover_pwm - 50.0f);
        }
        cfg_.kp = cfg_.base_kp * gs;
        cfg_.kd = cfg_.base_kd * gs;
        cfg_.ki = cfg_.base_ki * gs;
        calibrated_ = true;
        return true;
    }

    void clear_calibration() {
        calibrated_ = false;
        cfg_.hover_pwm = 0.0f;
        reset();
    }

    void set_gain_scale(float gain_scale) {
        const float gs = std::clamp(gain_scale, 0.2f, 1.0f);
        cfg_.kp = cfg_.base_kp * gs;
        cfg_.kd = cfg_.base_kd * gs;
        cfg_.ki = cfg_.base_ki * gs;
    }

    /**
     * @brief Bumpless transfer synchronization on M1/M2 engagement.
     */
    void synchronize_output(float current_pwm) {
        if (calibrated_ && std::isfinite(current_pwm)) {
            pwm_ = std::clamp(current_pwm, cfg_.min_pwm, cfg_.max_pwm);
            has_pwm_ = true;
        }
    }

    AltitudeCommand update(const AltitudeSample& sample,
                           float now_s,
                           float target_height_m,
                           bool allow_hold = true,
                           bool integrate = true) {
        if (!calibrated_) {
            return reject(AltFault::NOT_CALIBRATED);
        }
        if (fault_ != AltFault::NONE) {
            return reject(fault_);
        }

        const bool finite = std::isfinite(sample.slant_range_m) &&
                            std::isfinite(sample.roll_rad) &&
                            std::isfinite(sample.pitch_rad) &&
                            std::isfinite(sample.timestamp_s) &&
                            std::isfinite(now_s) &&
                            std::isfinite(target_height_m);
        if (!finite || !sample.valid) {
            return reject(AltFault::INVALID_SAMPLE);
        }

        const float raw_age = now_s - sample.timestamp_s;
        // Clamp tiny negative skew (<= 5 ms) from cross-core timestamp capture to 0.0 s
        const float age = (raw_age < 0.0f && raw_age >= -0.005f) ? 0.0f : raw_age;
        if (sample.timestamp_s < 0.0f || age < 0.0f) {
            return reject(AltFault::STALE_TELEMETRY);   // a sample from the future / without a clock: not lateness, no tolerance
        }
        if (age > cfg_.max_age_s + 1e-4f) {
            // A LATE sample. Tolerated for (stale_ticks_to_fault - 1) consecutive ticks: the previous output is held, nothing else
            // advances (the sample is not used, the integrator does not move). Without a previous output there is nothing to hold.
            ++stale_ticks_;
            if (stale_ticks_ >= cfg_.stale_ticks_to_fault || !has_prev_ || !has_pwm_) {
                return reject(AltFault::STALE_TELEMETRY);
            }
            now_s_ = now_s;   // control time keeps advancing, so the next accepted update sees the real tick spacing (ctrl_gap)
            last_cmd_ = AltitudeCommand{pwm_, height_m_, velocity_mps_, true, true, AltFault::NONE};
            return last_cmd_;
        }
        stale_ticks_ = 0;
        if (sample.slant_range_m < cfg_.min_range_m || sample.slant_range_m > cfg_.max_range_m) {
            return reject(AltFault::OUT_OF_RANGE);
        }

        constexpr float kHalfPi = 1.57079632679f;
        const float cosine = std::cos(sample.roll_rad) * std::cos(sample.pitch_rad);
        if (cosine < cfg_.min_tilt_cosine ||
            std::abs(sample.roll_rad) >= kHalfPi ||
            std::abs(sample.pitch_rad) >= kHalfPi) {
            return reject(AltFault::EXCESSIVE_TILT);
        }

        // Single tilt compensation (matches simulation/altitude_control.py:131)
        const float height = (sample.slant_range_m + cfg_.emitter_below_center_m) * cosine;
        float dt = has_prev_ ? (sample.timestamp_s - time_s_) : 0.0f;
        const bool held = allow_hold && has_prev_ && (std::abs(dt) < 1e-6f);

        float velocity = 0.0f;
        if (has_prev_) {
            const float ctrl_gap = now_s - now_s_;
            if (dt < -1e-6f || (!held && dt <= 0.0f) || dt > cfg_.max_sample_gap_s ||
                ctrl_gap <= 0.0f || ctrl_gap > cfg_.max_sample_gap_s) {
                return reject(AltFault::NONMONOTONIC_GAP);
            }
            if (held) {
                velocity = velocity_mps_;
            } else {
                const float delta = height - height_m_;
                if (std::abs(delta) > cfg_.range_jump_slack_m + cfg_.max_vertical_speed_mps * dt) {
                    return reject(AltFault::ABRUPT_RANGE_JUMP);
                }
                const float alpha = -std::expm1(-dt / cfg_.velocity_filter_tau_s);
                velocity = velocity_mps_ + alpha * ((delta / dt) - velocity_mps_);
            }
        } else {
            velocity = 0.0f;  // No derivative kick on engagement
        }

        const float tgt_m = std::clamp(target_height_m, 0.15f, 1.20f);
        const float error = tgt_m - height;
        const float control_dt = has_prev_ ? (allow_hold ? (now_s - now_s_) : dt) : 0.0f;

        float next_integral = integral_;
        if (integrate) {
            next_integral = std::clamp(integral_ + error * control_dt,
                                       -cfg_.integral_limit, cfg_.integral_limit);
        }

        const float acc = cfg_.kp * error - cfg_.kd * velocity + cfg_.ki * next_integral;
        const float bounded_acc = std::clamp(acc, -cfg_.max_acceleration_mps2, cfg_.max_acceleration_mps2);

        const float ratio = std::max(0.05f, (1.0f + bounded_acc / cfg_.gravity_mps2) / cosine);
        const float pwm_raw = 1000.0f + (cfg_.hover_pwm - 1000.0f) * std::sqrt(ratio);
        float pwm = std::clamp(pwm_raw, cfg_.min_pwm, cfg_.max_pwm);

        if (has_pwm_ && has_prev_) {
            const float limit = cfg_.slew_pwm_per_s * (now_s - now_s_);
            pwm = std::clamp(pwm, pwm_ - limit, pwm_ + limit);
        }

        const bool limited = (acc != bounded_acc) || (std::abs(pwm - pwm_raw) > 1e-4f);
        const bool pushing_high = (error > 0.0f) && ((acc > bounded_acc) || (pwm_raw > pwm));
        const bool pushing_low  = (error < 0.0f) && ((acc < bounded_acc) || (pwm_raw < pwm));
        if (!(pushing_high || pushing_low)) {
            integral_ = next_integral;
        }

        has_prev_ = true;
        time_s_ = sample.timestamp_s;
        now_s_ = now_s;
        height_m_ = height;
        velocity_mps_ = velocity;
        pwm_ = pwm;
        has_pwm_ = true;

        last_cmd_ = AltitudeCommand{pwm, height, velocity, limited, true, AltFault::NONE};
        return last_cmd_;
    }

    bool calibrated() const { return calibrated_; }
    float hover_pwm() const { return cfg_.hover_pwm; }
    float min_pwm() const { return cfg_.min_pwm; }
    float max_pwm() const { return cfg_.max_pwm; }
    float last_pwm() const { return has_pwm_ ? pwm_ : cfg_.hover_pwm; }
    AltFault fault() const { return fault_; }
    int stale_ticks() const { return stale_ticks_; }
    const AltitudeConfig& config() const { return cfg_; }
    const AltitudeCommand& last_command() const { return last_cmd_; }

private:
    AltitudeCommand reject(AltFault f) {
        fault_ = f;
        AltitudeCommand cmd{};
        cmd.throttle_pwm = has_pwm_ ? pwm_ : cfg_.hover_pwm;
        cmd.height_m = height_m_;
        cmd.vertical_speed_mps = velocity_mps_;
        cmd.limited = true;
        cmd.ok = false;
        cmd.fault = f;
        last_cmd_ = cmd;
        return cmd;
    }

    AltitudeConfig cfg_{};
    bool calibrated_ = false;
    bool has_prev_ = false;
    bool has_pwm_ = false;
    float time_s_ = 0.0f;
    float now_s_ = 0.0f;
    float height_m_ = 0.0f;
    float velocity_mps_ = 0.0f;
    float integral_ = 0.0f;
    int stale_ticks_ = 0;
    float pwm_ = 1000.0f;
    AltFault fault_ = AltFault::NONE;
    AltitudeCommand last_cmd_{};
};

} // namespace control
} // namespace chong_fly
