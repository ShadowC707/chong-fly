#pragma once
/**
 * @file sensor_filters.hpp
 * @brief Advanced signal processing and state-space Kalman filtering pipeline for Chong-Fly:
 *        1. VL53L0X   (1D Downward Laser Rangefinder / Altimeter) -> 2-State Altitude Kalman Filter [z, vz]
 *        2. VL53L5CX  (8x8 Forward Multi-Zone ToF Depth Matrix)    -> 64-Channel Adaptive Kalman + Dropout-Hold + Spatial Despeckle
 *        3. PMW3901   (2D Downward Optical Flow Sensor)            -> Adaptive SQUAL Kalman Filter [omega_x, omega_y]
 *        4. GL5528    (Ambient Light Photoresistor)                -> 50/100 Hz Rejection Filter + Schmitt Trigger
 *
 * Designed to be portable C++17 (runs on ESP32-S3, Raspberry Pi 4, or x86_64 host tests)
 * with zero dynamic memory allocation (no heap usage in the real-time loop).
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include "sensor_pins.hpp"

namespace chong_fly {
namespace filters {

constexpr float kPi = 3.14159265358979323846f;

/**
 * @brief Clamps a value to [lo, hi].
 */
inline float clampf(float x, float lo, float hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

// ─────────────────────────────────────────────────────────────────────────────
// 1. Core Signal Processing Primitives (PT1, Median & Kalman Filters)
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief 1st-order Low-Pass Filter (PT1 / Exponential Moving Average).
 * Matches Betaflight PT1Filter and simulation/avionics_filter.py.
 */
class PT1Filter {
public:
    explicit PT1Filter(float cutoff_hz = 10.0f)
        : cutoff_hz_(cutoff_hz), state_(0.0f), initialized_(false) {}

    void set_cutoff(float cutoff_hz) { cutoff_hz_ = cutoff_hz; }

    void reset(float initial_value = 0.0f) {
        state_ = initial_value;
        initialized_ = true;
    }

    float update(float x, float dt) {
        if (!std::isfinite(x)) {
            return state_;
        }
        if (!initialized_ || dt <= 0.0f || cutoff_hz_ <= 0.0f) {
            state_ = x;
            initialized_ = true;
            return state_;
        }
        const float rc = 1.0f / (2.0f * kPi * cutoff_hz_);
        const float alpha = dt / (dt + rc);
        state_ += alpha * (x - state_);
        return state_;
    }

    float value() const { return state_; }
    bool initialized() const { return initialized_; }

private:
    float cutoff_hz_;
    float state_;
    bool initialized_;
};

/**
 * @brief Sliding-window Median Filter of size N (3 or 5) to reject single-sample
 *        ToF spikes (e.g., 8190 mm laser dropouts) without phase smear.
 */
template <std::size_t N>
class MedianFilter {
    static_assert(N == 3 || N == 5, "MedianFilter supports window size 3 or 5");

public:
    MedianFilter() : count_(0), head_(0) { buf_.fill(0.0f); }

    void reset(float initial_value = 0.0f) {
        buf_.fill(initial_value);
        count_ = N;
        head_ = 0;
    }

    float update(float x) {
        buf_[head_] = x;
        head_ = (head_ + 1) % N;
        if (count_ < N) {
            ++count_;
        }
        std::array<float, N> sorted = buf_;
        std::sort(sorted.begin(), sorted.begin() + count_);
        return sorted[count_ / 2];
    }

private:
    std::array<float, N> buf_;
    std::size_t count_;
    std::size_t head_;
};

/**
 * @brief Discrete 1D Kalman Filter with dynamic measurement noise covariance.
 *
 * State:   x_k = x_{k-1} + w,      w ~ N(0, q)
 * Measure: z_k = x_k + v,          v ~ N(0, r)
 */
class KalmanFilter1D {
public:
    explicit KalmanFilter1D(float q = 0.005f, float r = 0.04f)
        : q_(q), r_(r), x_(0.0f), p_(1.0f), initialized_(false) {}

    void set_process_noise(float q) { q_ = q; }
    void set_measurement_noise(float r) { r_ = r; }

    void reset(float initial_x = 0.0f, float initial_p = 1.0f) {
        x_ = initial_x;
        p_ = initial_p;
        initialized_ = true;
    }

    /**
     * @brief Measurement update step with default measurement noise r_.
     */
    float update(float z) {
        return update(z, r_);
    }

    /**
     * @brief Measurement update step with dynamic measurement noise r_custom.
     */
    float update(float z, float r_custom) {
        if (!std::isfinite(z)) {
            return x_;
        }
        if (!initialized_) {
            x_ = z;
            p_ = r_custom;
            initialized_ = true;
            return x_;
        }
        // Prediction step (constant state model)
        p_ += q_;

        // Innovation & Kalman Gain
        const float s = p_ + r_custom;
        const float k = (s > 1e-9f) ? (p_ / s) : 0.0f;

        x_ += k * (z - x_);
        p_ = std::max(1e-7f, (1.0f - k) * p_);
        return x_;
    }

    /**
     * @brief Time propagation / prediction without measurement (during dropouts).
     */
    float predict() {
        if (initialized_) {
            p_ += q_;
        }
        return x_;
    }

    float value() const { return x_; }
    float variance() const { return p_; }
    bool initialized() const { return initialized_; }

private:
    float q_;
    float r_;
    float x_;
    float p_;
    bool initialized_;
};

/**
 * @brief 2-State Kalman Filter for Altitude (z) and Vertical Climb Rate (vz = dz/dt).
 *
 * State:   x = [z, vz]^T
 * Model:   z_{k}  = z_{k-1} + vz_{k-1} * dt + 0.5 * dt^2 * a
 *          vz_{k} = vz_{k-1} + dt * a,       where a ~ N(0, q_acc)
 * Measure: y = z_{meas} + v,                 where v ~ N(0, r_dist)
 *
 * Provides physically consistent, smooth vertical velocity without the noise
 * amplification of finite-difference derivatives (dz/dt).
 */
class AltitudeKalmanFilter {
public:
    struct Config {
        float q_acc = 1.5f;           // Process acceleration variance (m/s^2)^2 (drone vertical agility)
        float r_dist = 0.0004f;       // Measurement variance in m^2 (stddev = 20 mm)
        float velocity_decay = 0.96f; // Damping applied to vz during sensor dropouts
        float deadband_innov_m = 0.005f; // 5 mm soft deadband on Kalman innovation (absorbs sensor noise floor)
        float deadband_vz_mps = 0.030f;  // 3.0 cm/s velocity deadband (resting/hover displays steady 0.00 m/s)
    };

    AltitudeKalmanFilter() : AltitudeKalmanFilter(Config{}) {}

    explicit AltitudeKalmanFilter(const Config& cfg)
        : cfg_(cfg), z_(0.0f), vz_(0.0f), initialized_(false) {
        P_[0][0] = 0.01f; P_[0][1] = 0.0f;
        P_[1][0] = 0.0f;  P_[1][1] = 0.10f;
    }

    void reset(float initial_z = 0.0f, float initial_vz = 0.0f) {
        z_ = initial_z;
        vz_ = initial_vz;
        P_[0][0] = cfg_.r_dist; P_[0][1] = 0.0f;
        P_[1][0] = 0.0f;        P_[1][1] = 0.05f;
        initialized_ = true;
    }

    /**
     * @brief Predict step: advances state [z, vz] forward by dt.
     */
    void predict(float dt) {
        if (!initialized_) return;
        const float safe_dt = clampf(dt, 0.001f, 0.200f);

        // State prediction
        z_ += vz_ * safe_dt;

        // Process noise matrix Q
        const float dt2 = safe_dt * safe_dt;
        const float dt3 = dt2 * safe_dt;
        const float dt4 = dt2 * dt2;
        const float q00 = 0.25f * dt4 * cfg_.q_acc;
        const float q01 = 0.50f * dt3 * cfg_.q_acc;
        const float q11 = dt2 * cfg_.q_acc;

        // Covariance prediction: P_prior = F * P * F^T + Q
        const float p00 = P_[0][0];
        const float p01 = P_[0][1];
        const float p10 = P_[1][0];
        const float p11 = P_[1][1];

        P_[0][0] = p00 + safe_dt * (p01 + p10) + dt2 * p11 + q00;
        P_[0][1] = p01 + safe_dt * p11 + q01;
        P_[1][0] = P_[0][1];
        P_[1][1] = p11 + q11;
    }

    /**
     * @brief Update step with a valid distance measurement.
     *
     * @param z_meas Measured vertical distance in meters
     * @param dt     Time step in seconds
     */
    void update(float z_meas, float dt) {
        if (!std::isfinite(z_meas)) return;

        if (!initialized_) {
            reset(z_meas, 0.0f);
            return;
        }

        predict(dt);

        // Innovation y = z_meas - H*x_prior, H = [1, 0]
        float y = z_meas - z_;

        // Smooth quadratic deadband on innovation to absorb physical laser shot noise
        if (cfg_.deadband_innov_m > 0.0f && std::abs(y) < cfg_.deadband_innov_m) {
            const float ratio = std::abs(y) / cfg_.deadband_innov_m;
            y *= (ratio * ratio);
        }

        const float s = P_[0][0] + cfg_.r_dist;
        if (s <= 1e-9f) return;

        // Kalman gain K = P * H^T / S
        const float k0 = P_[0][0] / s;
        const float k1 = P_[1][0] / s;

        // State update
        z_ += k0 * y;
        vz_ += k1 * y;

        // Covariance update: P = (I - K*H) * P
        const float p00 = P_[0][0];
        const float p01 = P_[0][1];
        const float p11 = P_[1][1];

        P_[0][0] = std::max(1e-7f, (1.0f - k0) * p00);
        P_[0][1] = (1.0f - k0) * p01;
        P_[1][0] = P_[0][1];
        P_[1][1] = std::max(1e-7f, p11 - k1 * p01);
    }

    /**
     * @brief Called when measurement is unavailable/dropped: propagates state and damps vz.
     */
    void handle_dropout(float dt) {
        if (!initialized_) return;
        predict(dt);
        vz_ *= cfg_.velocity_decay;
    }

    float z() const { return z_; }
    float vz() const {
        return (std::abs(vz_) < cfg_.deadband_vz_mps) ? 0.0f : vz_;
    }
    float raw_vz() const { return vz_; }
    float variance_z() const { return P_[0][0]; }
    bool initialized() const { return initialized_; }

private:
    Config cfg_;
    float z_;
    float vz_;
    float P_[2][2];
    bool initialized_;
};

// ─────────────────────────────────────────────────────────────────────────────
// 2. VL53L0X Filter (Downward 1D Laser Altimeter with Kalman Filter)
// ─────────────────────────────────────────────────────────────────────────────

struct AltimeterOutput {
    float slant_range_m = 0.0f;    // Median-despiked slant range in meters BEFORE tilt cos (for AltitudeHold!)
    float distance_m = 0.0f;       // Filtered vertical clearance in meters [0.02, 2.0]
    float distance_norm = 0.0f;    // Normalized distance in [0.0, 1.0] (divisor = norm_max_range_m)
    float velocity_z_mps = 0.0f;   // Filtered vertical climb rate dz/dt (m/s)
    bool valid = false;            // True if sensor has recent valid measurement
};

class VL53L0XAltimeterFilter {
public:
    struct Config {
        float min_range_m = 0.02f;       // 2 cm minimum valid range
        float max_range_m = 2.00f;       // 2.0 m practical max range for VL53L0X
        float norm_max_range_m = 6.00f;  // Contract normalization divisor (configs/flight_config.py)
        float kalman_q_acc = 1.5f;       // Process acceleration variance (m/s^2)^2 (drone vertical agility)
        float kalman_r_dist = 0.0004f;   // Measurement variance in m^2 (20 mm stddev)
        float deadband_innov_m = 0.005f; // 5 mm innovation soft-deadband
        float deadband_vz_mps = 0.030f;  // 3.0 cm/s velocity deadband
        float deadband_out_m = 0.0035f;  // 3.5 mm output deadband to stop millimeter digit jitter on telemetry
        uint8_t max_dropout_frames = 6;  // Hold/propagate state for up to 6 frames on spike/drop
    };

    VL53L0XAltimeterFilter() : VL53L0XAltimeterFilter(Config{}) {}

    explicit VL53L0XAltimeterFilter(const Config& cfg)
        : cfg_(cfg),
          kalman_(AltitudeKalmanFilter::Config{cfg.kalman_q_acc, cfg.kalman_r_dist, 0.95f, cfg.deadband_innov_m, cfg.deadband_vz_mps}),
          dropout_count_(cfg.max_dropout_frames + 1) {}

    /**
     * @brief Explicitly handles a sensor dropout or polling timeout without a new measurement.
     */
    AltimeterOutput handle_dropout(float dt) {
        if (dropout_count_ <= cfg_.max_dropout_frames) {
            ++dropout_count_;
        }
        // Propagate forward using internal state and gently damp velocity
        kalman_.handle_dropout(dt);
        out_.distance_m = clampf(kalman_.z(), cfg_.min_range_m, cfg_.max_range_m);
        out_.valid = (dropout_count_ <= cfg_.max_dropout_frames) && kalman_.initialized();
        out_.velocity_z_mps = out_.valid ? kalman_.vz() : 0.0f;
        out_.distance_norm = clampf(out_.distance_m / cfg_.norm_max_range_m, 0.0f, 1.0f);
        return out_;
    }

    /**
     * @brief Updates the altimeter filter with a raw millimeter reading from VL53L0X.
     *
     * @param raw_mm        Raw distance in millimeters from sensor (e.g. 20..8190)
     * @param range_status  VL53L0X RangeStatus (0 = valid in Adafruit/ST API)
     * @param dt            Time step in seconds (e.g. 0.02f for 50 Hz)
     * @param roll_rad      Current drone roll angle in radians (for tilt compensation)
     * @param pitch_rad     Current drone pitch angle in radians (for tilt compensation)
     */
    AltimeterOutput update(uint16_t raw_mm,
                           uint8_t range_status,
                           float dt,
                           float roll_rad = 0.0f,
                           float pitch_rad = 0.0f) {
        const float raw_m = static_cast<float>(raw_mm) * 0.001f;
        const bool is_sample_valid =
            (range_status != 4 && range_status != 255) && // 4 = Phase Fail (out of range) in ST API
            (raw_mm < 8000) &&
            (raw_m >= cfg_.min_range_m) &&
            (raw_m <= cfg_.max_range_m);

        if (is_sample_valid) {
            dropout_count_ = 0;

            // 1. Reject single-sample hardware spikes via 5-tap median filter
            const float despiked_m = median_.update(raw_m);
            out_.slant_range_m = clampf(despiked_m, cfg_.min_range_m, cfg_.max_range_m);

            // 2. Compensate for drone roll/pitch tilt so slant range becomes true vertical height
            const float tilt_cos = std::max(0.25f, std::cos(roll_rad) * std::cos(pitch_rad));
            const float vertical_m = clampf(despiked_m * tilt_cos, cfg_.min_range_m, cfg_.max_range_m);

            // 3. Update 2-State Kalman Filter [z, vz]
            kalman_.update(vertical_m, dt);

            // Configurable output deadband to prevent flickering millimeter digits on telemetry
            float z_out = clampf(kalman_.z(), cfg_.min_range_m, cfg_.max_range_m);
            if (out_.valid && std::abs(z_out - out_.distance_m) < cfg_.deadband_out_m) {
                z_out = out_.distance_m;
            }
            out_.distance_m = z_out;
            out_.velocity_z_mps = kalman_.vz();
            out_.distance_norm = clampf(out_.distance_m / cfg_.norm_max_range_m, 0.0f, 1.0f);
            out_.valid = true;
            return out_;
        }
        return handle_dropout(dt);
    }

    const AltimeterOutput& output() const { return out_; }

private:
    Config cfg_;
    MedianFilter<5> median_;
    AltitudeKalmanFilter kalman_;
    uint8_t dropout_count_;
    AltimeterOutput out_;
};

// ─────────────────────────────────────────────────────────────────────────────
// 3. VL53L5CX V2 Filter (Forward 8x8 Multi-Zone Depth Matrix)
// ─────────────────────────────────────────────────────────────────────────────

struct ToFGridOutput {
    std::array<float, 64> depth_m{};     // Filtered distances in meters [0.02, 3.50]
    std::array<float, 64> depth_norm{};  // Normalized distances in [0.0, 1.0] (1.0 = clear 3.5m)
    std::array<bool, 64> zone_valid{};   // Per-zone validity flag
    uint8_t valid_zone_count = 0;        // Number of valid zones in current frame (0..64)
    bool valid = false;                  // True if frame has at least one valid measurement
};

class VL53L5CXGridFilter {
public:
    struct Config {
        float min_range_m = 0.06f;         // 6 cm minimum distance (rejects 0..5 cm lens reflection crosstalk!)
        float max_range_m = 3.50f;         // 3.5 m contract max range (configs/flight_config.py)
        float kalman_q = 0.0004f;          // Optimal process noise variance per zone (~0.3..0.5 m/s motion at 15 Hz)
        float kalman_r_status5 = 0.000625f;// Measurement noise variance for 100% confidence (25 mm quantum Poisson stddev)
        float kalman_r_status9 = 0.0025f;  // Measurement noise variance for 50% confidence (50 mm stddev)
        float dropout_decay_rate = 0.02f;  // Smooth relaxation rate toward max_range_m after hold expires
        uint8_t dropout_hold_frames = 15;  // Hold obstacle distance for 15 frames (~1000ms) before relaxing
        float spatial_spike_thresh_m = 0.60f; // Reject isolated 1-pixel hardware ghosts
    };

    VL53L5CXGridFilter() : VL53L5CXGridFilter(Config{}) {}

    explicit VL53L5CXGridFilter(const Config& cfg) : cfg_(cfg) {
        for (std::size_t i = 0; i < 64; ++i) {
            zone_kalman_[i].set_process_noise(cfg.kalman_q);
            zone_kalman_[i].set_measurement_noise(cfg.kalman_r_status5);
            zone_kalman_[i].reset(cfg.max_range_m, 0.01f);
            dropout_counters_[i] = cfg.dropout_hold_frames + 1;
            out_.depth_m[i] = cfg.max_range_m;
            out_.depth_norm[i] = 1.0f;
            out_.zone_valid[i] = false;
        }
    }

    /**
     * @brief Filters a raw 8x8 frame from the VL53L5CX sensor.
     *
     * @param raw_mm        Array of 64 raw distances in millimeters
     * @param target_status Array of 64 ST ULD target status codes
     * @param dt            Frame time delta in seconds (e.g. 0.066f at 15 Hz)
     */
    ToFGridOutput update(const int16_t raw_mm[64],
                         const uint8_t target_status[64],
                         float dt) {
        (void)dt;
        std::array<float, 64> temp_m{};
        uint8_t valid_count = 0;

        // Step 1: Status validation & Adaptive Kalman Filtering per zone
        for (std::size_t i = 0; i < 64; ++i) {
            const uint8_t st = target_status ? target_status[i] : 5;
            // In ST VL53L5CX ULD:
            // 5: 100% valid
            // 6: Wrap around check not performed / valid
            // 9: 50% valid
            // 10: Wrap around target valid
            // 11: Range valid, merged pulse
            // 12: Range valid, phase minimum clip (frequent with coverglass/lens)
            // 13: Range valid, low signal (frequent with low reflectance / far targets)
            // 4: Target consistency failed (usable with higher noise variance)
            const bool status_ok = (st == 5 || st == 9 || st == 6 || st == 10 ||
                                    st == 11 || st == 12 || st == 13 || st == 4);
            const float d_m = static_cast<float>(raw_mm[i]) * 0.001f;

            if (status_ok && raw_mm[i] > 0 && d_m >= cfg_.min_range_m && d_m <= cfg_.max_range_m) {
                ++valid_count;
                dropout_counters_[i] = 0;
                out_.zone_valid[i] = true;

                // Adjust Kalman measurement noise based on ST confidence metric
                float r = cfg_.kalman_r_status5;
                if (st == 9 || st == 6 || st == 10) {
                    r = cfg_.kalman_r_status9;
                } else if (st == 11 || st == 12 || st == 13) {
                    r = cfg_.kalman_r_status9 * 2.0f;
                } else if (st == 4) {
                    r = cfg_.kalman_r_status9 * 3.0f;
                }
                temp_m[i] = zone_kalman_[i].update(d_m, r);
            } else {
                // Handle dropouts: hold target distance before slowly relaxing to clear-sky
                if (dropout_counters_[i] < cfg_.dropout_hold_frames) {
                    ++dropout_counters_[i];
                    // Keep holding previous Kalman state without flying off to infinity
                    temp_m[i] = zone_kalman_[i].predict();
                    out_.zone_valid[i] = true;
                } else {
                    out_.zone_valid[i] = false;
                    const float prev = zone_kalman_[i].value();
                    const float relaxed = prev + cfg_.dropout_decay_rate * (cfg_.max_range_m - prev);
                    // Reset Kalman state cleanly to relaxed distance without corrupting covariance with fake updates
                    zone_kalman_[i].reset(relaxed, cfg_.kalman_r_status9);
                    temp_m[i] = relaxed;
                }
            }
        }

        // Step 2: 3x3 Spatial Despeckle with Foreground Target Preservation
        // An isolated 1-pixel spike is ONLY filtered if it is surrounded by a solid,
        // valid surface (e.g. wall where >=5 valid neighbors measured a real surface).
        // Crucially, real foreground obstacles (hands, obstacles) surrounded by clear sky
        // (where neighbors are invalid / empty air) MUST NEVER be pulled to 3.5m!
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                const int idx = r * 8 + c;
                float neighbor_sum = 0.0f;
                int valid_neighbor_cnt = 0;
                bool any_neighbor_close = false;

                for (int dr = -1; dr <= 1; ++dr) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        if (dr == 0 && dc == 0) continue;
                        const int nr = r + dr;
                        const int nc = c + dc;
                        if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
                            const int n_idx = nr * 8 + nc;
                            const float n_val = temp_m[n_idx];
                            if (out_.zone_valid[n_idx]) {
                                neighbor_sum += n_val;
                                ++valid_neighbor_cnt;
                                if (std::abs(n_val - temp_m[idx]) < cfg_.spatial_spike_thresh_m) {
                                    any_neighbor_close = true;
                                }
                            }
                        }
                    }
                }

                float val = temp_m[idx];
                // Only treat as isolated ghost spike if surrounded by >= 5 valid surface measurements
                // and none of them are close in distance
                if (valid_neighbor_cnt >= 5 && !any_neighbor_close) {
                    const float neighbor_mean = neighbor_sum / static_cast<float>(valid_neighbor_cnt);
                    if ((neighbor_mean - val) > cfg_.spatial_spike_thresh_m) {
                        val = neighbor_mean;
                    }
                }
                out_.depth_m[idx] = clampf(val, cfg_.min_range_m, cfg_.max_range_m);
                out_.depth_norm[idx] = clampf(out_.depth_m[idx] / cfg_.max_range_m, 0.0f, 1.0f);
            }
        }

        out_.valid_zone_count = valid_count;
        out_.valid = (valid_count > 0);
        return out_;
    }

    const ToFGridOutput& output() const { return out_; }

private:
    Config cfg_;
    std::array<KalmanFilter1D, 64> zone_kalman_;
    std::array<uint8_t, 64> dropout_counters_{};
    ToFGridOutput out_;
};

// ─────────────────────────────────────────────────────────────────────────────
// 4. PMW3901 Filter (2D Downward Optical Flow with Adaptive Kalman Filter)
// ─────────────────────────────────────────────────────────────────────────────

struct OpticalFlowOutput {
    float flow_x_norm = 0.0f;      // Normalized FlowX in [-1.0, 1.0] (for Chong-Fly policy)
    float flow_y_norm = 0.0f;      // Normalized FlowY in [-1.0, 1.0] (for Chong-Fly policy)
    float flow_x_rads = 0.0f;      // Filtered angular flow rate X (rad/s)
    float flow_y_rads = 0.0f;      // Filtered angular flow rate Y (rad/s)
    float velocity_x_mps = 0.0f;   // Estimated ground velocity X (m/s) when scaled by altitude
    float velocity_y_mps = 0.0f;   // Estimated ground velocity Y (m/s) when scaled by altitude
    uint8_t surface_quality = 0;   // Smoothed SQUAL (0..255) for calm, stable UI display
    uint8_t raw_squal = 0;         // Instantaneous raw SQUAL (0..255) for fast safety gating
    bool valid = false;            // True if surface quality and lighting are sufficient
};

class PMW3901OpticalFlowFilter {
public:
    struct Config {
        float rad_per_pixel = 0.0021f;    // ~42 deg FOV over ~35x35 effective pixels
        float max_flow_rate_rads = 4.0f;  // Matches SENSORS.flow_max_rate_rads in flight_config.py
        float kalman_q = 0.001f;          // Tuned process noise variance
        float kalman_r_base = 0.12f;      // Base measurement noise variance at maximum SQUAL
        uint8_t min_squal = 25;           // Minimum surface quality threshold to trust reading
        float squal_cutoff_hz = 3.5f;     // Cutoff for smooth SQUAL display (suppresses 100 Hz room light jitter)
        int16_t max_raw_delta = 120;      // Spike clamp for single-step delta counts
        int16_t deadband_counts = 3;      // Reject +-3 count CMOS thermal jitter when stationary
        float deadband_innov_rads = 0.20f;// 0.20 rad/s soft innovation deadband (absorbs 100 Hz room light flicker)
        float deadband_norm = 0.025f;     // Deadband on normalized flow in [-1, 1] for dead-quiet resting state
        float min_altitude_m = 0.06f;     // Minimum operating altitude (focal floor ~6..8 cm) per flight_config.py
        bool lockout_below_min_alt = true;// Lock out flow when resting on ground/bench below focal distance
        bool lockout_on_low_light = false;// If true, forces flow invalid when GL5528 flags low light
    };

    PMW3901OpticalFlowFilter() : PMW3901OpticalFlowFilter(Config{}) {}

    explicit PMW3901OpticalFlowFilter(const Config& cfg)
        : cfg_(cfg),
          squal_filter_(cfg.squal_cutoff_hz),
          kalman_x_(cfg.kalman_q, cfg.kalman_r_base),
          kalman_y_(cfg.kalman_q, cfg.kalman_r_base) {}

    /**
     * @brief Updates the optical flow filter.
     *
     * @param delta_x       Raw accumulated pixel count X from PMW3901 since last read
     * @param delta_y       Raw accumulated pixel count Y from PMW3901 since last read
     * @param squal         Surface quality metric from PMW3901 register 0x07 (0..255)
     * @param dt            Time delta since last read in seconds
     * @param altitude_m    Current filtered altitude in meters (from VL53L0X)
     * @param is_low_light  True if GL5528 photoresistor indicates insufficient ambient light
     * @param gyro_p_rads   Optional body roll rate p (rad/s) for gyro derotation
     * @param gyro_q_rads   Optional body pitch rate q (rad/s) for gyro derotation
     */
    OpticalFlowOutput update(int16_t delta_x,
                             int16_t delta_y,
                             uint8_t squal,
                             float dt,
                             float altitude_m = 1.0f,
                             bool is_low_light = false,
                             float gyro_p_rads = 0.0f,
                             float gyro_q_rads = 0.0f) {
        out_.raw_squal = squal;
        const float smooth_sq = squal_filter_.update(static_cast<float>(squal), dt);
        out_.surface_quality = static_cast<uint8_t>(clampf(std::round(smooth_sq), 0.0f, 255.0f));

        const bool light_ok = (!cfg_.lockout_on_low_light) || (!is_low_light);
        const bool alt_ok = (!cfg_.lockout_below_min_alt) || (altitude_m >= cfg_.min_altitude_m);
        const bool quality_ok = (squal >= cfg_.min_squal) && light_ok && alt_ok && (dt > 1e-4f);
        if (!quality_ok) {
            // Smoothly decay flow toward zero when over featureless surface or in darkness
            out_.flow_x_rads = kalman_x_.update(0.0f, 0.50f);
            out_.flow_y_rads = kalman_y_.update(0.0f, 0.50f);
            out_.flow_x_norm = clampf(out_.flow_x_rads / cfg_.max_flow_rate_rads, -1.0f, 1.0f);
            out_.flow_y_norm = clampf(out_.flow_y_rads / cfg_.max_flow_rate_rads, -1.0f, 1.0f);
            out_.velocity_x_mps = 0.0f;
            out_.velocity_y_mps = 0.0f;
            out_.valid = false;
            return out_;
        }

        // 1. Clamp hardware spike counts and apply deadband for stationary resting jitter
        int16_t raw_dx = delta_x;
        int16_t raw_dy = delta_y;
        if (std::abs(raw_dx) <= cfg_.deadband_counts) raw_dx = 0;
        if (std::abs(raw_dy) <= cfg_.deadband_counts) raw_dy = 0;

        const float dx = clampf(static_cast<float>(raw_dx),
                                -static_cast<float>(cfg_.max_raw_delta),
                                 static_cast<float>(cfg_.max_raw_delta));
        const float dy = clampf(static_cast<float>(raw_dy),
                                -static_cast<float>(cfg_.max_raw_delta),
                                 static_cast<float>(cfg_.max_raw_delta));

        // 2. Convert counts to angular rates (rad/s) and apply gyro derotation
        const float raw_rate_x = (dx * cfg_.rad_per_pixel) / dt + gyro_q_rads;
        const float raw_rate_y = (dy * cfg_.rad_per_pixel) / dt - gyro_p_rads;

        // 3. Adaptive Kalman Filter: measurement noise scales inversely with surface quality (SQUAL)
        const float squal_factor = clampf(static_cast<float>(255 - squal) / 100.0f, 0.5f, 5.0f);
        const float r_adaptive = cfg_.kalman_r_base * squal_factor;

        // Soft quadratic innovation deadband to absorb 100 Hz artificial lighting flicker and thermal CMOS shimmer
        float target_x = raw_rate_x;
        float innov_x = raw_rate_x - kalman_x_.value();
        if (cfg_.deadband_innov_rads > 0.0f && std::abs(innov_x) < cfg_.deadband_innov_rads) {
            const float ratio = std::abs(innov_x) / cfg_.deadband_innov_rads;
            target_x = kalman_x_.value() + innov_x * (ratio * ratio);
        }

        float target_y = raw_rate_y;
        float innov_y = raw_rate_y - kalman_y_.value();
        if (cfg_.deadband_innov_rads > 0.0f && std::abs(innov_y) < cfg_.deadband_innov_rads) {
            const float ratio = std::abs(innov_y) / cfg_.deadband_innov_rads;
            target_y = kalman_y_.value() + innov_y * (ratio * ratio);
        }

        out_.flow_x_rads = kalman_x_.update(target_x, r_adaptive);
        out_.flow_y_rads = kalman_y_.update(target_y, r_adaptive);

        // 4. Normalize to [-1.0, 1.0] and apply deadband for steady hover/rest
        float fx_norm = out_.flow_x_rads / cfg_.max_flow_rate_rads;
        float fy_norm = out_.flow_y_rads / cfg_.max_flow_rate_rads;
        if (std::abs(fx_norm) < cfg_.deadband_norm) fx_norm = 0.0f;
        if (std::abs(fy_norm) < cfg_.deadband_norm) fy_norm = 0.0f;
        out_.flow_x_norm = clampf(fx_norm, -1.0f, 1.0f);
        out_.flow_y_norm = clampf(fy_norm, -1.0f, 1.0f);

        const float h_safe = clampf(altitude_m, 0.08f, 3.50f);
        out_.velocity_x_mps = (out_.flow_x_norm == 0.0f) ? 0.0f : out_.flow_x_rads * h_safe;
        out_.velocity_y_mps = (out_.flow_y_norm == 0.0f) ? 0.0f : out_.flow_y_rads * h_safe;
        out_.valid = true;
        return out_;
    }

    const OpticalFlowOutput& output() const { return out_; }

private:
    Config cfg_;
    PT1Filter squal_filter_;
    KalmanFilter1D kalman_x_;
    KalmanFilter1D kalman_y_;
    OpticalFlowOutput out_;
};

// ─────────────────────────────────────────────────────────────────────────────
// 5. GL5528 Filter (Ambient Light Photoresistor)
// ─────────────────────────────────────────────────────────────────────────────

struct LightSensorOutput {
    float light_norm = 0.0f;       // Normalized brightness in [0.0, 1.0] (0 = dark, 1 = bright)
    float voltage_mv = 0.0f;       // Filtered divider voltage in mV
    bool is_low_light = false;     // Hysteresis warning flag for optical flow supervision
};

class GL5528LightFilter {
public:
    struct Config {
        float lpf_hz = 2.0f;             // Strong smoothing (rejects 50/100 Hz room lamp flicker)
        uint16_t adc_dark_raw = 50;      // With GPIO2=3.3V & internal 45k pull-down on GPIO1: dark -> low ADC
        uint16_t adc_bright_raw = 3200;  // Bright light -> low LDR resistance -> high ADC
        float low_light_enter = 0.08f;   // Enter low-light warning below 8% brightness
        float low_light_exit = 0.14f;    // Exit low-light warning above 14% brightness (Schmitt trigger)
    };

    GL5528LightFilter() : GL5528LightFilter(Config{}) {}

    explicit GL5528LightFilter(const Config& cfg)
        : cfg_(cfg), lpf_(cfg.lpf_hz) {}

    /**
     * @brief Updates the photoresistor filter from a 12-bit ADC reading (0..4095).
     */
    LightSensorOutput update(uint16_t adc_raw, float dt) {
        const float despiked = median_.update(static_cast<float>(adc_raw));
        const float filtered_raw = lpf_.update(despiked, dt);

        // Convert raw reading into [0.0, 1.0] brightness (supports both normal and inverted dividers)
        const float span = static_cast<float>(cfg_.adc_bright_raw) - static_cast<float>(cfg_.adc_dark_raw);
        float norm = 0.5f;
        if (std::abs(span) > 1.0f) {
            norm = (filtered_raw - static_cast<float>(cfg_.adc_dark_raw)) / span;
        }
        out_.light_norm = clampf(norm, 0.0f, 1.0f);
        out_.voltage_mv = (filtered_raw / 4095.0f) * 3100.0f;

        // Schmitt trigger hysteresis for low-light flag
        if (!out_.is_low_light && out_.light_norm < cfg_.low_light_enter) {
            out_.is_low_light = true;
        } else if (out_.is_low_light && out_.light_norm > cfg_.low_light_exit) {
            out_.is_low_light = false;
        }
        return out_;
    }

    const LightSensorOutput& output() const { return out_; }

private:
    Config cfg_;
    MedianFilter<3> median_;
    PT1Filter lpf_;
    LightSensorOutput out_;
};

// ─────────────────────────────────────────────────────────────────────────────
// 6. Unified Sensor Hub Frame & Coordinator (Team API)
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief Clean, filtered sensory observation frame ready for downstream consumers
 *        (Raspberry Pi 4 connectome policy, Betaflight MSP bridge, telemetry).
 */
struct CleanSensorFrame {
    uint32_t timestamp_ms = 0;
    AltimeterOutput altimeter;
    ToFGridOutput tof_grid;
    OpticalFlowOutput optical_flow;
    LightSensorOutput light;

    /**
     * @brief Exports the 67-D observation vector expected by Chong-Fly:
     *        [FlowX, FlowY, LaserAltNorm, ToF_00 ... ToF_63]
     */
    void to_chong_fly_67d(float out_vec[67]) const {
        out_vec[0] = optical_flow.flow_x_norm;
        out_vec[1] = optical_flow.flow_y_norm;
        out_vec[2] = altimeter.distance_norm;
        for (std::size_t i = 0; i < 64; ++i) {
            out_vec[3 + i] = tof_grid.depth_norm[i];
        }
    }

    /**
     * @brief Exports the legacy 66-D observation vector:
     *        [FlowX, FlowY, ToF_00 ... ToF_63]
     */
    void to_chong_fly_66d(float out_vec[66]) const {
        out_vec[0] = optical_flow.flow_x_norm;
        out_vec[1] = optical_flow.flow_y_norm;
        for (std::size_t i = 0; i < 64; ++i) {
            out_vec[2 + i] = tof_grid.depth_norm[i];
        }
    }
};

class SensorHubFilter {
public:
    SensorHubFilter() : SensorHubFilter(pins::kDefaultHardwareConfig) {}

    explicit SensorHubFilter(const pins::HardwareConfig& hw)
        : alt_filter_(VL53L0XAltimeterFilter::Config{
              0.02f, 2.00f, 6.00f,
              hw.vl53l0x.kalman_q_acc,
              hw.vl53l0x.kalman_r_dist,
              hw.vl53l0x.deadband_innov_m,
              hw.vl53l0x.deadband_vz_mps,
              hw.vl53l0x.deadband_out_m,
              6}),
          grid_filter_(VL53L5CXGridFilter::Config{
              hw.vl53l5cx.min_range_m,
              3.50f,
              0.0004f,
              0.000625f,
              0.0025f,
              hw.vl53l5cx.dropout_decay_rate,
              hw.vl53l5cx.dropout_hold_frames,
              0.60f}),
          flow_filter_(PMW3901OpticalFlowFilter::Config{
              0.0021f,
              4.0f,
              hw.pmw3901.kalman_q,
              hw.pmw3901.kalman_r_base,
              hw.pmw3901.min_squal,
              hw.pmw3901.squal_cutoff_hz,
              120,
              hw.pmw3901.deadband_counts,
              hw.pmw3901.deadband_innov_rads,
              hw.pmw3901.deadband_norm,
              hw.pmw3901.min_altitude_m,
              hw.pmw3901.lockout_below_min_alt,
              false}),
          light_filter_() {
        frame_.tof_grid = grid_filter_.output();
    }

    void update_light(uint16_t adc_raw, float dt) {
        frame_.light = light_filter_.update(adc_raw, dt);
    }

    void update_altimeter(uint16_t raw_mm, uint8_t status, float dt,
                          float roll_rad = 0.0f, float pitch_rad = 0.0f) {
        frame_.altimeter = alt_filter_.update(raw_mm, status, dt, roll_rad, pitch_rad);
    }

    void handle_altimeter_dropout(float dt) {
        frame_.altimeter = alt_filter_.handle_dropout(dt);
    }

    void update_optical_flow(int16_t dx, int16_t dy, uint8_t squal, float dt,
                             float gyro_p_rads = 0.0f, float gyro_q_rads = 0.0f) {
        const float alt_m = frame_.altimeter.valid ? frame_.altimeter.distance_m : 1.0f;
        frame_.optical_flow = flow_filter_.update(
            dx, dy, squal, dt, alt_m, frame_.light.is_low_light, gyro_p_rads, gyro_q_rads);
    }

    void update_tof_grid(const int16_t raw_mm[64], const uint8_t status[64], float dt) {
        frame_.tof_grid = grid_filter_.update(raw_mm, status, dt);
    }

    void set_timestamp_ms(uint32_t ts_ms) { frame_.timestamp_ms = ts_ms; }

    const CleanSensorFrame& frame() const { return frame_; }

private:
    VL53L0XAltimeterFilter alt_filter_;
    VL53L5CXGridFilter grid_filter_;
    PMW3901OpticalFlowFilter flow_filter_;
    GL5528LightFilter light_filter_;
    CleanSensorFrame frame_;
};

} // namespace filters
} // namespace chong_fly
