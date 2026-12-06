#pragma once
/**
 * @file hover_estimator.hpp
 * @brief Hover-throttle estimate for the sender's `h` key: a STEADY window, not a running average.
 *
 * The estimate (the mean of the throttle command over the window) exists only after the conditions below have held
 * CONTINUOUSLY for `window_s`:
 *   - the caller says the context is right (armed, M3, no RC HOLD): it calls update() only then, reset() otherwise,
 *   - a valid altitude sample, height in [min_height_m, max_height_m], cos(tilt) >= min_cos_tilt,
 *   - |vz| < max_abs_vz_mps,
 *   - throttle >= min_thr_us and the spread (max - min) of the throttle over the whole run < max_thr_spread_us,
 *   - no control-loop gap longer than max_dt_s.
 * Anything that breaks a condition restarts the run (a throttle spread violation restarts it AT the violating tick:
 * conservative, it can delay an estimate but never accepts a bad window).
 *
 * `pwm()` is 0 while there is no valid estimate. Once a window has completed the estimate stays published for
 * `hold_s` after the conditions last held (so a keypress right after a gust still finds it); reset() clears it at once.
 * `hold_s` is OUR choice, not a measured value.
 *
 * Why it is strict: the previous estimator was an EMA over every M3 sample with |vz| < 0.10 m/s above 0.20 m, and on the
 * 06.12 tether flight it produced 1613 us from samples taken while descending / climbing (the craft climbed at 1564).
 * NOTE: a TAUT tether looks like a steady hover (vz ~ 0, flat throttle) while thrust exceeds weight: calibrate slack.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace chong_fly {
namespace control {

struct HoverEstimatorConfig {
    float window_s = 2.0f;
    float max_abs_vz_mps = 0.08f;
    float max_thr_spread_us = 20.0f;
    float min_height_m = 0.25f;
    float max_height_m = 1.0f;
    float min_cos_tilt = 0.85f;
    float min_thr_us = 1120.0f;
    float max_dt_s = 0.100f;
    float hold_s = 5.0f;
};

class HoverEstimator {
public:
    explicit HoverEstimator(const HoverEstimatorConfig& cfg = HoverEstimatorConfig{}) : cfg_(cfg) {}

    /** Forget everything: disarm, leaving M3, RC HOLD, KILL / link loss / tilt cut-offs. */
    void reset() {
        run_active_ = false;
        run_n_ = 0;
        run_s_ = 0.0f;
        run_sum_ = 0.0;
        have_est_ = false;
        est_pwm_ = 0;
        est_samples_ = 0;
        since_ok_s_ = 0.0f;
    }

    /** One call per control tick, only while armed in M3 outside RC HOLD. */
    void update(bool sample_valid, float height_m, float cos_tilt, float vz_mps, float thr_us, float dt_s) {
        const bool finite = std::isfinite(height_m) && std::isfinite(cos_tilt) && std::isfinite(vz_mps) &&
                            std::isfinite(thr_us) && std::isfinite(dt_s);
        const float dt = finite ? std::clamp(dt_s, 0.0f, 1.0f) : 0.02f;  // time that passed, for the hold timer
        const bool ok = finite && sample_valid && dt_s > 0.0f && dt_s <= cfg_.max_dt_s &&
                        height_m >= cfg_.min_height_m && height_m <= cfg_.max_height_m &&
                        cos_tilt >= cfg_.min_cos_tilt && std::fabs(vz_mps) < cfg_.max_abs_vz_mps &&
                        thr_us >= cfg_.min_thr_us;
        if (!ok) {
            run_active_ = false;
            age(dt);
            return;
        }
        if (!run_active_) {
            start_run(thr_us);
        } else {
            const float nlo = std::min(run_lo_, thr_us);
            const float nhi = std::max(run_hi_, thr_us);
            if (nhi - nlo >= cfg_.max_thr_spread_us) {
                start_run(thr_us);  // restart AT this tick
            } else {
                run_lo_ = nlo;
                run_hi_ = nhi;
                run_sum_ += thr_us;
                ++run_n_;
                run_s_ += dt;
            }
        }
        if (run_s_ >= cfg_.window_s) {
            have_est_ = true;
            since_ok_s_ = 0.0f;
            est_pwm_ = static_cast<uint16_t>(std::lround(run_sum_ / static_cast<double>(run_n_)));
            est_samples_ = static_cast<uint16_t>(std::min<uint32_t>(run_n_, 65535u));
        } else {
            age(dt);
        }
    }

    uint16_t pwm() const { return have_est_ ? est_pwm_ : 0u; }
    uint16_t samples() const { return have_est_ ? est_samples_ : 0u; }
    /** Seconds the current run has been steady (0 when there is no run), for diagnostics and tests. */
    float run_seconds() const { return run_active_ ? run_s_ : 0.0f; }
    const HoverEstimatorConfig& config() const { return cfg_; }

private:
    void start_run(float thr_us) {
        run_active_ = true;
        run_lo_ = run_hi_ = thr_us;
        run_sum_ = thr_us;
        run_n_ = 1;
        run_s_ = 0.0f;
    }

    void age(float dt) {
        if (!have_est_) return;
        since_ok_s_ += dt;
        if (since_ok_s_ > cfg_.hold_s) {
            have_est_ = false;
            est_pwm_ = 0;
            est_samples_ = 0;
        }
    }

    HoverEstimatorConfig cfg_;
    bool run_active_ = false;
    float run_lo_ = 0.0f, run_hi_ = 0.0f;
    double run_sum_ = 0.0;
    uint32_t run_n_ = 0;
    float run_s_ = 0.0f;
    bool have_est_ = false;
    uint16_t est_pwm_ = 0;
    uint16_t est_samples_ = 0;
    float since_ok_s_ = 0.0f;
};

}  // namespace control
}  // namespace chong_fly
