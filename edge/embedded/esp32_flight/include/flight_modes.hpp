#pragma once
/**
 * @file flight_modes.hpp
 * @brief M0-M5 Flight Mode State Machine, Safety Interlocks, Optical Flow Drift Damping, Auto Take-off (TAKEOFF),
 *        Altimeter Failure 1s Hold -> Bumpless M3 Fallback, Live M3 Hover Estimator and the
 *        two-stage RC failsafe (STAGE1 RC HOLD -> STAGE2 DISARM).
 */

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "altitude_hold.hpp"
#include "flight_pins.hpp"
#include "flight_protocol.hpp"
#include "hover_estimator.hpp"
#include "sensor_filters.hpp"

namespace chong_fly {
namespace control {

using protocol::FlightMode;
using protocol::ModeReason;

/// Two-stage RC failsafe state; thresholds are config::FlightHardwareConfig::rc_hold_gap_ms / rc_disarm_gap_ms.
enum class RcLinkStage : uint8_t {
    OK     = 0,  // silence <= rc_hold_gap_ms: normal flight
    HOLD   = 1,  // STAGE1: rc_hold_gap_ms < silence <= rc_disarm_gap_ms
    DISARM = 2,  // STAGE2: silence > rc_disarm_gap_ms (or no RC packet ever received)
};

struct PilotInput {
    uint16_t raw_ch[8] = {1500, 1500, 1000, 1500, 1000, 1900, 1000, 1000}; // AETR1234
    FlightMode req_mode = FlightMode::M0_SENSORS;
    uint8_t flags = 0;            // protocol::kRcFlag*
    uint16_t hover_cal_pwm = 0;
    int16_t target_alt_mm = 500;
    // Time since the last valid RC packet, ms. The default means "no link" (-> STAGE2 DISARM), so a
    // forgotten assignment fails safe. main.cpp passes safe_age_u32(now, last_rx), or 0xFFFFFFFF before
    // the first packet.
    uint32_t rc_silence_ms = 0xFFFFFFFFu;
};

struct AutoLeaseInput {
    uint32_t sensor_seq_echo = 0;
    uint32_t received_us = 0;
    uint16_t ttl_ms = 0;
    uint16_t trpy_pwm[4] = {1000, 1500, 1500, 1500};
    bool valid = false;
};

struct AttitudeFeedback {
    float roll_deg = 0.0f;
    float pitch_deg = 0.0f;
    bool fresh = false;
};

struct ModeStepOutput {
    uint16_t crsf_ch[8] = {1500, 1500, 1000, 1500, 1000, 1900, 1000, 1000};
    FlightMode active_mode = FlightMode::M0_SENSORS;
    FlightMode prev_mode = FlightMode::M0_SENSORS;
    ModeReason reason = ModeReason::BOOT;
    bool armed = false;
    bool kill_latched = false;
    bool alt_fail_hold = false;
    bool alt_fail_manual_latch = false;
    RcLinkStage rc_stage = RcLinkStage::DISARM;
    bool rc_hold = false;  // ARMED and held by STAGE1 (telemetry kStatusRcHold)
    bool takeoff = false;  // auto take-off ramp in progress (telemetry kStatusTakeoff); the active mode stays M3 meanwhile
    bool autocal = false;  // ... and it is a hover calibration (telemetry kStatusAutoCal, together with kStatusTakeoff)
    int16_t target_height_mm = 500;
    int16_t computed_height_mm = 0;
    uint16_t hover_est_pwm = 0;
    uint16_t hover_est_samples = 0;
    bool hover_from_nvs = false;
    uint16_t nvs_hover_pwm = 0;
};

class FlightModeManager {
public:
    explicit FlightModeManager(const config::FlightHardwareConfig& hw = config::kDefaultFlightConfig)
        : hw_(hw), flow_ax_lpf_(5.0f), flow_ay_lpf_(5.0f) {}

    bool load_nvs_hover_pwm(uint16_t saved_pwm, float gain_scale = 0.5f) {
        if (alt_hold_.configure_hover(static_cast<float>(saved_pwm), hw_.bf_motor_idle_pwm, gain_scale)) {
            hover_from_nvs_ = true;
            persist_hover_pwm_ = saved_pwm;
            return true;
        }
        return false;
    }

    bool hover_from_nvs() const { return alt_hold_.calibrated() && hover_from_nvs_; }

    RcLinkStage rc_link_stage(uint32_t silence_ms) const {
        if (silence_ms > hw_.rc_disarm_gap_ms) return RcLinkStage::DISARM;
        if (silence_ms > hw_.rc_hold_gap_ms) return RcLinkStage::HOLD;
        return RcLinkStage::OK;
    }

    /**
     * @brief Inverts Betaflight 2025.12 ACTUAL roll/pitch curve (70/670, angle_limit=25)
     *        so desired physical tilt in degrees maps accurately to stick PWM.
     *        See `simulation/sitl_rc_units.py:25`.
     */
    static uint16_t desired_tilt_deg_to_pwm(float desired_deg, float bf_angle_limit_deg = 25.0f) {
        const float clamped_deg = std::clamp(desired_deg, -bf_angle_limit_deg, bf_angle_limit_deg);
        const float mag = std::abs(clamped_deg) / bf_angle_limit_deg * 670.0f;
        // Solve 600*u^2 + 70*u = mag -> u = 2*mag / (70 + sqrt(70^2 + 2400*mag))
        const float u = (mag <= 1e-5f) ? 0.0f
                                       : (2.0f * mag) / (70.0f + std::sqrt(4900.0f + 2400.0f * mag));
        const float signed_u = std::copysign(std::clamp(u, 0.0f, 1.0f), clamped_deg);
        return static_cast<uint16_t>(std::lround(1500.0f + 500.0f * signed_u));
    }

    static float apply_expo(float u, float expo) {
        const float x = std::clamp(u, -1.0f, 1.0f);
        return x * (1.0f - expo) + (x * x * x) * expo;
    }

    static int mode_restrictiveness_rank(FlightMode m) {
        switch (m) {
            case FlightMode::M0_SENSORS:   return 0;
            case FlightMode::M1_HOVER:     return 1;
            case FlightMode::M2_CALM:      return 2;
            case FlightMode::M3_NORMAL:    return 3;
            case FlightMode::M5_AUTO:      return 3;
            case FlightMode::M4_UNLIMITED: return 4;
        }
        return 3;
    }

    ModeStepOutput step(const PilotInput& in,
                        const AutoLeaseInput& auto_in,
                        const AttitudeFeedback& att,
                        const AltitudeSample& alt_sample,
                        const filters::OpticalFlowOutput& flow,
                        float alt_kalman_vz_mps,
                        float now_s,
                        float dt_s,
                        uint32_t latest_telem_seq) {
        const uint32_t derived_now_us = static_cast<uint32_t>(
            std::llround(std::max(0.0, static_cast<double>(now_s)) * 1e6));
        return step(in, auto_in, att, alt_sample, flow, alt_kalman_vz_mps,
                    now_s, dt_s, latest_telem_seq, derived_now_us);
    }

    ModeStepOutput step(const PilotInput& in,
                        const AutoLeaseInput& auto_in,
                        const AttitudeFeedback& att,
                        const AltitudeSample& alt_sample,
                        const filters::OpticalFlowOutput& flow,
                        float alt_kalman_vz_mps,
                        float now_s,
                        float dt_s,
                        uint32_t latest_telem_seq,
                        uint32_t now_us) {
        const float safe_dt = std::clamp(dt_s, 0.005f, 0.100f);

        // 0. Altimeter height (the same formula M3 / AltitudeHold use) for the take-off logic, and the request edges: a take-off
        //    starts on the RISING edge of kRcFlagTakeoff or of req_mode == M1 (a held flag / request never re-triggers it).
        const float alt_cos = std::cos(alt_sample.roll_rad) * std::cos(alt_sample.pitch_rad);
        const float alt_h_m = (alt_sample.slant_range_m + 0.018f) * alt_cos;
        const bool alt_h_ok = alt_sample.valid && std::isfinite(alt_h_m) && alt_h_m > 0.0f;
        const bool on_ground = alt_h_ok && alt_h_m < hw_.takeoff_ground_m;
        const bool takeoff_flag_now = (in.flags & protocol::kRcFlagTakeoff) != 0;
        const bool takeoff_flag_edge = takeoff_flag_now && !prev_takeoff_flag_;
        const bool req_m1_edge = in.req_mode == FlightMode::M1_HOVER && prev_req_mode_ != FlightMode::M1_HOVER;
        const bool cal_flag_now = (in.flags & protocol::kRcFlagAutoCal) != 0;
        const bool cal_flag_edge = cal_flag_now && !prev_cal_flag_;
        prev_takeoff_flag_ = takeoff_flag_now;
        prev_cal_flag_ = cal_flag_now;
        prev_req_mode_ = in.req_mode;

        // 1. Process explicit hover PWM calibration (SET / CLEAR) & gain scale updates.
        //    Calibration is LOCKED while armed in any mode except M3_NORMAL (i.e. M1/M2/M4/M5):
        //    SET_HOVER and CLEAR_HOVER are ignored there (the sender shows "h ignored in Mx").
        //    Allowed: disarmed in any mode, or armed in M3. The state used here is from the
        //    PREVIOUS tick (this block runs before the ARM state machine), so the very frame that
        //    disarms / leaves M3 is still treated as locked/unlocked by the old state.
        const float gain_scale = (in.flags & protocol::kRcFlagAltGain1x) ? 1.0f : 0.5f;
        const bool cal_locked = armed_ && (active_mode_ != FlightMode::M3_NORMAL || takeoff_active_);
        const bool cal_cmd_clear = (in.flags & protocol::kRcFlagClearHoverPwm) ||
                                   ((in.flags & protocol::kRcFlagSetHoverPwm) && in.hover_cal_pwm == 0u);
        const bool cal_cmd_set = !cal_cmd_clear && (in.flags & protocol::kRcFlagSetHoverPwm);
        if (cal_cmd_clear && !cal_locked) {
            alt_hold_.clear_calibration();
            hover_from_nvs_ = false;
            persist_hover_pwm_ = 0;
        } else if (cal_cmd_set && !cal_locked) {
            if (alt_hold_.configure_hover(static_cast<float>(in.hover_cal_pwm),
                                          hw_.bf_motor_idle_pwm, gain_scale)) {
                hover_from_nvs_ = false;  // Explicitly set from sender
                persist_hover_pwm_ = in.hover_cal_pwm;  // only an explicit SET reaches NVS (a take-off seed never does)
            }
        } else if (alt_hold_.calibrated()) {
            alt_hold_.set_gain_scale(gain_scale);  // also runs when a SET/CLEAR was ignored (locked)
        }

        // 2. Immediate safety cutoffs: KILL, STAGE2 link loss (RC silent > rc_disarm_gap_ms), >60 deg tilt.
        //    KILL and tilt are instant in EVERY stage. STAGE1 (rc_hold_gap_ms < silence <= rc_disarm_gap_ms)
        //    is not a cutoff: it keeps the craft armed and holds it (see `rc_hold` below).
        const RcLinkStage stage = rc_link_stage(in.rc_silence_ms);
        rc_stage_ = stage;
        const bool rc_hold = (stage == RcLinkStage::HOLD);
        if (in.flags & protocol::kRcFlagKill) {
            kill_latched_ = true;
            force_disarm(ModeReason::KILL_SWITCH);
            return build_disarmed_output();
        }
        if (kill_latched_) {
            // Clear kill only when link is OK, kill bit cleared, disarmed request, and throttle min
            if (stage == RcLinkStage::OK && in.raw_ch[4] < 1300 && in.raw_ch[2] < 1050) {
                kill_latched_ = false;
                reason_ = ModeReason::USER_REQ;
            } else {
                return build_disarmed_output();
            }
        }
        if (stage == RcLinkStage::DISARM) {
            force_disarm(ModeReason::LINK_LOSS_DISARM);  // STAGE2: plain DISARM, kill_latched is NOT set
            return build_disarmed_output();
        }
        if (armed_ && att.fresh && (std::abs(att.roll_deg) > 60.0f || std::abs(att.pitch_deg) > 60.0f)) {
            kill_latched_ = true;  // Require explicit reset after >60 deg crash/tumble
            force_disarm(ModeReason::TILT_OVER_60_DISARM);
            return build_disarmed_output();
        }
        if (!rc_hold && rc_hold_active_) {
            // Link is back from STAGE1: M3 resumes from the slid-down throttle through its normal slew,
            // M1/M2/M5 through AltitudeHold's own slew; M4 (plain pass-through) needs an explicit ramp.
            rc_hold_active_ = false;
            if (armed_ && active_mode_ == FlightMode::M4_UNLIMITED) m4_resume_slew_ = true;
        }

        // 3. Stick deflection check (for mode transitions & M5 AUTO pilot override)
        const bool sticks_centered = (std::abs(static_cast<int>(in.raw_ch[0]) - 1500) <= 45) &&
                                     (std::abs(static_cast<int>(in.raw_ch[1]) - 1500) <= 45) &&
                                     (std::abs(static_cast<int>(in.raw_ch[3]) - 1500) <= 45);

        // 3b. Auto take-off: start / abort / ramp / hand-off to AltitudeHold (M1). Runs before the mode transitions (step 4),
        //     which it blocks while a take-off is in progress.
        takeoff_update(in, att, alt_sample, rc_hold, sticks_centered, alt_h_ok, alt_h_m, on_ground,
                       takeoff_flag_edge, cal_flag_edge, req_m1_edge, gain_scale, safe_dt);

        // Pilot stick override in M5 AUTO -> immediate handover to M2 CALM (or M3 if uncalibrated)
        if (!rc_hold && active_mode_ == FlightMode::M5_AUTO && !sticks_centered) {
            set_mode(alt_hold_.calibrated() ? FlightMode::M2_CALM : FlightMode::M3_NORMAL,
                     ModeReason::STICK_OVERRIDE_TO_M2);
        }

        // 4. Requested mode transition validation
        //    After ALT FAIL -> M3 fallback, ignore stale M1/M2 requests in flight until sender/pilot
        //    syncs to M3 (`alt_fail_ack_`), and require a healthy altimeter sample to re-engage M1/M2!
        if (!rc_hold && alt_fail_manual_latch_ && in.req_mode == FlightMode::M3_NORMAL) {
            alt_fail_ack_ = true;
        }
        const bool stale_alt_req = alt_fail_manual_latch_ && !alt_fail_ack_ &&
                                   (in.req_mode == FlightMode::M1_HOVER || in.req_mode == FlightMode::M2_CALM);
        if (!rc_hold && !takeoff_active_ && in.req_mode != active_mode_ && !alt_fail_hold_active_ && !stale_alt_req) {
            try_transition(in.req_mode, sticks_centered, in.flags, alt_sample.valid, on_ground);
        }

        // 5. ARM state machine (M0 SENSORS strictly locks motors & prevents ARM)
        //    ARM EDGE: after a disarm that was NOT the pilot's (KILL, STAGE2 link loss, tilt > 60 deg: every one of
        //    them goes through force_disarm(), which sets `arm_edge_required_`) the ARM switch must be seen LOW
        //    (< 1300) on a healthy-RC tick before it can arm again. Without it a link that comes back with the
        //    switch still HIGH (and a low throttle) would re-arm the craft by LEVEL on the first packet. Only this
        //    point clears the latch: the early returns above (KILL latched, STAGE2, tilt) and STAGE1 (stale ARM)
        //    never do. A pilot disarm (ARM switch < 1700) does not set it, so pilot disarm -> arm stays immediate.
        if (!rc_hold && in.raw_ch[4] < 1300) arm_edge_required_ = false;
        const bool pilot_wants_arm = (in.raw_ch[4] >= 1700);
        if (rc_hold) {
            // STAGE1: the ARM switch is stale -> neither arm nor disarm here; armed_ stays as it is.
        } else if (active_mode_ == FlightMode::M0_SENSORS) {
            armed_ = false;
        } else if (!pilot_wants_arm) {
            armed_ = false;
            alt_fail_hold_active_ = false;
            alt_hold_.reset();
            m3_slewed_thr_ = 1000.0f;
            m4_resume_slew_ = false;
            takeoff_reset();
        } else if (!armed_ && !arm_edge_required_) {
            // Rising ARM: require low throttle stick in manual modes, or valid altimeter in M1/M2/M5 (all three run AltitudeHold)
            if (active_mode_ == FlightMode::M1_HOVER || active_mode_ == FlightMode::M2_CALM || active_mode_ == FlightMode::M5_AUTO) {
                if (alt_hold_.calibrated() && alt_sample.valid && in.raw_ch[2] < 1050) {
                    if (on_ground) {
                        // Armed in M1/M2/M5 on the floor the altimeter is out of AltitudeHold's range: it would hold the hover
                        // throttle for 1 s (ALT_FAIL_HOLD_1S) on the ground (M5 without a lease falls back to M2 in the same step).
                        // Arm in M3 and use the take-off instead.
                        reason_ = ModeReason::DENY_TAKEOFF;
                    } else {
                        armed_ = true;
                        reason_ = ModeReason::USER_REQ;
                        alt_hold_.reset();
                        alt_hold_.synchronize_output(hw_.bf_motor_idle_pwm);
                    }
                }
            } else if (in.raw_ch[2] < 1050) {
                armed_ = true;
                reason_ = ModeReason::USER_REQ;
                m3_slewed_thr_ = 1000.0f;
            }
        }

        // 6. Compute AETR channels according to active mode
        const float u_roll  = std::clamp((static_cast<float>(in.raw_ch[0]) - 1500.0f) / 500.0f, -1.0f, 1.0f);
        const float u_pitch = std::clamp((static_cast<float>(in.raw_ch[1]) - 1500.0f) / 500.0f, -1.0f, 1.0f);
        const float u_yaw   = std::clamp((static_cast<float>(in.raw_ch[3]) - 1500.0f) / 500.0f, -1.0f, 1.0f);

        uint16_t out_roll  = 1500;
        uint16_t out_pitch = 1500;
        uint16_t out_thr   = 1000;
        uint16_t out_yaw   = 1500;
        int16_t tgt_mm = (in.target_alt_mm >= 200 && in.target_alt_mm <= 800) ? in.target_alt_mm : 500;

        if (rc_hold) {
            // STAGE1 RC HOLD: stale sticks are ignored. Betaflight stays in ANGLE (AUX2), so centred
            // roll/pitch/yaw levels the craft; ARM is kept.
            out_roll = out_pitch = out_yaw = 1500;
            // Keep the optical-flow velocity history current (not applied) so the M1 drift-damping derivative
            // does not spike on the first tick after RC returns.
            if (flow.valid && computed_height_m_ >= 0.15f) {
                prev_vx_ = flow.flow_x_rads * computed_height_m_;
                prev_vy_ = flow.flow_y_rads * computed_height_m_;
            } else {
                prev_vx_ = prev_vy_ = 0.0f;
            }
            if (!armed_ || active_mode_ == FlightMode::M0_SENSORS) {
                out_thr = 1000;  // nothing to hold on the ground (and no arming while RC is degraded)
                rc_hold_active_ = false;
            } else {
                if ((active_mode_ == FlightMode::M1_HOVER || active_mode_ == FlightMode::M2_CALM ||
                     active_mode_ == FlightMode::M5_AUTO) && alt_hold_.calibrated()) {
                    // Hold the height measured when STAGE1 began (AltitudeHold slews its own output).
                    if (!rc_hold_active_) rc_hold_target_m_ = computed_height_m_;
                    tgt_mm = static_cast<int16_t>(
                        std::lround(std::clamp(rc_hold_target_m_, 0.15f, 1.20f) * 1000.0f));
                    out_thr = step_altitude_managed_throttle(alt_sample, now_s, safe_dt, rc_hold_target_m_);
                } else {
                    // M3/M4 (or no usable altitude hold): slide the CURRENT throttle down, never below
                    // motor idle and never upwards.
                    const float idle = hw_.bf_motor_idle_pwm;
                    if (m3_slewed_thr_ > idle) {
                        m3_slewed_thr_ = std::max(
                            idle, m3_slewed_thr_ - hw_.rc_hold_throttle_slide_us_per_s * safe_dt);
                    }
                    out_thr = static_cast<uint16_t>(std::lround(std::clamp(m3_slewed_thr_, 1000.0f, 2000.0f)));
                }
                rc_hold_active_ = true;
            }
        } else if (!armed_ || active_mode_ == FlightMode::M0_SENSORS) {
            out_thr = 1000;
            // Allow stick preview in M0 on R/P/Y while keeping AUX1=1000 & Thr=1000 locked!
            out_roll  = in.raw_ch[0];
            out_pitch = in.raw_ch[1];
            out_yaw   = in.raw_ch[3];
        } else if (active_mode_ == FlightMode::M1_HOVER || active_mode_ == FlightMode::M2_CALM) {
            if (takeoff_target_override_) {
                // After the take-off the target stays at takeoff_target_m until the pilot's target changes noticeably
                if (std::abs(static_cast<float>(in.target_alt_mm) - static_cast<float>(takeoff_target_ref_mm_)) >=
                    hw_.takeoff_target_release_mm) {
                    takeoff_target_override_ = false;
                } else {
                    tgt_mm = static_cast<int16_t>(std::lround(hw_.takeoff_target_m * 1000.0f));
                }
            }
            out_thr = step_altitude_managed_throttle(alt_sample, now_s, safe_dt, tgt_mm * 0.001f);

            // Note: step_altitude_managed_throttle may have transitioned active_mode_ to M3_NORMAL!
            if (active_mode_ == FlightMode::M1_HOVER) {
                float cmd_roll_deg  = apply_expo(u_roll, 0.25f) * 8.0f;
                float cmd_pitch_deg = apply_expo(u_pitch, 0.25f) * 8.0f;

                // Optical Flow P/D drift damping (max +-3.0 deg authority, fades out with stick input)
                float trim_pitch = 0.0f, trim_roll = 0.0f;
                if (flow_drift_trim(flow, safe_dt, std::clamp(1.0f - std::abs(u_pitch) / 0.25f, 0.0f, 1.0f),
                                    std::clamp(1.0f - std::abs(u_roll) / 0.25f, 0.0f, 1.0f), trim_pitch, trim_roll)) {
                    cmd_pitch_deg = std::clamp(cmd_pitch_deg + trim_pitch, -8.0f, 8.0f);
                    cmd_roll_deg  = std::clamp(cmd_roll_deg  + trim_roll,  -8.0f, 8.0f);
                }

                out_roll  = desired_tilt_deg_to_pwm(cmd_roll_deg, hw_.bf_angle_limit_deg);
                out_pitch = desired_tilt_deg_to_pwm(cmd_pitch_deg, hw_.bf_angle_limit_deg);
                const float yaw_scale = 45.0f / hw_.bf_max_yaw_rate_dps;
                out_yaw   = static_cast<uint16_t>(std::lround(1500.0f + 500.0f * u_yaw * yaw_scale));
            } else if (active_mode_ == FlightMode::M2_CALM) {
                const float cmd_roll_deg  = apply_expo(u_roll, 0.30f) * 15.0f;
                const float cmd_pitch_deg = apply_expo(u_pitch, 0.30f) * 15.0f;
                out_roll  = desired_tilt_deg_to_pwm(cmd_roll_deg, hw_.bf_angle_limit_deg);
                out_pitch = desired_tilt_deg_to_pwm(cmd_pitch_deg, hw_.bf_angle_limit_deg);
                const float yaw_scale = 90.0f / hw_.bf_max_yaw_rate_dps;
                // Sender shapes yaw deadband + expo; scale rate cleanly without double-expo
                out_yaw   = static_cast<uint16_t>(std::lround(1500.0f + 500.0f * u_yaw * yaw_scale));
            }
        }

        bool hover_est_ran = false;  // set only on an armed M3 tick outside RC HOLD; any other tick clears the estimate
        if (rc_hold) {
            // STAGE1 outputs were produced above
        } else if (armed_ && takeoff_active_) {
            // TAKEOFF ramp: the pilot's sticks were centred when it started (moving them aborts it), BF ANGLE levels the
            // craft; the throttle comes from the ramp. m3_slewed_thr_ follows it, so an abort / STAGE1 continues from here.
            out_roll = out_pitch = out_yaw = 1500;
            computed_height_m_ = alt_h_ok ? alt_h_m : 0.0f;
            if (takeoff_cal_ && cal_control_ && hw_.cal_flow_trim) {
                // The calibration hovers for several seconds on the closed-loop throttle: the same optical-flow drift damping as M1
                // (sticks are centred, or the calibration would have been aborted), else it wanders on the tether for ~10 s.
                float trim_pitch = 0.0f, trim_roll = 0.0f;
                if (flow_drift_trim(flow, safe_dt, 1.0f, 1.0f, trim_pitch, trim_roll)) {
                    out_roll  = desired_tilt_deg_to_pwm(trim_roll,  hw_.bf_angle_limit_deg);
                    out_pitch = desired_tilt_deg_to_pwm(trim_pitch, hw_.bf_angle_limit_deg);
                }
            }
            out_thr = static_cast<uint16_t>(std::lround(std::clamp(takeoff_thr_, 1000.0f, 2000.0f)));
            m3_slewed_thr_ = takeoff_thr_;
        } else if (armed_ && active_mode_ == FlightMode::M3_NORMAL) {
            // Throttle expo + slew <= 1200 us/s (also handles bumpless ramp from saved hover after ALT FAIL!)
            const float raw_t = std::clamp((static_cast<float>(in.raw_ch[2]) - 1000.0f) / 1000.0f, 0.0f, 1.0f);
            // Gentle mid-stick expo centered at 0.35
            const float target_thr = 1000.0f + 1000.0f * (0.85f * raw_t + 0.15f * raw_t * raw_t);
            const float max_up = hw_.m3_throttle_slew_us_per_s * safe_dt;
            float max_down = max_up;
            if (takeoff_abort_slide_) {
                // After a take-off timeout / abort the throttle goes DOWN gently (not at the 1200 us/s M3 slew) until motor idle,
                // or until the pilot asks for at least what is being sent
                max_down = hw_.takeoff_abort_slide_us_s * safe_dt;
                if (m3_slewed_thr_ <= hw_.bf_motor_idle_pwm + 0.5f || target_thr >= m3_slewed_thr_) takeoff_abort_slide_ = false;
            }
            m3_slewed_thr_ = std::clamp(target_thr, m3_slewed_thr_ - max_down, m3_slewed_thr_ + max_up);
            out_thr = static_cast<uint16_t>(std::lround(std::clamp(m3_slewed_thr_, 1000.0f, 2000.0f)));

            const float cmd_roll_deg  = apply_expo(u_roll, 0.25f) * 25.0f;
            const float cmd_pitch_deg = apply_expo(u_pitch, 0.25f) * 25.0f;
            out_roll  = desired_tilt_deg_to_pwm(cmd_roll_deg, hw_.bf_angle_limit_deg);
            out_pitch = desired_tilt_deg_to_pwm(cmd_pitch_deg, hw_.bf_angle_limit_deg);
            // Sender applies yaw deadband + expo; pass yaw linearly to avoid double-expo
            out_yaw   = static_cast<uint16_t>(std::lround(1500.0f + 500.0f * u_yaw));

            // Hover_pwm estimate for the sender's `h` key: ONLY a steady >= 2 s window (HoverEstimator: |vz| < 0.08 m/s,
            // height 0.25..1.0 m, throttle spread < 20 us, armed, M3, no RC HOLD); 0 = no valid estimate.
            const float cos_tilt = std::cos(alt_sample.roll_rad) * std::cos(alt_sample.pitch_rad);
            const float h_now = (alt_sample.slant_range_m + 0.018f) * cos_tilt;
            computed_height_m_ = alt_sample.valid ? h_now : 0.0f;
            hover_est_.update(alt_sample.valid, h_now, cos_tilt, alt_kalman_vz_mps, m3_slewed_thr_, dt_s);
            hover_est_ran = true;
        } else if (armed_ && active_mode_ == FlightMode::M4_UNLIMITED) {
            out_roll  = in.raw_ch[0];
            out_pitch = in.raw_ch[1];
            out_yaw   = in.raw_ch[3];
            const float raw_thr = static_cast<float>(in.raw_ch[2]);
            if (m4_resume_slew_) {
                // RC just returned from STAGE1: ramp from the slid-down throttle to the stick at the M3 slew
                // rate instead of jumping (M4 is otherwise an unslewed pass-through).
                const float max_delta = hw_.m3_throttle_slew_us_per_s * safe_dt;
                m3_slewed_thr_ = std::clamp(raw_thr, m3_slewed_thr_ - max_delta, m3_slewed_thr_ + max_delta);
                if (std::abs(m3_slewed_thr_ - raw_thr) < 0.5f) m4_resume_slew_ = false;
                out_thr = static_cast<uint16_t>(std::lround(m3_slewed_thr_));
            } else {
                out_thr = in.raw_ch[2];
                m3_slewed_thr_ = raw_thr;
            }
        } else if (armed_ && active_mode_ == FlightMode::M5_AUTO) {
            // CommandGate lease verification (max 40 ms TTL, cross-core & wraparound safe!)
            const uint32_t age_ms = protocol::safe_age_u32(now_us, auto_in.received_us) / 1000u;
            const int32_t seq_lag = static_cast<int32_t>(latest_telem_seq - auto_in.sensor_seq_echo);
            const bool lease_ok = auto_in.valid &&
                                  (auto_in.ttl_ms > 0 && auto_in.ttl_ms <= 40) &&
                                  (age_ms <= auto_in.ttl_ms) &&
                                  (seq_lag >= 0 && seq_lag <= 2);
            if (!lease_ok) {
                set_mode(FlightMode::M2_CALM, ModeReason::AUTO_LEASE_EXPIRED);
                out_thr = step_altitude_managed_throttle(alt_sample, now_s, safe_dt, 0.50f);
                out_roll = out_pitch = out_yaw = 1500;
            } else {
                // Policy order TRPY -> CRSF AETR, throttle owned exclusively by AltitudeHold
                out_thr   = step_altitude_managed_throttle(alt_sample, now_s, safe_dt, 0.50f);
                out_roll  = std::clamp<uint16_t>(auto_in.trpy_pwm[1], 1000, 2000);
                out_pitch = std::clamp<uint16_t>(auto_in.trpy_pwm[2], 1000, 2000);
                out_yaw   = std::clamp<uint16_t>(auto_in.trpy_pwm[3], 1000, 2000);
            }
        }

        if (!hover_est_ran) hover_est_.reset();

        if (!armed_) {
            const float cos_t = std::cos(alt_sample.roll_rad) * std::cos(alt_sample.pitch_rad);
            computed_height_m_ = alt_sample.valid ? ((alt_sample.slant_range_m + 0.018f) * cos_t) : 0.0f;
        }

        ModeStepOutput out{};
        out.crsf_ch[0] = std::clamp<uint16_t>(out_roll, 1000, 2000);
        out.crsf_ch[1] = std::clamp<uint16_t>(out_pitch, 1000, 2000);
        out.crsf_ch[2] = armed_ ? std::clamp<uint16_t>(out_thr, 1000, 2000) : 1000;
        out.crsf_ch[3] = std::clamp<uint16_t>(out_yaw, 1000, 2000);
        out.crsf_ch[4] = armed_ ? 1900 : 1000;                 // AUX1 = ARM
        out.crsf_ch[5] = hw_.bf_aux2_angle_pwm;                // AUX2 = 1900 (pure ANGLE, outside HORIZON!)
        out.crsf_ch[6] = 1000;
        out.crsf_ch[7] = 1000;
        out.active_mode = active_mode_;
        out.prev_mode = prev_mode_;
        out.reason = reason_;
        out.armed = armed_;
        out.kill_latched = kill_latched_;
        out.alt_fail_hold = alt_fail_hold_active_;
        out.alt_fail_manual_latch = alt_fail_manual_latch_;
        out.rc_stage = stage;
        out.rc_hold = rc_hold && armed_;
        out.takeoff = takeoff_active_ && armed_;
        out.autocal = takeoff_active_ && takeoff_cal_ && armed_;
        out.target_height_mm = tgt_mm;
        out.computed_height_mm = static_cast<int16_t>(std::lround(computed_height_m_ * 1000.0f));
        out.hover_est_pwm = hover_est_.pwm();
        out.hover_est_samples = hover_est_.samples();
        out.hover_from_nvs = alt_hold_.calibrated() && hover_from_nvs_;
        // NVS follows ONLY explicit calibration (load / sender SET / CLEAR): a take-off seed lives in RAM and never reaches flash
        out.nvs_hover_pwm = persist_hover_pwm_;
        return out;
    }

    const AltitudeHold& altitude_hold() const { return alt_hold_; }

private:
    void set_mode(FlightMode next, ModeReason why) {
        if (next != active_mode_) {
            prev_mode_ = active_mode_;
            active_mode_ = next;
            m4_resume_slew_ = false;
        }
        reason_ = why;
    }

    // ---- Auto take-off -------------------------------------------------------------------------------------------------
    // Armed M3 on the ground -> throttle ramp -> (valid height >= takeoff_handoff_m) AltitudeHold in M1, seeded from the ramp.
    // Start: the M1 request rises from M3 (path a), or kRcFlagTakeoff rises while M1 is requested (path b: M1 was requested before).
    // The active mode stays M3 during the ramp (telemetry: kStatusTakeoff). Throttle ramp, in order:
    //   fast stage   takeoff_ramp_us_s up to the knee (1400 us, or hover_cal - 100 when a hover_cal is valid),
    //   fine stage   takeoff_fine_ramp_us_s until LIFT-OFF (height >= ground + takeoff_liftoff_dh_m for 2 ticks),
    //   hold         the throttle stays for takeoff_hold_s after lift-off (the fine ramp resumes if 0.15 m is not reached),
    //   ceiling      min(1800, hover_cal + 200) with a valid hover_cal, else 1750: takeoff_cap_dwell_s there without a valid
    //                height >= handoff -> TAKEOFF_TIMEOUT.
    // Hand-off: hover_pwm for AltitudeHold := throttle - takeoff_seed_margin_us (RAM only, never NVS), reset() first so the
    // first update has no slew limit, target takeoff_target_m. Aborts (all -> M3, throttle continues from the ramp value and
    // slides down at takeoff_abort_slide_us_s unless it is STAGE1, which slides by itself): roll / pitch / yaw stick moved,
    // tilt > takeoff_abort_tilt_deg, altimeter invalid for takeoff_alt_lost_s, pilot requests M3, STAGE1, timeout. KILL, STAGE2,
    // tilt > 60 deg and ARM low go through the normal disarm paths. Every abort sets alt_fail_manual_latch_ (stale M1/M2
    // requests are ignored until the pilot requests M3), so an abort is never undone by the request that started it.
    void takeoff_reset() {
        takeoff_active_ = false;
        takeoff_abort_slide_ = false;
        takeoff_target_override_ = false;
        takeoff_cal_ = false;
        cal_control_ = false;
    }

    // Optical-flow P/D drift damping, the part of M1 that cannot be reached any other way: +-3 deg of roll/pitch trim from the flow
    // velocity (vx +forward, vy +left, m/s) and its filtered derivative, faded by the stick deflection (1 = sticks centred).
    // Only with a valid flow and a height >= 0.15 m (the flow scale needs height); otherwise the derivative history is cleared.
    bool flow_drift_trim(const filters::OpticalFlowOutput& flow, float safe_dt, float stick_fade_p, float stick_fade_r,
                         float& trim_pitch_deg, float& trim_roll_deg) {
        if (flow.valid && computed_height_m_ >= 0.15f) {
            const float h_m = std::max(0.15f, computed_height_m_);
            const float vx = flow.flow_x_rads * h_m;  // +forward (m/s)
            const float vy = flow.flow_y_rads * h_m;  // +left (m/s)
            const float ax = flow_ax_lpf_.update((vx - prev_vx_) / safe_dt, safe_dt);
            const float ay = flow_ay_lpf_.update((vy - prev_vy_) / safe_dt, safe_dt);
            prev_vx_ = vx;
            prev_vy_ = vy;
            trim_pitch_deg = std::clamp(-(4.0f * vx + 0.6f * ax), -3.0f, 3.0f) * stick_fade_p;
            trim_roll_deg  = std::clamp(+(4.0f * vy + 0.6f * ay), -3.0f, 3.0f) * stick_fade_r;
            return true;
        }
        prev_vx_ = prev_vy_ = 0.0f;
        return false;
    }

    void takeoff_abort(ModeReason why, bool slide_down) {
        takeoff_active_ = false;
        takeoff_cal_ = false;
        cal_control_ = false;
        takeoff_abort_slide_ = slide_down;
        alt_fail_manual_latch_ = true;
        alt_fail_ack_ = false;
        reason_ = why;
    }

    void takeoff_update(const PilotInput& in, const AttitudeFeedback& att, const AltitudeSample& alt_sample, bool rc_hold,
                        bool sticks_centered, bool h_ok, float h_m, bool on_ground, bool start_flag_edge, bool start_cal_edge,
                        bool start_req_edge, float gain_scale, float dt) {
        if (takeoff_active_) {
            if (!armed_ || active_mode_ != FlightMode::M3_NORMAL) { takeoff_reset(); return; }  // defensive: never reached
            if (rc_hold) { takeoff_abort(ModeReason::TAKEOFF_ABORT_RC_HOLD, false); return; }
            if (in.req_mode == FlightMode::M3_NORMAL) { takeoff_abort(ModeReason::TAKEOFF_ABORT_USER, true); return; }
            if (!sticks_centered) { takeoff_abort(ModeReason::TAKEOFF_ABORT_STICKS, true); return; }
            if (att.fresh && (std::abs(att.roll_deg) > hw_.takeoff_abort_tilt_deg ||
                              std::abs(att.pitch_deg) > hw_.takeoff_abort_tilt_deg)) {
                takeoff_abort(ModeReason::TAKEOFF_ABORT_TILT, true);
                return;
            }
            takeoff_alt_lost_s_ = h_ok ? 0.0f : takeoff_alt_lost_s_ + dt;
            if (takeoff_alt_lost_s_ > hw_.takeoff_alt_lost_s) { takeoff_abort(ModeReason::TAKEOFF_ABORT_ALT_LOST, true); return; }

            if (takeoff_cal_) {
                cal_track_velocity(alt_sample, h_ok, h_m);      // the calibration's own vertical speed, from the ramp on
                if (cal_control_) { cal_update(in, h_ok, h_m, gain_scale, dt); return; }
            }

            // ground reference: tracked while the throttle is far below any lift-off, so it is the floor reading
            if (h_ok && takeoff_thr_ < 1300.0f) takeoff_ground_m_ += 0.2f * (h_m - takeoff_ground_m_);
            // lift-off detection (2 consecutive ticks above the reference)
            if (!takeoff_lifted_) {
                takeoff_lift_ticks_ = (h_ok && h_m >= takeoff_ground_m_ + hw_.takeoff_liftoff_dh_m) ? takeoff_lift_ticks_ + 1 : 0;
                if (takeoff_lift_ticks_ >= 2) { takeoff_lifted_ = true; takeoff_since_lift_s_ = 0.0f; }
            } else {
                takeoff_since_lift_s_ += dt;
            }
            // throttle
            const bool holding = takeoff_lifted_ && takeoff_since_lift_s_ < hw_.takeoff_hold_s;
            if (!holding) {
                const float rate = (takeoff_thr_ < takeoff_knee_us_) ? hw_.takeoff_ramp_us_s : hw_.takeoff_fine_ramp_us_s;
                takeoff_thr_ = std::min(takeoff_cap_us_, takeoff_thr_ + rate * dt);
            }
            if (takeoff_thr_ >= takeoff_cap_us_ - 0.01f) {
                takeoff_at_cap_s_ += dt;
                if (takeoff_at_cap_s_ >= hw_.takeoff_cap_dwell_s) { takeoff_abort(ModeReason::TAKEOFF_TIMEOUT, true); return; }
            }
            // hand-off
            takeoff_above_ticks_ = (h_ok && h_m >= hw_.takeoff_handoff_m) ? takeoff_above_ticks_ + 1 : 0;
            if (takeoff_above_ticks_ >= 3) {
                if (takeoff_cal_) { cal_begin(); return; }       // the calibration takes the throttle from here (AltitudeHold is not used)
                const float seed = std::clamp(takeoff_thr_ - hw_.takeoff_seed_margin_us,
                                              AltitudeHold::kHoverPwmMin, AltitudeHold::kHoverPwmMax);
                alt_hold_.reset();  // fresh integrator / velocity, and no slew limit on the first update (has_pwm_ = false)
                alt_hold_.configure_hover(seed, hw_.bf_motor_idle_pwm, gain_scale);
                hover_from_nvs_ = false;
                saved_hover_pwm_ = seed;
                alt_fail_hold_active_ = false;
                takeoff_active_ = false;     // (alt_fail_manual_latch_ is already false: the start cleared it and an abort ends the take-off)
                takeoff_abort_slide_ = false;
                takeoff_target_override_ = true;
                takeoff_target_ref_mm_ = in.target_alt_mm;
                set_mode(FlightMode::M1_HOVER, ModeReason::TAKEOFF_COMPLETE);
            }
            return;
        }

        // ---- not running: should one start? (rising edge of a flag or of the M1 request from M3) ----
        // The flags only work TOGETHER with an M1 request (what the sender sends): after the hand-off the ESP is in M1, and an M3
        // request still standing would end the take-off at once (TAKEOFF_ABORT_USER) or drop the craft out of M1 at 0.15 m.
        if ((start_flag_edge || start_cal_edge) && in.req_mode != FlightMode::M1_HOVER && armed_) {
            reason_ = ModeReason::DENY_TAKEOFF;
            return;
        }
        const bool want_cal = start_cal_edge && in.req_mode == FlightMode::M1_HOVER;   // AUTOCAL wins when both flags rise together
        const bool start_req = want_cal || (start_flag_edge && in.req_mode == FlightMode::M1_HOVER) ||
                               (start_req_edge && active_mode_ == FlightMode::M3_NORMAL);
        if (!start_req || !armed_) return;  // not armed: nothing to take off (the sender blocks it too)
        const float cos_tilt = std::cos(att.roll_deg * 0.0174532925f) * std::cos(att.pitch_deg * 0.0174532925f);
        const bool level = !att.fresh || cos_tilt >= 0.94f;  // within ~20 deg
        if (rc_hold || active_mode_ != FlightMode::M3_NORMAL || !on_ground || in.raw_ch[2] >= 1050 ||
            !sticks_centered || !level || kill_latched_) {
            reason_ = ModeReason::DENY_TAKEOFF;
            return;
        }
        // The calibration ignores whatever hover calibration is stored (a stale one must not bias the run): uncalibrated ramp.
        const bool cal = alt_hold_.calibrated() && !want_cal;
        const float hc = alt_hold_.hover_pwm();
        takeoff_cap_us_ = cal ? std::min(hw_.takeoff_cap_max_us, hc + hw_.takeoff_cap_above_hover_us) : hw_.takeoff_cap_uncal_us;
        takeoff_knee_us_ = cal ? std::min(hw_.takeoff_knee_us, hc - 100.0f) : hw_.takeoff_knee_us;
        takeoff_knee_us_ = std::clamp(takeoff_knee_us_, hw_.bf_motor_idle_pwm, takeoff_cap_us_ - 1.0f);
        takeoff_thr_ = std::max(m3_slewed_thr_, hw_.bf_motor_idle_pwm);
        takeoff_ground_m_ = h_m;
        takeoff_lifted_ = false;
        takeoff_lift_ticks_ = 0;
        takeoff_since_lift_s_ = 0.0f;
        takeoff_at_cap_s_ = 0.0f;
        takeoff_alt_lost_s_ = 0.0f;
        takeoff_above_ticks_ = 0;
        takeoff_abort_slide_ = false;
        takeoff_target_override_ = false;
        takeoff_cal_ = want_cal;
        cal_control_ = false;
        cal_have_last_ = false;
        cal_vz_ = 0.0f;
        alt_fail_manual_latch_ = false;   // a deliberate new take-off request lifts the latch of an earlier abort
        alt_fail_hold_active_ = false;
        takeoff_active_ = true;
        reason_ = want_cal ? ModeReason::CAL_START : ModeReason::TAKEOFF_START;
    }

    // ---- Automatic hover calibration (AUTOCAL) -----------------------------------------------------------------------------
    // The same armed-M3-on-the-floor start and the same ramp as the take-off, but at the hand-off height (takeoff_handoff_m) AltitudeHold
    // is NOT used: its 0.5x gain can only add a few us of throttle per metre of error and a hover seed that is 30..70 us low parks the
    // craft at ~0.10 m (that is what the 12.12 flights did). Instead a dedicated regulator climbs to cal_target_m and finds the throttle
    // that hovers there:
    //     thr = I + kp*e - kd*vz,   I' = ki*e   (+ cal_search_us_s while the craft is below the reference and NOT climbing)
    //     e = ref - h; the reference rises from the hand-off height to cal_target_m at cal_ref_rate_mps; vz = own filtered derivative
    //     of the altimeter samples (the telemetry's Kalman vz lags too much for the D term).
    // kp, kd, ki put the three loop poles at -cal_loop_p_radps for a nominal plant gain cal_plant_gain; the throttle slew and the
    // ceiling bound everything. A steady window (cal_window_s: the height stays within cal_capture_m of the target, peak-to-peak
    // <= cal_h_pp_m, no net drift, throttle peak-to-peak <= cal_thr_pp_us) gives the hover throttle = the mean throttle over it.
    // Then: AltitudeHold is configured with it (RAM), persist_hover_pwm_ := it (NVS at disarm), and M1 holds cal_target_m (CAL_COMPLETE).
    // Aborts (-> M3, slide down): the take-off aborts (sticks, tilt, M3 request, RC HOLD, altimeter lost), height > cal_abort_high_m,
    // no window within cal_timeout_s, the throttle stuck at the ceiling, a measured value outside [cal_result_min_us, ceiling - margin].
    void cal_track_velocity(const AltitudeSample& s, bool h_ok, float h_m) {
        if (!h_ok) return;
        if (!cal_have_last_) {
            cal_last_h_ = h_m;
            cal_last_ts_ = s.timestamp_s;
            cal_have_last_ = true;
            cal_vz_ = 0.0f;
            return;
        }
        const float d = s.timestamp_s - cal_last_ts_;
        if (!(d > 0.0f)) return;                      // the same sample again (or a clock glitch): nothing new
        if (d > 0.15f) {                              // a gap: restart the derivative instead of differentiating across it
            cal_last_h_ = h_m;
            cal_last_ts_ = s.timestamp_s;
            return;
        }
        const float alpha = -std::expm1(-d / hw_.cal_vz_tau_s);
        cal_vz_ += alpha * ((h_m - cal_last_h_) / d - cal_vz_);
        cal_last_h_ = h_m;
        cal_last_ts_ = s.timestamp_s;
    }

    void cal_begin() {
        cal_control_ = true;
        cal_i_us_ = takeoff_thr_;         // bumpless: the regulator starts from the throttle the ramp ended at
        cal_thr_us_ = takeoff_thr_;
        cal_ref_m_ = cal_last_h_;
        cal_elapsed_s_ = 0.0f;
        cal_win_n_ = 0;
        cal_win_head_ = 0;
        cal_win_s_ = 0.0f;
        takeoff_at_cap_s_ = 0.0f;
    }

    void cal_update(const PilotInput& in, bool h_ok, float h_m, float gain_scale, float dt) {
        cal_elapsed_s_ += dt;
        const float target = hw_.cal_target_m;
        if (h_ok) {
            const float p = hw_.cal_loop_p_radps, a = hw_.cal_plant_gain;
            const float kd = 3.0f * p / a, kp = 3.0f * p * p / a, ki = p * p * p / a;
            cal_ref_m_ = std::min(target, cal_ref_m_ + hw_.cal_ref_rate_mps * dt);
            const float e = cal_ref_m_ - h_m;
            cal_i_us_ += ki * e * dt;
            if (e > hw_.cal_search_below_m && cal_vz_ < hw_.cal_search_vz_mps) cal_i_us_ += hw_.cal_search_us_s * dt;
            cal_i_us_ = std::clamp(cal_i_us_, hw_.cal_thr_min_us, takeoff_cap_us_);
            const float want = std::clamp(cal_i_us_ + kp * e - kd * cal_vz_, hw_.cal_thr_min_us, takeoff_cap_us_);
            const float lim = hw_.cal_slew_us_s * dt;
            cal_thr_us_ = std::clamp(want, cal_thr_us_ - lim, cal_thr_us_ + lim);
            takeoff_thr_ = cal_thr_us_;
        }  // no fresh height: the throttle is held (the altimeter-lost abort in takeoff_update ends a long outage)

        if (h_ok && h_m > hw_.cal_abort_high_m) { takeoff_abort(ModeReason::CAL_ABORT_HIGH, true); return; }
        if (cal_thr_us_ >= takeoff_cap_us_ - 0.01f) {
            takeoff_at_cap_s_ += dt;
            if (takeoff_at_cap_s_ >= hw_.takeoff_cap_dwell_s) { takeoff_abort(ModeReason::CAL_TIMEOUT, true); return; }
        } else {
            takeoff_at_cap_s_ = 0.0f;
        }
        if (cal_elapsed_s_ > hw_.cal_timeout_s) { takeoff_abort(ModeReason::CAL_TIMEOUT, true); return; }
        if (!h_ok) return;

        // steady window at the target
        if (cal_ref_m_ >= target - 1e-6f && std::fabs(h_m - target) < hw_.cal_capture_m) {
            cal_win_h_[cal_win_head_] = h_m;
            cal_win_thr_[cal_win_head_] = cal_thr_us_;
            cal_win_head_ = (cal_win_head_ + 1) % kCalWin;
            if (cal_win_n_ < kCalWin) ++cal_win_n_;
            cal_win_s_ += dt;
        } else {
            cal_win_n_ = 0;
            cal_win_head_ = 0;
            cal_win_s_ = 0.0f;
        }
        if (cal_win_n_ < kCalNeed || cal_win_s_ < hw_.cal_window_s) return;
        float h_lo = 1e9f, h_hi = -1e9f, t_lo = 1e9f, t_hi = -1e9f, h_sum = 0.0f, t_sum = 0.0f, h_first = 0.0f, h_last = 0.0f;
        constexpr int kEdge = 20;  // 0.4 s at 50 Hz
        for (int i = 0; i < kCalNeed; ++i) {
            const int idx = (cal_win_head_ - kCalNeed + i + 2 * kCalWin) % kCalWin;
            const float hv = cal_win_h_[idx], tv = cal_win_thr_[idx];
            h_lo = std::min(h_lo, hv); h_hi = std::max(h_hi, hv); t_lo = std::min(t_lo, tv); t_hi = std::max(t_hi, tv);
            h_sum += hv; t_sum += tv;
            if (i < kEdge) h_first += hv;
            if (i >= kCalNeed - kEdge) h_last += hv;
        }
        const float h_mean = h_sum / kCalNeed;
        const bool steady = (h_hi - h_lo) <= hw_.cal_h_pp_m && std::fabs((h_last - h_first) / kEdge) < hw_.cal_h_net_m &&
                            std::fabs(h_mean - target) < hw_.cal_h_mean_m && (t_hi - t_lo) <= hw_.cal_thr_pp_us;
        if (!steady) return;
        const float est = t_sum / kCalNeed;
        if (!(est >= hw_.cal_result_min_us) || est > takeoff_cap_us_ - hw_.cal_result_cap_margin_us) {
            takeoff_abort(ModeReason::CAL_RESULT_BAD, true);
            return;
        }
        cal_finish(in, est, gain_scale);
    }

    void cal_finish(const PilotInput& in, float hover_us, float gain_scale) {
        alt_hold_.reset();
        if (!alt_hold_.configure_hover(hover_us, hw_.bf_motor_idle_pwm, gain_scale)) {
            takeoff_abort(ModeReason::CAL_RESULT_BAD, true);
            return;
        }
        hover_from_nvs_ = false;
        persist_hover_pwm_ = static_cast<uint16_t>(std::lround(hover_us));   // reaches NVS only at disarm (main.cpp, Core 0)
        saved_hover_pwm_ = hover_us;
        alt_fail_hold_active_ = false;
        takeoff_active_ = false;
        takeoff_cal_ = false;
        cal_control_ = false;
        takeoff_abort_slide_ = false;
        takeoff_target_override_ = true;
        takeoff_target_ref_mm_ = in.target_alt_mm;
        set_mode(FlightMode::M1_HOVER, ModeReason::CAL_COMPLETE);
    }

    void force_disarm(ModeReason why) {
        armed_ = false;
        arm_edge_required_ = true;  // KILL / STAGE2 / tilt: ARM must go low (< 1300) before it can arm again
        alt_fail_hold_active_ = false;
        alt_hold_.reset();
        m3_slewed_thr_ = 1000.0f;
        rc_hold_active_ = false;
        m4_resume_slew_ = false;
        hover_est_.reset();
        takeoff_reset();
        reason_ = why;
    }

    ModeStepOutput build_disarmed_output() const {
        ModeStepOutput out{};
        out.crsf_ch[0] = 1500;
        out.crsf_ch[1] = 1500;
        out.crsf_ch[2] = 1000;
        out.crsf_ch[3] = 1500;
        out.crsf_ch[4] = 1000;
        out.crsf_ch[5] = hw_.bf_aux2_angle_pwm;
        out.crsf_ch[6] = 1000;
        out.crsf_ch[7] = 1000;
        out.active_mode = active_mode_;
        out.prev_mode = prev_mode_;
        out.reason = reason_;
        out.armed = false;
        out.kill_latched = kill_latched_;
        out.alt_fail_hold = false;
        out.alt_fail_manual_latch = alt_fail_manual_latch_;
        out.rc_stage = rc_stage_;
        out.rc_hold = false;
        out.hover_est_pwm = 0;      // disarmed: no hover estimate (the estimator is reset on every non-M3-armed tick)
        out.hover_est_samples = 0;
        out.hover_from_nvs = alt_hold_.calibrated() && hover_from_nvs_;
        out.nvs_hover_pwm = persist_hover_pwm_;
        return out;
    }

    void try_transition(FlightMode req, bool sticks_centered, uint8_t flags, bool alt_valid, bool on_ground) {
        // M1 / M2 / M5 run AltitudeHold, which cannot work below ~0.10 m (OUT_OF_RANGE): armed on the ground they are refused
        // (the old path was ALT_FAIL_HOLD_1S -> hover throttle on the floor for 1 s -> M3). The take-off is the way up.
        if ((req == FlightMode::M1_HOVER || req == FlightMode::M2_CALM || req == FlightMode::M5_AUTO) && armed_ && on_ground) {
            reason_ = ModeReason::DENY_TAKEOFF;
            return;
        }
        const bool more_restrictive = mode_restrictiveness_rank(req) < mode_restrictiveness_rank(active_mode_);

        // Entering M0 while armed is disallowed unless disarmed (don't drop out of sky on mode key!)
        if (req == FlightMode::M0_SENSORS && armed_) {
            return;
        }

        // M1 / M2 / M5 require calibrated hover_pwm (and valid altimeter if armed)!
        if (req == FlightMode::M1_HOVER || req == FlightMode::M2_CALM || req == FlightMode::M5_AUTO) {
            if (!alt_hold_.calibrated()) {
                reason_ = ModeReason::DENY_NO_HOVER_CAL;
                return;
            }
            if (armed_ && !alt_valid) {
                reason_ = ModeReason::ALT_FAIL_FALLBACK_M3;
                return;
            }
        }

        // M5 AUTO disabled unless explicitly unlocked
        if (req == FlightMode::M5_AUTO && !(flags & protocol::kRcFlagEnableAuto)) {
            reason_ = ModeReason::DENY_AUTO_DISABLED;
            last_denied_req_ = req;
            return;
        }

        // M4 UNLIMITED requires explicit button combo flag
        if (req == FlightMode::M4_UNLIMITED && !(flags & protocol::kRcFlagM4UnlockCombo)) {
            reason_ = ModeReason::DENY_M4_COMBO_REQUIRED;
            last_denied_req_ = req;
            return;
        }

        // Upward transitions (or M3 -> M1/M2 engagement) require centered sticks;
        // downward transitions to a more restrictive mode (e.g. M4->M3, M2->M1) are ALWAYS allowed!
        const bool engaging_alt_from_manual =
            (active_mode_ == FlightMode::M3_NORMAL || active_mode_ == FlightMode::M4_UNLIMITED) &&
            (req == FlightMode::M1_HOVER || req == FlightMode::M2_CALM);

        if ((!more_restrictive || engaging_alt_from_manual) && !sticks_centered) {
            reason_ = ModeReason::DENY_STICKS_NOT_CENTER;
            last_denied_req_ = req;
            return;
        }

        // Bumpless handoff initialization
        if (req == FlightMode::M1_HOVER || req == FlightMode::M2_CALM) {
            alt_fail_manual_latch_ = false;
            alt_fail_hold_active_ = false;
            if (active_mode_ != FlightMode::M1_HOVER && active_mode_ != FlightMode::M2_CALM) {
                alt_hold_.reset();
                if (armed_) {
                    alt_hold_.synchronize_output(m3_slewed_thr_);
                }
            }
        } else if (req == FlightMode::M3_NORMAL) {
            alt_fail_manual_latch_ = false;
            if (armed_ && (active_mode_ == FlightMode::M1_HOVER || active_mode_ == FlightMode::M2_CALM)) {
                m3_slewed_thr_ = alt_hold_.last_pwm();
            }
        }

        set_mode(req, ModeReason::USER_REQ);
    }

    uint16_t step_altitude_managed_throttle(const AltitudeSample& alt_sample,
                                            float now_s,
                                            float safe_dt,
                                            float target_height_m) {
        if (!alt_fail_hold_active_) {
            const AltitudeCommand cmd = alt_hold_.update(alt_sample, now_s, target_height_m, true, true);
            if (cmd.ok) {
                computed_height_m_ = cmd.height_m;
                saved_hover_pwm_ = cmd.throttle_pwm;
                m3_slewed_thr_ = cmd.throttle_pwm;
                return static_cast<uint16_t>(std::lround(cmd.throttle_pwm));
            }
            // Altimeter faulted! Latch saved hover PWM and hold for 1.0 s before M3 fallback.
            alt_fail_hold_active_ = true;
            alt_fail_elapsed_s_ = 0.0f;
            saved_hover_pwm_ = (saved_hover_pwm_ >= hw_.bf_motor_idle_pwm)
                                   ? saved_hover_pwm_
                                   : alt_hold_.hover_pwm();
            reason_ = ModeReason::ALT_FAIL_HOLD_1S;
        }

        if (alt_fail_elapsed_s_ < 1.0f - 1e-4f) {
            alt_fail_elapsed_s_ += safe_dt;
            return static_cast<uint16_t>(std::lround(saved_hover_pwm_));
        }

        // 1.0 s hold complete -> bumpless transition to M3 NORMAL starting at saved_hover_pwm_!
        alt_fail_hold_active_ = false;
        alt_fail_manual_latch_ = true;
        alt_fail_ack_ = false;
        m3_slewed_thr_ = saved_hover_pwm_;
        set_mode(FlightMode::M3_NORMAL, ModeReason::ALT_FAIL_FALLBACK_M3);
        return static_cast<uint16_t>(std::lround(m3_slewed_thr_));
    }

    config::FlightHardwareConfig hw_;
    AltitudeHold alt_hold_{};
    filters::PT1Filter flow_ax_lpf_;
    filters::PT1Filter flow_ay_lpf_;

    FlightMode active_mode_ = FlightMode::M0_SENSORS;
    FlightMode prev_mode_ = FlightMode::M0_SENSORS;
    FlightMode last_denied_req_ = FlightMode::M0_SENSORS;
    ModeReason reason_ = ModeReason::BOOT;

    bool armed_ = false;
    bool arm_edge_required_ = false; // set by force_disarm(); cleared by ARM < 1300 on a healthy-RC tick (step 5)
    bool kill_latched_ = false;
    bool hover_from_nvs_ = false;
    bool alt_fail_hold_active_ = false;
    bool alt_fail_manual_latch_ = false;
    bool alt_fail_ack_ = false;
    RcLinkStage rc_stage_ = RcLinkStage::DISARM;
    bool rc_hold_active_ = false;    // STAGE1 hold in progress (armed)
    bool m4_resume_slew_ = false;    // M4 throttle ramp after STAGE1 ends
    float rc_hold_target_m_ = 0.0f;  // height latched when STAGE1 began (M1/M2/M5)

    float alt_fail_elapsed_s_ = 0.0f;
    float saved_hover_pwm_ = 1000.0f;
    float m3_slewed_thr_ = 1000.0f;
    float computed_height_m_ = 0.0f;
    float prev_vx_ = 0.0f;
    float prev_vy_ = 0.0f;

    HoverEstimator hover_est_;

    // Auto take-off state (takeoff_update)
    bool takeoff_active_ = false;
    bool takeoff_abort_slide_ = false;      // after a timeout / abort: M3 throttle slides down at takeoff_abort_slide_us_s
    bool takeoff_target_override_ = false;  // M1 target = takeoff_target_m until the pilot's target changes
    int16_t takeoff_target_ref_mm_ = 500;
    bool takeoff_lifted_ = false;
    int takeoff_lift_ticks_ = 0;
    int takeoff_above_ticks_ = 0;
    float takeoff_thr_ = 1000.0f;
    float takeoff_knee_us_ = 1400.0f;
    float takeoff_cap_us_ = 1750.0f;
    float takeoff_ground_m_ = 0.0f;
    float takeoff_since_lift_s_ = 0.0f;
    float takeoff_at_cap_s_ = 0.0f;
    float takeoff_alt_lost_s_ = 0.0f;
    bool prev_takeoff_flag_ = false;
    bool prev_cal_flag_ = false;
    FlightMode prev_req_mode_ = FlightMode::M0_SENSORS;

    // AUTOCAL state (cal_* functions above). takeoff_active_ stays true for the whole calibration (it is a take-off variant).
    static constexpr int kCalWin = 128;     // ring buffer length (>= kCalNeed)
    static constexpr int kCalNeed = 125;    // ticks of the steady window (2.5 s at 50 Hz)
    bool takeoff_cal_ = false;              // the running take-off is a hover calibration
    bool cal_control_ = false;              // ramp done: the calibration regulator owns the throttle
    bool cal_have_last_ = false;
    float cal_last_h_ = 0.0f;
    float cal_last_ts_ = 0.0f;
    float cal_vz_ = 0.0f;                   // own filtered vertical speed, m/s
    float cal_i_us_ = 1000.0f;
    float cal_thr_us_ = 1000.0f;
    float cal_ref_m_ = 0.0f;
    float cal_elapsed_s_ = 0.0f;
    float cal_win_h_[kCalWin] = {};
    float cal_win_thr_[kCalWin] = {};
    int cal_win_n_ = 0;
    int cal_win_head_ = 0;
    float cal_win_s_ = 0.0f;
    uint16_t persist_hover_pwm_ = 0;        // what goes to NVS: only load / explicit SET / CLEAR / a finished AUTOCAL change it (a take-off seed never does)
};

} // namespace control
} // namespace chong_fly
