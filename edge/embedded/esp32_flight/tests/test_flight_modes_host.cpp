#ifdef NDEBUG
#error "test_flight_modes_host.cpp relies on assert() (some asserts wrap side effects); build without -DNDEBUG"
#endif

#include <cassert>
#include <cmath>
#include <functional>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../include/altitude_hold.hpp"
#include "../include/flight_modes.hpp"
#include "../include/hover_estimator.hpp"

using namespace chong_fly::control;
using namespace chong_fly::protocol;
using namespace chong_fly::filters;

// Small harness for the two-stage RC failsafe tests: one 20 ms control tick per step(silence_ms).
struct Rig {
    FlightModeManager mgr;
    PilotInput pin{};
    AutoLeaseInput lease{};
    AttitudeFeedback att{0.0f, 0.0f, true};
    OpticalFlowOutput flow{};
    float slant_m = 0.482f;    // + 0.018 m emitter offset = 0.500 m height
    float t = 10.0f;
    uint32_t seq = 1000;
    bool fresh_lease = false;  // M5: re-issue a valid AUTO lease every tick
    float vz_mps = 0.0f;       // vertical speed handed to step() (the Kalman vz in main.cpp)
    float dt_s = 0.02f;        // control period handed to step() and added to t
    bool sample_valid = true;  // the altitude sample's validity
    float roll_rad = 0.0f;     // tilt seen by the altitude sample
    float sample_ts = -1.0f;   // capture time of the altitude sample (>= 0: a 30 Hz sensor); < 0: the tick time

    Rig() { pin.rc_silence_ms = 0; }

    ModeStepOutput step(uint32_t silence_ms) {
        pin.rc_silence_ms = silence_ms;
        const uint32_t now_us = static_cast<uint32_t>(std::llround(static_cast<double>(t) * 1e6));
        if (fresh_lease) {
            lease.valid = true;
            lease.ttl_ms = 30;
            lease.received_us = now_us;
            lease.sensor_seq_echo = seq;
            lease.trpy_pwm[1] = 1560;
            lease.trpy_pwm[2] = 1440;
            lease.trpy_pwm[3] = 1530;
        }
        const AltitudeSample smp{slant_m, roll_rad, 0.0f, sample_ts >= 0.0f ? sample_ts : t, sample_valid};
        const ModeStepOutput o = mgr.step(pin, lease, att, smp, flow, vz_mps, t, dt_s, seq, now_us);
        ++seq;
        t += dt_s;
        return o;
    }
};

// Vertical plant for the closed-loop take-off tests: thrust ~ ((pwm - 1000) / (H - 1000))^2 (the law AltitudeHold itself assumes), motor lag
// tau, a 30 Hz altimeter that reports the height `delay` seconds old, +-5 mm noise, a floor at the ground height. Calibrated on ONE lift-off of
// the 06.12 log (logs/flight_2026-12-06_005201.csv, 306 us/s ramp: 0.40 s from hover to 0.15 m, 1680 us there) - a MODEL, not a measurement.
struct Plant {
    float H;                  // true hover throttle, us
    float tau = 0.06f;        // motor lag, s
    float delay = 0.06f;      // altimeter latency, s
    float z0 = 0.058f;        // height reading on the floor (0.040 m slant + 0.018 m)
    float z = 0.058f, v = 0.0f, thr_eff = 1000.0f;
    std::vector<float> hist;
    float next_sample_t = 0.0f, sample_h = 0.058f, sample_ts = 0.0f;
    unsigned rng;
    float peak = 0.0f;
    float g0 = 0.0f, lam = 0.40f;   // ground effect: thrust x (1 + g0 * exp(-(z - z0) / lam)); g0 = 0 -> none (the tests 34-46 plants)
    float sag = 0.0f, age = 0.0f;   // battery sag: the hover throttle H grows by `sag` per second of plant time (0.0012 = +0.12 %/s)
    explicit Plant(float hover, unsigned seed = 1, float motor_lag = 0.06f) : H(hover), tau(motor_lag), rng(seed * 2654435761u + 1u) {}
    void advance(float thr_cmd, float t, float dt) {
        hist.push_back(z);
        if (t >= next_sample_t) {
            next_sample_t += 1.0f / 30.0f;
            const int idx = std::max(0, static_cast<int>(hist.size()) - 1 - static_cast<int>(std::lround(delay / dt)));
            rng = rng * 1664525u + 1013904223u;
            const float nz = static_cast<float>((rng >> 8) & 0xFFFF) / 65535.0f - 0.5f;
            sample_h = hist[static_cast<size_t>(idx)] + 0.010f * nz;
            sample_ts = t;
        }
        thr_eff += (thr_cmd - thr_eff) * (1.0f - std::exp(-dt / tau));
        age += dt;
        const float u = std::max(0.0f, (thr_eff - 1000.0f) / (H * (1.0f + sag * age) - 1000.0f));
        const float ge = 1.0f + g0 * std::exp(-std::max(0.0f, z - z0) / lam);
        float a = 9.81f * (u * u * ge - 1.0f);
        if (z <= z0 && a < 0.0f) { a = 0.0f; v = 0.0f; z = z0; }
        v += a * dt;
        z += v * dt;
        if (z < z0) { z = z0; v = std::max(0.0f, v); }
        peak = std::max(peak, z);
    }
    void feed(Rig& r) const { r.slant_m = sample_h - 0.018f; r.sample_ts = sample_ts; }
};

int main() {
    FlightModeManager mgr;
    AutoLeaseInput no_auto{};
    AttitudeFeedback level_att{0.0f, 0.0f, true};
    OpticalFlowOutput zero_flow{};

    // 1. Boot in M0_SENSORS, M1 refused because hover_pwm is not calibrated
    PilotInput p{};
    p.rc_silence_ms = 0;  // RC healthy (the default means "no link" -> DISARM)
    p.req_mode = FlightMode::M1_HOVER;
    AltitudeSample s{0.482f, 0.0f, 0.0f, 1.00f, true}; // 0.482 + 0.018 = 0.500 m
    auto out = mgr.step(p, no_auto, level_att, s, zero_flow, 0.0f, 1.00f, 0.02f, 1);
    assert(out.active_mode == FlightMode::M0_SENSORS);
    assert(out.reason == ModeReason::DENY_NO_HOVER_CAL);
    std::printf("[PASS] 1. M1 blocked before hover_pwm calibration\n");

    // 2. Calibrate hover_pwm = 1300 -> min=1150, max=1550, kp=2.0 (0.5x)
    p.req_mode = FlightMode::M1_HOVER;
    p.flags = kRcFlagSetHoverPwm;
    p.hover_cal_pwm = 1300;
    out = mgr.step(p, no_auto, level_att, s, zero_flow, 0.0f, 1.02f, 0.02f, 2);
    assert(mgr.altitude_hold().calibrated());
    assert(std::abs(mgr.altitude_hold().min_pwm() - 1150.0f) < 1e-4f);
    assert(std::abs(mgr.altitude_hold().max_pwm() - 1550.0f) < 1e-4f);
    assert(std::abs(mgr.altitude_hold().config().kp - 2.0f) < 1e-4f);
    assert(out.active_mode == FlightMode::M1_HOVER);
    std::printf("[PASS] 2. Hover calibration bounds [1150..1550] and 0.5x gains verified\n");

    // 3. Single cos(roll)*cos(pitch) check in AltitudeHold
    p.flags = 0;
    p.raw_ch[4] = 1900;  // ARM with throttle at 1000
    p.raw_ch[2] = 1000;
    AttitudeFeedback tilted{20.0f, 0.0f, true};
    const float r20 = 20.0f * 3.14159265f / 180.0f;
    AltitudeSample s_tilt{0.50f, r20, 0.0f, 1.04f, true};
    out = mgr.step(p, no_auto, tilted, s_tilt, zero_flow, 0.0f, 1.04f, 0.02f, 3);
    const float expected_h_mm = (0.50f + 0.018f) * std::cos(r20) * 1000.0f;
    assert(out.armed);
    assert(std::abs(out.computed_height_mm - std::lround(expected_h_mm)) <= 1);
    std::printf("[PASS] 3. Single cos(roll)*cos(pitch) height = %d mm (expected %.0f mm)\n",
                out.computed_height_mm, expected_h_mm);

    // 4. Run 10 steady M1 ticks at 0.50 m, then trigger altimeter failure -> 1.0 s hold -> M3 slew 300 us/s
    float t = 1.06f;
    for (int i = 0; i < 15; ++i) {
        AltitudeSample ok_s{0.482f, 0.0f, 0.0f, t, true};
        out = mgr.step(p, no_auto, level_att, ok_s, zero_flow, 0.0f, t, 0.02f, 4 + i);
        t += 0.02f;
    }
    const uint16_t held_thr = out.crsf_ch[2];
    assert(held_thr >= 1150 && held_thr <= 1550);

    // Trigger invalid altimeter while pilot stick is at 1000:
    // For < 1.0 s, stays in M1 with exact held_thr and alt_fail_hold=true
    for (int i = 0; i < 45; ++i) {  // 0.90 s
        AltitudeSample bad_s{0.0f, 0.0f, 0.0f, t, false};
        out = mgr.step(p, no_auto, level_att, bad_s, zero_flow, 0.0f, t, 0.02f, 30 + i);
        assert(out.alt_fail_hold);
        assert(out.crsf_ch[2] == held_thr);
        t += 0.02f;
    }
    // Cross 1.0 s -> switches to M3_NORMAL, alt_fail_manual_latch=true, bumpless start at held_thr then 1200 us/s (24 us/tick)!
    for (int i = 0; i < 8; ++i) {
        AltitudeSample bad_s{0.0f, 0.0f, 0.0f, t, false};
        out = mgr.step(p, no_auto, level_att, bad_s, zero_flow, 0.0f, t, 0.02f, 80 + i);
        t += 0.02f;
    }
    assert(out.active_mode == FlightMode::M3_NORMAL);
    assert(out.alt_fail_manual_latch);
    assert(out.crsf_ch[2] < held_thr && out.crsf_ch[2] >= held_thr - 96);
    std::printf("[PASS] 4. Altimeter fault 1.0s hold (%u us) -> bumpless M3 slew (%u us @ 1200 us/s) verified\n",
                held_thr, out.crsf_ch[2]);

    // 5. M4 requires combo; downward transition M4 -> M3 works even with deflected sticks
    p.req_mode = FlightMode::M4_UNLIMITED;
    p.flags = 0;  // no combo
    out = mgr.step(p, no_auto, level_att, s, zero_flow, 0.0f, t, 0.02f, 100);
    assert(out.active_mode == FlightMode::M3_NORMAL);
    assert(out.reason == ModeReason::DENY_M4_COMBO_REQUIRED);

    p.flags = kRcFlagM4UnlockCombo;
    out = mgr.step(p, no_auto, level_att, s, zero_flow, 0.0f, t + 0.02f, 0.02f, 101);
    assert(out.active_mode == FlightMode::M4_UNLIMITED);

    // Deflect roll stick to 1800 and step DOWN to M3 -> MUST succeed immediately!
    p.raw_ch[0] = 1800;
    p.req_mode = FlightMode::M3_NORMAL;
    p.flags = 0;
    out = mgr.step(p, no_auto, level_att, s, zero_flow, 0.0f, t + 0.04f, 0.02f, 102);
    assert(out.active_mode == FlightMode::M3_NORMAL);
    std::printf("[PASS] 5. M4 combo lock & immediate downward transition with deflected sticks verified\n");

    // 6. >60 deg tilt immediate DISARM
    AttitudeFeedback crash_att{65.0f, 0.0f, true};
    out = mgr.step(p, no_auto, crash_att, s, zero_flow, 0.0f, t + 0.06f, 0.02f, 103);
    assert(!out.armed);
    assert(out.crsf_ch[2] == 1000 && out.crsf_ch[4] == 1000);
    assert(out.reason == ModeReason::TILT_OVER_60_DISARM);
    std::printf("[PASS] 6. >60 deg tilt immediate DISARM verified\n");

    // 7. Cross-core timestamp race reproduction:
    //    Core 0 stamps `last_rx_ms = now_ms + 1` right after Core 1 read `now_ms`.
    //    Must clamp age to 0 ms (NOT 0xFFFFFFFF) and keep drone ARMED!
    FlightModeManager wd_mgr;
    PilotInput wp{};
    wp.req_mode = FlightMode::M3_NORMAL;
    wp.raw_ch[0] = 1500;
    wp.raw_ch[1] = 1500;
    wp.raw_ch[2] = 1000;
    wp.raw_ch[3] = 1500;
    wp.raw_ch[4] = 1900;  // ARM request
    wp.flags = kRcFlagSetHoverPwm | kRcFlagEnableAuto;
    wp.hover_cal_pwm = 1300;
    const uint32_t timeout_ms = chong_fly::config::kDefaultFlightConfig.rc_hold_gap_ms; // STAGE1 threshold, 200 ms

    uint32_t now_ms = 10000u;
    uint32_t last_rx_ms = 10000u;
    wp.rc_silence_ms = safe_age_u32(now_ms, last_rx_ms);
    out = wd_mgr.step(wp, no_auto, level_att, AltitudeSample{0.482f, 0.0f, 0.0f, 5.00f, true},
                      zero_flow, 0.0f, 5.00f, 0.02f, 200, 5000000u);
    assert(out.active_mode == FlightMode::M3_NORMAL);
    assert(out.armed);

    // Exact cross-core bug scenario: last_rx_ms = now_ms + 1
    wp.flags = kRcFlagEnableAuto;
    now_ms = 10020u;
    last_rx_ms = now_ms + 1u;  // Core 0 updated 1 ms after Core 1 read now_ms
    assert(safe_age_u32(now_ms, last_rx_ms) == 0u);
    assert(is_rc_link_alive(true, now_ms, last_rx_ms, timeout_ms));
    wp.rc_silence_ms = safe_age_u32(now_ms, last_rx_ms);
    assert(wp.rc_silence_ms == 0u);
    out = wd_mgr.step(wp, no_auto, level_att, AltitudeSample{0.482f, 0.0f, 0.0f, 5.02f, true},
                      zero_flow, 0.0f, 5.02f, 0.02f, 201, 5020000u);
    assert(out.armed);
    assert(out.reason != ModeReason::LINK_LOSS_DISARM);

    // Also verify sensor age helper & M5 AUTO lease & AltitudeHold with slightly future Core 0 timestamps
    assert(safe_age_ms_u16(true, 5020000u, 5020350u) == 0u);
    assert(safe_age_ms_u16(false, 5020000u, 5020000u) == 65535u);

    wp.req_mode = FlightMode::M5_AUTO;
    AutoLeaseInput lease{};
    lease.valid = true;
    lease.ttl_ms = 30;
    lease.sensor_seq_echo = 202;
    lease.received_us = 5040150u;  // 150 us ahead of Core 1 `now_us = 5040000u`!
    lease.trpy_pwm[1] = 1540;
    // Slight 2 ms cross-core skew on AltitudeSample timestamp (`5.042f` vs `now_s = 5.040f`)
    out = wd_mgr.step(wp, lease, level_att, AltitudeSample{0.482f, 0.0f, 0.0f, 5.042f, true},
                      zero_flow, 0.0f, 5.040f, 0.02f, 202, 5040000u);
    assert(out.armed);
    assert(out.active_mode == FlightMode::M5_AUTO);
    assert(out.crsf_ch[0] == 1540);
    std::printf("[PASS] 7. Cross-core race (last_rx = now + 1 -> age=0, no disarm, M5/alt safe) verified\n");

    // 8. 49.7-day `millis()` 32-bit wraparound (0xFFFFFFFF -> 0x00000000)
    wp.req_mode = FlightMode::M3_NORMAL;
    out = wd_mgr.step(wp, no_auto, level_att, AltitudeSample{0.482f, 0.0f, 0.0f, 5.06f, true},
                      zero_flow, 0.0f, 5.06f, 0.02f, 203, 5060000u);
    assert(out.active_mode == FlightMode::M3_NORMAL && out.armed);

    // 8a. Normal wraparound: last_rx = 0xFFFFFFF0, now = 0x00000020 -> elapsed = 48 ms <= 200 ms -> ARMED!
    const uint32_t rx_pre_wrap = 0xFFFFFFF0u;
    const uint32_t now_post_wrap_ok = 0x00000020u;
    assert(safe_age_u32(now_post_wrap_ok, rx_pre_wrap) == 48u);
    wp.rc_silence_ms = safe_age_u32(now_post_wrap_ok, rx_pre_wrap);
    assert(wp.rc_silence_ms == 48u);
    out = wd_mgr.step(wp, no_auto, level_att, AltitudeSample{0.482f, 0.0f, 0.0f, 5.08f, true},
                      zero_flow, 0.0f, 5.08f, 0.02f, 204, 0x00000020u);
    assert(out.armed);

    // 8b. Simultaneous wraparound + cross-core race: now = 0xFFFFFFFF, last_rx = 0x00000000 (now + 1) -> age = 0!
    assert(safe_age_u32(0xFFFFFFFFu, 0x00000000u) == 0u);
    assert(is_rc_link_alive(true, 0xFFFFFFFFu, 0x00000000u, timeout_ms));

    // 8c. Genuine gap across wraparound: last_rx = 0xFFFFFFF0, now = 0x000000D0 -> 224 ms > 200 ms.
    //     Two-stage failsafe: that is STAGE1 RC HOLD (armed, held), no longer an instant DISARM.
    const uint32_t now_post_wrap_timeout = 0x000000D0u;
    assert(safe_age_u32(now_post_wrap_timeout, rx_pre_wrap) == 224u);
    assert(!is_rc_link_alive(true, now_post_wrap_timeout, rx_pre_wrap, timeout_ms));
    wp.rc_silence_ms = safe_age_u32(now_post_wrap_timeout, rx_pre_wrap);
    out = wd_mgr.step(wp, no_auto, level_att, AltitudeSample{0.482f, 0.0f, 0.0f, 5.10f, true},
                      zero_flow, 0.0f, 5.10f, 0.02f, 205, 0x000000D0u);
    assert(out.armed && out.rc_hold && out.rc_stage == RcLinkStage::HOLD);
    assert(out.reason != ModeReason::LINK_LOSS_DISARM && out.crsf_ch[4] == 1900);

    // 8d. Genuine STAGE2 across wraparound: last_rx = 0xFFFFFFF0, now = 0x00000330 -> 832 ms > 800 ms -> DISARM
    const uint32_t now_post_wrap_dead = 0x00000330u;
    assert(safe_age_u32(now_post_wrap_dead, rx_pre_wrap) == 832u);
    wp.rc_silence_ms = safe_age_u32(now_post_wrap_dead, rx_pre_wrap);
    out = wd_mgr.step(wp, no_auto, level_att, AltitudeSample{0.482f, 0.0f, 0.0f, 5.12f, true},
                      zero_flow, 0.0f, 5.12f, 0.02f, 206, 0x00000330u);
    assert(!out.armed && !out.rc_hold && !out.kill_latched);
    assert(out.reason == ModeReason::LINK_LOSS_DISARM);
    assert(out.crsf_ch[2] == 1000 && out.crsf_ch[4] == 1000);
    std::printf("[PASS] 8. 49.7-day millis() wraparound (48 ms OK, boundary race=0, 224 ms -> STAGE1 hold, 832 ms -> DISARM) verified\n");

    // 9. M3 throttle slew = 1200 us/s (24 us per 20 ms tick -> full 1000..2000 in 42 ticks = 0.84 s) & idle = 1090
    static_assert(sizeof(FlightTelemUdpPacket) == 282, "Telemetry packet must be 282 bytes");
    assert(std::abs(chong_fly::config::kDefaultFlightConfig.bf_motor_idle_pwm - 1090.0f) < 1e-4f);
    assert(std::abs(chong_fly::config::kDefaultFlightConfig.m3_throttle_slew_us_per_s - 1200.0f) < 1e-4f);

    FlightModeManager slew_mgr;
    PilotInput sp{};
    sp.rc_silence_ms = 0;
    sp.req_mode = FlightMode::M3_NORMAL;
    sp.raw_ch[2] = 1000;
    sp.raw_ch[4] = 1900;  // ARM at min throttle
    out = slew_mgr.step(sp, no_auto, level_att, s, zero_flow, 0.0f, 1.00f, 0.02f, 1);
    assert(out.armed && out.crsf_ch[2] == 1000);

    sp.raw_ch[2] = 2000;  // Full throttle step
    out = slew_mgr.step(sp, no_auto, level_att, s, zero_flow, 0.0f, 1.02f, 0.02f, 2);
    assert(out.crsf_ch[2] == 1024);  // Exact +24 us in 20 ms (1200 us/s)
    for (int i = 0; i < 41; ++i) {
        out = slew_mgr.step(sp, no_auto, level_att, s, zero_flow, 0.0f, 1.04f + i * 0.02f, 0.02f, 3 + i);
    }
    assert(out.crsf_ch[2] == 2000);  // Reaches 2000 us in 42 ticks (0.84 s)
    std::printf("[PASS] 9. M3 slew 1200 us/s (1000->1024->2000 in 0.84s), idle=1090, telem=282B verified\n");

    // 10. RcLinkMonitor: disarmed vs armed link-loss counters + all-time & 1s rolling max_rc_gap_ms
    RcLinkMonitor mon;
    RcLinkStats st = mon.update(false, 1000u, 0u, 0u, 200u, false);
    assert(!st.link_ok && st.link_loss_total == 0 && st.max_rc_gap_ms == 0);

    // First RC packet arrives while DISARMED (M0)
    st = mon.update(true, 1020u, 1020u, 0u, 200u, false);
    assert(st.link_ok && st.link_loss_total == 0 && st.link_loss_while_armed == 0);

    // Watchdog trip (>200 ms) while DISARMED -> increments link_loss_total ONLY!
    st = mon.update(true, 1250u, 1020u, 0u, 200u, false);
    assert(!st.link_ok);
    assert(st.link_loss_total == 1 && st.link_loss_while_armed == 0);
    assert(st.rc_gap_ms == 230 && st.max_rc_gap_ms == 230 && st.max_rc_gap_1s_ms == 230);

    // Sustained outage does NOT double-count the same link-loss event
    st = mon.update(true, 1300u, 1020u, 0u, 200u, false);
    assert(st.link_loss_total == 1 && st.max_rc_gap_ms == 280);

    // Link recovers -> now drone is ARMED -> second watchdog trip (>200 ms) increments BOTH!
    st = mon.update(true, 1320u, 1320u, 20u, 200u, true);
    assert(st.link_ok && st.link_loss_total == 1 && st.link_loss_while_armed == 0);
    st = mon.update(true, 1540u, 1320u, 0u, 200u, true);
    assert(!st.link_ok && st.link_loss_total == 2 && st.link_loss_while_armed == 1);

    // After 50 clean 20 ms ticks (1.00 s), max_rc_gap_1s_ms drops back to 20 ms while max_rc_gap_ms stays 280 ms!
    uint32_t sim_ms = 2000u;
    for (int i = 0; i < 50; ++i) {
        st = mon.update(true, sim_ms, sim_ms - 5u, 20u, 200u, false);
        sim_ms += 20u;
    }
    assert(st.link_ok);
    assert(st.max_rc_gap_1s_ms == 20u);
    assert(st.max_rc_gap_ms == 280u);
    assert(st.link_loss_total == 2 && st.link_loss_while_armed == 1);
    std::printf("[PASS] 10. RcLinkMonitor total/armed link-loss & 1s/all-time max_rc_gap_ms verified\n");

    // 11. NVS hover_cal_pwm load [1120..1850], source tracking (NVS vs sender), and CLEAR_HOVER
    FlightModeManager nvs_mgr;
    assert(!nvs_mgr.load_nvs_hover_pwm(0));
    assert(!nvs_mgr.load_nvs_hover_pwm(1119));
    assert(!nvs_mgr.load_nvs_hover_pwm(1851));
    assert(!nvs_mgr.altitude_hold().calibrated());

    // Valid NVS load at upper end (1820 us in 1120..1850) -> source = NVS
    assert(nvs_mgr.load_nvs_hover_pwm(1820));
    assert(nvs_mgr.altitude_hold().calibrated());
    assert(nvs_mgr.hover_from_nvs());

    PilotInput np{};
    np.rc_silence_ms = 0;
    np.req_mode = FlightMode::M1_HOVER;
    np.raw_ch[2] = 1000;
    np.raw_ch[4] = 1900;  // ARM in M1 using NVS-loaded calibration
    out = nvs_mgr.step(np, no_auto, level_att, s, zero_flow, 0.0f, 1.00f, 0.02f, 1);
    assert(out.active_mode == FlightMode::M1_HOVER && out.armed);
    assert(out.hover_from_nvs);
    assert(out.nvs_hover_pwm == 1820);

    // CALIBRATION LOCK: SET_HOVER / CLEAR_HOVER are IGNORED while armed in any mode except M3
    // (M1/M2/M4/M5); accepted when disarmed in any mode, or armed in M3_NORMAL.
    // The state used is from the PREVIOUS tick (the calibration block runs before the ARM state
    // machine), so the very frame that disarms is still locked -> conservative.

    // (a) Armed in M1_HOVER: CLEAR_HOVER ignored
    np.flags = kRcFlagClearHoverPwm;
    out = nvs_mgr.step(np, no_auto, level_att, s, zero_flow, 0.0f, 1.02f, 0.02f, 2);
    assert(nvs_mgr.altitude_hold().calibrated() && out.hover_from_nvs && out.nvs_hover_pwm == 1820);

    // (b) Armed in M1_HOVER: SET_HOVER = 1360 ignored too -> still the NVS-loaded 1820
    np.flags = kRcFlagSetHoverPwm;
    np.hover_cal_pwm = 1360;
    out = nvs_mgr.step(np, no_auto, level_att, s, zero_flow, 0.0f, 1.04f, 0.02f, 3);
    assert(out.armed && out.active_mode == FlightMode::M1_HOVER);
    assert(nvs_mgr.altitude_hold().calibrated() && out.hover_from_nvs && out.nvs_hover_pwm == 1820);

    // (c) The frame that disarms still sees "armed in M1" -> SET_HOVER still ignored
    np.raw_ch[4] = 1000;
    np.req_mode = FlightMode::M3_NORMAL;
    out = nvs_mgr.step(np, no_auto, level_att, s, zero_flow, 0.0f, 1.06f, 0.02f, 4);
    assert(!out.armed && out.hover_from_nvs && out.nvs_hover_pwm == 1820);

    // (d) Next frame, disarmed: SET_HOVER accepted -> source switches NVS -> sender, NVS target = 1360
    out = nvs_mgr.step(np, no_auto, level_att, s, zero_flow, 0.0f, 1.08f, 0.02f, 5);
    assert(!out.armed && nvs_mgr.altitude_hold().calibrated());
    assert(!out.hover_from_nvs && out.nvs_hover_pwm == 1360);

    // (e) Armed in M3_NORMAL: SET_HOVER accepted (this is how `h` is used on the tether)
    np.flags = 0;
    np.raw_ch[4] = 1900;
    out = nvs_mgr.step(np, no_auto, level_att, s, zero_flow, 0.0f, 1.10f, 0.02f, 6);
    assert(out.armed && out.active_mode == FlightMode::M3_NORMAL && out.nvs_hover_pwm == 1360);
    np.flags = kRcFlagSetHoverPwm;
    np.hover_cal_pwm = 1400;
    out = nvs_mgr.step(np, no_auto, level_att, s, zero_flow, 0.0f, 1.12f, 0.02f, 7);
    assert(out.armed && out.active_mode == FlightMode::M3_NORMAL);
    assert(!out.hover_from_nvs && out.nvs_hover_pwm == 1400);

    // (f) Armed in M4_UNLIMITED (combo): SET_HOVER = 1500 and CLEAR_HOVER both ignored
    np.req_mode = FlightMode::M4_UNLIMITED;
    np.flags = kRcFlagM4UnlockCombo;
    out = nvs_mgr.step(np, no_auto, level_att, s, zero_flow, 0.0f, 1.14f, 0.02f, 8);
    assert(out.armed && out.active_mode == FlightMode::M4_UNLIMITED);
    np.flags = kRcFlagM4UnlockCombo | kRcFlagSetHoverPwm;
    np.hover_cal_pwm = 1500;
    out = nvs_mgr.step(np, no_auto, level_att, s, zero_flow, 0.0f, 1.16f, 0.02f, 9);
    assert(out.armed && out.active_mode == FlightMode::M4_UNLIMITED && out.nvs_hover_pwm == 1400);
    np.flags = kRcFlagM4UnlockCombo | kRcFlagClearHoverPwm;
    out = nvs_mgr.step(np, no_auto, level_att, s, zero_flow, 0.0f, 1.18f, 0.02f, 10);
    assert(out.armed && nvs_mgr.altitude_hold().calibrated() && out.nvs_hover_pwm == 1400);

    // (g) Disarm frame (still locked by the previous tick = armed M4): CLEAR ignored -> 1400 survives
    np.raw_ch[4] = 1000;
    np.req_mode = FlightMode::M3_NORMAL;
    np.flags = kRcFlagClearHoverPwm;
    out = nvs_mgr.step(np, no_auto, level_att, s, zero_flow, 0.0f, 1.20f, 0.02f, 11);
    assert(!out.armed);
    assert(nvs_mgr.altitude_hold().calibrated() && out.nvs_hover_pwm == 1400);

    // (h) Next frame (gpw70_udp_sender repeats CLEAR for 10 frames): disarmed -> cleared,
    // nvs_hover_pwm = 0 (Core 0 then removes the NVS key), M1 refused!
    out = nvs_mgr.step(np, no_auto, level_att, s, zero_flow, 0.0f, 1.22f, 0.02f, 12);
    assert(!nvs_mgr.altitude_hold().calibrated());
    assert(!out.hover_from_nvs && out.nvs_hover_pwm == 0);

    np.flags = 0;
    np.req_mode = FlightMode::M1_HOVER;
    out = nvs_mgr.step(np, no_auto, level_att, s, zero_flow, 0.0f, 1.24f, 0.02f, 13);
    assert(out.active_mode == FlightMode::M3_NORMAL && out.reason == ModeReason::DENY_NO_HOVER_CAL);
    std::printf("[PASS] 11. NVS hover_cal_pwm [1120..1850], NVS/sender source; SET/CLEAR_HOVER locked armed in M1/M2/M4/M5, allowed in M3 or disarmed\n");

    // 12. A saved hover_pwm must survive EVERY non-CLEAR path. main.cpp mirrors
    //     step_out.nvs_hover_pwm into NVS and deletes the key when it is 0, so KILL, M0,
    //     link loss, >60 deg tilt disarm and plain disarmed idle must keep reporting it.
    FlightModeManager keep;
    const bool keep_loaded = keep.load_nvs_hover_pwm(1300);
    assert(keep_loaded);
    float tk = 3.0f;
    uint32_t seqk = 300;
    auto keep_step = [&](const PilotInput& pi, const AttitudeFeedback& at) {
        AltitudeSample sk = s;
        sk.timestamp_s = tk;
        const ModeStepOutput o = keep.step(pi, no_auto, at, sk, zero_flow, 0.0f, tk, 0.02f, seqk++);
        tk += 0.02f;
        assert(keep.altitude_hold().calibrated());
        assert(o.hover_from_nvs && o.nvs_hover_pwm == 1300);
        return o;
    };
    PilotInput kp{};
    kp.rc_silence_ms = 0;
    kp.req_mode = FlightMode::M0_SENSORS;
    ModeStepOutput ko = keep_step(kp, level_att);                 // disarmed idle in M0
    kp.req_mode = FlightMode::M3_NORMAL;
    ko = keep_step(kp, level_att);                                // disarmed idle in M3
    kp.raw_ch[4] = 1900;
    ko = keep_step(kp, level_att);                                // armed in M3
    assert(ko.armed);
    kp.rc_silence_ms = 900;                                       // > rc_disarm_gap_ms (800)
    ko = keep_step(kp, level_att);                                // link loss -> STAGE2 disarm
    assert(!ko.armed && ko.reason == ModeReason::LINK_LOSS_DISARM);
    kp.rc_silence_ms = 0;
    kp.raw_ch[4] = 1000;
    ko = keep_step(kp, level_att);                                // link back, disarmed
    kp.raw_ch[4] = 1900;
    ko = keep_step(kp, level_att);                                // re-armed
    assert(ko.armed);
    ko = keep_step(kp, crash_att);                                // >60 deg -> disarm + kill latch
    assert(!ko.armed && ko.reason == ModeReason::TILT_OVER_60_DISARM);
    kp.raw_ch[4] = 1000;
    ko = keep_step(kp, level_att);                                // kill released at min throttle
    kp.raw_ch[4] = 1900;
    ko = keep_step(kp, level_att);                                // re-armed again
    assert(ko.armed);
    kp.flags = kRcFlagKill;
    ko = keep_step(kp, level_att);                                // explicit KILL
    assert(!ko.armed && ko.reason == ModeReason::KILL_SWITCH);
    kp.flags = 0;
    kp.raw_ch[4] = 1000;
    ko = keep_step(kp, level_att);                                // kill released
    kp.req_mode = FlightMode::M0_SENSORS;
    ko = keep_step(kp, level_att);                                // back to M0 SENSORS
    assert(!ko.armed);
    std::printf("[PASS] 12. NVS hover_pwm survives KILL / link loss / >60 deg / M0 / idle (never auto-erased)\n");

    // ======================= Two-stage RC failsafe (STAGE1 RC HOLD -> STAGE2 DISARM) =======================

    // 13. Thresholds 200 / 800 ms, fail-safe defaults, STAGE2 = plain DISARM without kill latch
    {
        const auto& cfg = chong_fly::config::kDefaultFlightConfig;
        assert(cfg.rc_hold_gap_ms == 200u && cfg.rc_disarm_gap_ms == 800u);
        assert(std::abs(cfg.rc_hold_throttle_slide_us_per_s - 150.0f) < 1e-4f);
        const FlightModeManager sm;
        assert(sm.rc_link_stage(0) == RcLinkStage::OK && sm.rc_link_stage(170) == RcLinkStage::OK);
        assert(sm.rc_link_stage(200) == RcLinkStage::OK && sm.rc_link_stage(201) == RcLinkStage::HOLD);
        assert(sm.rc_link_stage(800) == RcLinkStage::HOLD && sm.rc_link_stage(801) == RcLinkStage::DISARM);
        assert(sm.rc_link_stage(0xFFFFFFFFu) == RcLinkStage::DISARM);
        assert(PilotInput{}.rc_silence_ms == 0xFFFFFFFFu);  // a forgotten assignment means "no link" -> DISARM

        Rig r;  // armed in M3, sticks deflected, mid throttle
        r.pin.req_mode = FlightMode::M3_NORMAL;
        r.pin.raw_ch[4] = 1900;
        ModeStepOutput o = r.step(0);
        o = r.step(0);
        assert(o.armed && o.active_mode == FlightMode::M3_NORMAL);
        r.pin.raw_ch[0] = 1700;
        r.pin.raw_ch[1] = 1350;
        r.pin.raw_ch[3] = 1600;
        r.pin.raw_ch[2] = 1500;
        for (int i = 0; i < 80; ++i) o = r.step(0);
        assert(o.crsf_ch[2] > 1450 && o.crsf_ch[0] > 1500 && o.crsf_ch[1] < 1500 && o.crsf_ch[3] > 1500);

        o = r.step(170);  // a 170 ms gap: nothing happens, the craft keeps following the sticks
        assert(o.armed && !o.rc_hold && o.rc_stage == RcLinkStage::OK && o.crsf_ch[0] > 1500);
        o = r.step(200);  // exactly 200 ms is still normal (the threshold is "greater than")
        assert(o.armed && !o.rc_hold && o.crsf_ch[0] > 1500);
        o = r.step(201);  // STAGE1: armed, sticks centred, ARM kept, no disarm, no kill latch
        assert(o.armed && o.rc_hold && o.rc_stage == RcLinkStage::HOLD);
        assert(o.crsf_ch[0] == 1500 && o.crsf_ch[1] == 1500 && o.crsf_ch[3] == 1500 && o.crsf_ch[4] == 1900);
        assert(!o.kill_latched && o.reason != ModeReason::LINK_LOSS_DISARM);
        o = r.step(800);
        assert(o.armed && o.rc_hold);
        o = r.step(801);  // STAGE2: DISARM like before, but WITHOUT latching kill
        assert(!o.armed && !o.rc_hold && o.rc_stage == RcLinkStage::DISARM);
        assert(o.reason == ModeReason::LINK_LOSS_DISARM && !o.kill_latched);
        assert(o.crsf_ch[2] == 1000 && o.crsf_ch[4] == 1000);
        o = r.step(0);  // RC is back; the throttle stick is still mid -> no re-arm
        assert(!o.armed);
        r.pin.raw_ch[2] = 1000;  // ARM switch is still up and the stick is low: NO re-arm by level any more (ARM edge, test 21)
        o = r.step(0);
        assert(!o.armed && !o.kill_latched);
        r.pin.raw_ch[4] = 1000;  // ARM switch low, then up again: re-arms (no KILL reset needed)
        o = r.step(0);
        r.pin.raw_ch[4] = 1900;
        o = r.step(0);
        assert(o.armed && !o.kill_latched);

        Rig q;  // a single 900 ms silence from normal flight disarms at once
        q.pin.req_mode = FlightMode::M3_NORMAL;
        q.pin.raw_ch[4] = 1900;
        o = q.step(0);
        o = q.step(0);
        assert(o.armed);
        o = q.step(900);
        assert(!o.armed && o.reason == ModeReason::LINK_LOSS_DISARM && !o.kill_latched);
    }
    std::printf("[PASS] 13. Failsafe thresholds: 170/200 ms normal, 201..800 ms STAGE1 hold, >800 ms DISARM (no kill latch)\n");

    // 14. M3 STAGE1: throttle slides down 150 us/s from the CURRENT value, floor = motor idle, never upwards;
    //     returning after 500 ms resumes through the normal 1200 us/s slew (no jump)
    {
        Rig r;
        r.pin.req_mode = FlightMode::M3_NORMAL;
        r.pin.raw_ch[4] = 1900;
        ModeStepOutput o = r.step(0);
        o = r.step(0);
        r.pin.raw_ch[0] = 1700;
        r.pin.raw_ch[2] = 1500;
        for (int i = 0; i < 80; ++i) o = r.step(0);
        const uint16_t cruise = o.crsf_ch[2];
        assert(cruise >= 1460 && cruise <= 1465);

        uint16_t prev = cruise;
        for (uint32_t sil = 220; sil <= 500; sil += 20) {  // 15 ticks = 300 ms inside a 500 ms outage
            o = r.step(sil);
            assert(o.armed && o.rc_hold && o.crsf_ch[0] == 1500 && o.crsf_ch[4] == 1900);
            assert(o.crsf_ch[2] <= prev && prev - o.crsf_ch[2] <= 4);  // 150 us/s = 3 us per 20 ms tick (+1 rounding)
            prev = o.crsf_ch[2];
        }
        const int slid = static_cast<int>(cruise) - static_cast<int>(prev);
        assert(slid >= 43 && slid <= 47);  // 15 ticks * 3 us = 45 us

        o = r.step(0);  // link back: continues from the slid-down value, climbs at most 24 us/tick, sticks live at once
        assert(!o.rc_hold && o.armed && o.rc_stage == RcLinkStage::OK && o.crsf_ch[0] > 1500);
        assert(o.crsf_ch[2] >= prev && o.crsf_ch[2] - prev <= 25);
        uint16_t last = o.crsf_ch[2];
        for (int i = 0; i < 6; ++i) {
            o = r.step(0);
            assert(o.crsf_ch[2] >= last && o.crsf_ch[2] - last <= 25);
            last = o.crsf_ch[2];
        }
        assert(last == cruise);  // back to the pilot's throttle

        // Floor: with the throttle only a few us above idle (1090) the slide stops AT idle
        Rig low;
        low.pin.req_mode = FlightMode::M3_NORMAL;
        low.pin.raw_ch[4] = 1900;
        o = low.step(0);
        o = low.step(0);
        low.pin.raw_ch[2] = 1109;  // -> ~1094 us
        for (int i = 0; i < 40; ++i) o = low.step(0);
        assert(o.crsf_ch[2] > 1090 && o.crsf_ch[2] < 1100);
        prev = o.crsf_ch[2];
        for (uint32_t sil = 220; sil <= 700; sil += 20) {
            o = low.step(sil);
            assert(o.rc_hold && o.crsf_ch[2] <= prev && o.crsf_ch[2] >= 1090);
            prev = o.crsf_ch[2];
        }
        assert(prev == 1090);

        // Below idle (armed at throttle 1000) the hold never RAISES the throttle to idle
        Rig zero;
        zero.pin.req_mode = FlightMode::M3_NORMAL;
        zero.pin.raw_ch[4] = 1900;
        o = zero.step(0);
        o = zero.step(0);
        assert(o.armed && o.crsf_ch[2] == 1000);
        for (uint32_t sil = 220; sil <= 500; sil += 20) {
            o = zero.step(sil);
            assert(o.rc_hold && o.crsf_ch[2] == 1000);
        }
    }
    std::printf("[PASS] 14. M3 hold: -150 us/s from the current throttle, floor idle 1090, never up; 500 ms outage resumes smoothly\n");

    // 15. M1 STAGE1 (calibrated hover 1300): AltitudeHold holds the height measured when STAGE1 began
    {
        Rig r;
        r.pin.req_mode = FlightMode::M1_HOVER;
        r.pin.flags = kRcFlagSetHoverPwm;
        r.pin.hover_cal_pwm = 1300;
        ModeStepOutput o = r.step(0);
        assert(o.active_mode == FlightMode::M1_HOVER);
        r.pin.flags = 0;
        r.pin.raw_ch[4] = 1900;
        r.pin.raw_ch[2] = 1000;
        o = r.step(0);
        assert(o.armed && o.active_mode == FlightMode::M1_HOVER);
        r.pin.target_alt_mm = 500;
        for (int i = 0; i < 40; ++i) o = r.step(0);
        assert(o.target_height_mm == 500);
        // The craft drifts up to 0.65 m (1 cm per tick: a bigger jump would be rejected as ABRUPT_RANGE_JUMP)
        // while the pilot's target stays 0.50 m.
        for (int i = 1; i <= 15; ++i) {
            r.slant_m = 0.482f + 0.01f * static_cast<float>(i);
            o = r.step(0);
            assert(!o.alt_fail_hold && o.active_mode == FlightMode::M1_HOVER);
        }
        for (int i = 0; i < 10; ++i) o = r.step(0);
        assert(std::abs(static_cast<int>(o.computed_height_mm) - 650) <= 2 && o.target_height_mm == 500);
        r.pin.raw_ch[0] = 1650;  // sticks go stale with deflection; they must be ignored in STAGE1
        r.pin.raw_ch[1] = 1400;
        r.pin.raw_ch[3] = 1600;
        uint16_t prev = o.crsf_ch[2];
        float drift = 0.0f;
        for (uint32_t sil = 220; sil <= 700; sil += 20) {
            drift += 0.003f;  // the craft keeps climbing (3 mm/tick) while RC is down: the latch must not follow
            r.slant_m = 0.632f + drift;
            o = r.step(sil);
            assert(o.armed && o.rc_hold && o.active_mode == FlightMode::M1_HOVER);
            assert(o.target_height_mm == 650);  // latched at STAGE1 start, not the pilot's 500 and not the live height
            assert(o.crsf_ch[0] == 1500 && o.crsf_ch[1] == 1500 && o.crsf_ch[3] == 1500 && o.crsf_ch[4] == 1900);
            assert(std::abs(static_cast<int>(o.crsf_ch[2]) - static_cast<int>(prev)) <= 4);  // AltitudeHold slew
            prev = o.crsf_ch[2];
        }
        assert(o.computed_height_mm > 700);  // it really did climb during the hold (target stayed at 650)
        o = r.step(0);  // back: the pilot's target again, throttle continuous
        assert(!o.rc_hold && o.armed && o.target_height_mm == 500);
        assert(std::abs(static_cast<int>(o.crsf_ch[2]) - static_cast<int>(prev)) <= 4);
    }
    std::printf("[PASS] 15. M1 hold: height latched at STAGE1 start (650 mm, not the pilot's 500), R/P/Y centred, throttle continuous\n");

    // 16. M4 STAGE1: slide down; on return a ramp (M4 is otherwise an unslewed pass-through) instead of a jump
    {
        Rig r;
        r.pin.req_mode = FlightMode::M3_NORMAL;
        r.pin.raw_ch[4] = 1900;
        ModeStepOutput o = r.step(0);
        o = r.step(0);
        r.pin.req_mode = FlightMode::M4_UNLIMITED;
        r.pin.flags = kRcFlagM4UnlockCombo;
        o = r.step(0);
        assert(o.armed && o.active_mode == FlightMode::M4_UNLIMITED);
        r.pin.raw_ch[2] = 1600;
        o = r.step(0);
        assert(o.crsf_ch[2] == 1600);  // M4 passes the stick straight through
        uint16_t prev = 1600;
        for (uint32_t sil = 220; sil <= 700; sil += 20) {  // 25 ticks * 3 us = 75 us
            o = r.step(sil);
            assert(o.rc_hold && o.active_mode == FlightMode::M4_UNLIMITED);
            assert(o.crsf_ch[0] == 1500 && o.crsf_ch[1] == 1500 && o.crsf_ch[3] == 1500);
            assert(o.crsf_ch[2] <= prev && prev - o.crsf_ch[2] <= 4);
            prev = o.crsf_ch[2];
        }
        assert(prev >= 1523 && prev <= 1527);
        r.pin.raw_ch[2] = 1900;  // the stick moved while RC was down
        int ticks = 0;
        do {
            o = r.step(0);
            ++ticks;
            assert(!o.rc_hold && o.crsf_ch[2] > prev && o.crsf_ch[2] - prev <= 25);
            prev = o.crsf_ch[2];
        } while (prev != 1900 && ticks < 40);
        assert(prev == 1900 && ticks >= 15);  // ~375 us at 24 us/tick, not one jump
        r.pin.raw_ch[2] = 1200;               // ramp is over: plain pass-through again
        o = r.step(0);
        assert(o.crsf_ch[2] == 1200);
    }
    std::printf("[PASS] 16. M4 hold: slide down, then a 24 us/tick ramp on return (no throttle jump), pass-through afterwards\n");

    // 17. KILL and >60 deg tilt stay INSTANT during STAGE1
    {
        Rig r;
        r.pin.req_mode = FlightMode::M3_NORMAL;
        r.pin.raw_ch[4] = 1900;
        ModeStepOutput o = r.step(0);
        o = r.step(0);
        r.pin.raw_ch[2] = 1400;
        for (int i = 0; i < 30; ++i) o = r.step(0);
        o = r.step(300);
        assert(o.armed && o.rc_hold);
        r.pin.flags = kRcFlagKill;
        o = r.step(300);
        assert(!o.armed && !o.rc_hold && o.kill_latched && o.reason == ModeReason::KILL_SWITCH);
        assert(o.crsf_ch[2] == 1000 && o.crsf_ch[4] == 1000);

        Rig t2;
        t2.pin.req_mode = FlightMode::M3_NORMAL;
        t2.pin.raw_ch[4] = 1900;
        o = t2.step(0);
        o = t2.step(0);
        t2.pin.raw_ch[2] = 1400;
        for (int i = 0; i < 30; ++i) o = t2.step(0);
        o = t2.step(300);
        assert(o.armed && o.rc_hold);
        t2.att = AttitudeFeedback{65.0f, 0.0f, true};
        o = t2.step(300);
        assert(!o.armed && o.kill_latched && o.reason == ModeReason::TILT_OVER_60_DISARM);
        t2.att = AttitudeFeedback{0.0f, 0.0f, true};
        t2.pin.raw_ch[4] = 1000;  // ARM low + throttle low would clear the latch on a healthy link ...
        t2.pin.raw_ch[2] = 1000;
        o = t2.step(300);         // ... but not while RC is merely in STAGE1
        assert(!o.armed && o.kill_latched);
        o = t2.step(0);
        assert(!o.armed && !o.kill_latched);
    }
    std::printf("[PASS] 17. KILL and >60 deg tilt are instant inside STAGE1 (kill latched, as before)\n");

    // 18. STAGE1 while DISARMED: stale ARM switch / mode request are ignored (no arming on a degraded link)
    {
        Rig r;
        r.pin.req_mode = FlightMode::M3_NORMAL;
        r.pin.raw_ch[4] = 1900;
        r.pin.raw_ch[2] = 1000;
        ModeStepOutput o = r.step(300);
        assert(!o.armed && !o.rc_hold && o.rc_stage == RcLinkStage::HOLD);
        assert(o.active_mode == FlightMode::M0_SENSORS && o.crsf_ch[2] == 1000 && o.crsf_ch[4] == 1000);
        o = r.step(500);
        assert(!o.armed && o.active_mode == FlightMode::M0_SENSORS);
        o = r.step(0);  // healthy RC: the mode request and the ARM switch take effect in the same tick
        assert(o.armed && o.active_mode == FlightMode::M3_NORMAL && o.rc_stage == RcLinkStage::OK);

        // Already in M3, disarmed, ARM switch just flipped up (stale in STAGE1): must NOT arm until RC is healthy
        Rig q;
        q.pin.req_mode = FlightMode::M3_NORMAL;
        q.pin.raw_ch[4] = 1000;
        for (int i = 0; i < 5; ++i) o = q.step(0);
        assert(!o.armed && o.active_mode == FlightMode::M3_NORMAL);
        q.pin.raw_ch[4] = 1900;
        for (uint32_t sil = 220; sil <= 600; sil += 20) {
            o = q.step(sil);
            assert(!o.armed && !o.rc_hold && o.crsf_ch[2] == 1000 && o.crsf_ch[4] == 1000);
        }
        o = q.step(0);
        assert(o.armed && o.rc_stage == RcLinkStage::OK);
    }
    std::printf("[PASS] 18. STAGE1 while disarmed: no arming, no mode change until RC is healthy again\n");

    // 19. M5 AUTO armed: STAGE1 holds the height, ignores the AUTO lease and the mode state; the
    //     expired lease is handled normally (M2 handover) once RC is back
    {
        Rig r;
        r.fresh_lease = true;
        r.pin.req_mode = FlightMode::M1_HOVER;
        r.pin.flags = kRcFlagSetHoverPwm | kRcFlagEnableAuto;
        r.pin.hover_cal_pwm = 1300;
        ModeStepOutput o = r.step(0);
        assert(o.active_mode == FlightMode::M1_HOVER);
        r.pin.flags = kRcFlagEnableAuto;
        r.pin.raw_ch[4] = 1900;
        r.pin.raw_ch[2] = 1000;
        for (int i = 0; i < 20; ++i) o = r.step(0);
        assert(o.armed && o.active_mode == FlightMode::M1_HOVER);
        r.pin.req_mode = FlightMode::M5_AUTO;
        o = r.step(0);
        o = r.step(0);
        assert(o.active_mode == FlightMode::M5_AUTO && o.crsf_ch[0] == 1560);  // AUTO setpoint is applied
        r.fresh_lease = false;  // the Pi stops too; its lease would expire within 30 ms
        for (uint32_t sil = 220; sil <= 500; sil += 20) {
            o = r.step(sil);
            assert(o.armed && o.rc_hold && o.active_mode == FlightMode::M5_AUTO);
            assert(o.crsf_ch[0] == 1500 && o.crsf_ch[1] == 1500 && o.crsf_ch[3] == 1500);
            assert(o.target_height_mm == 500);
        }
        r.pin.raw_ch[0] = 1750;  // deflected sticks in STAGE1 data must not trigger the stick override
        o = r.step(520);
        assert(o.armed && o.rc_hold && o.active_mode == FlightMode::M5_AUTO && o.crsf_ch[0] == 1500);
        r.pin.raw_ch[0] = 1500;
        o = r.step(0);
        assert(!o.rc_hold && o.active_mode == FlightMode::M2_CALM && o.reason == ModeReason::AUTO_LEASE_EXPIRED);
    }
    std::printf("[PASS] 19. M5 hold: mode and AUTO lease frozen, height held, lease expiry handled after RC returns\n");

    // 20. A STAGE1 episode that ends is invisible afterwards: repeating it gives the same result (no latched state)
    {
        Rig r;
        r.pin.req_mode = FlightMode::M3_NORMAL;
        r.pin.raw_ch[4] = 1900;
        ModeStepOutput o = r.step(0);
        o = r.step(0);
        r.pin.raw_ch[2] = 1500;
        for (int i = 0; i < 60; ++i) o = r.step(0);
        const uint16_t cruise = o.crsf_ch[2];
        for (int round = 0; round < 3; ++round) {
            for (uint32_t sil = 220; sil <= 400; sil += 20) o = r.step(sil);
            assert(o.rc_hold && o.crsf_ch[2] < cruise);
            for (int i = 0; i < 12; ++i) o = r.step(0);
            assert(!o.rc_hold && o.armed && o.crsf_ch[2] == cruise);
        }
    }
    std::printf("[PASS] 20. Repeated STAGE1 episodes leave no residue (throttle returns to the pilot's value every time)\n");


    // ======================= ARM edge: after a disarm that was not the pilot's, ARM needs a low -> high edge =======================
    auto arm_in_m3 = [](Rig& r) {  // M3, ARM high, throttle low -> armed
        r.pin.req_mode = FlightMode::M3_NORMAL;
        r.pin.raw_ch[4] = 1900;
        r.pin.raw_ch[2] = 1000;
        ModeStepOutput o = r.step(0);
        o = r.step(0);
        assert(o.armed && o.active_mode == FlightMode::M3_NORMAL);
        return o;
    };

    // 21. STAGE2, then RC returns with ARM still HIGH and the throttle low: the craft stays disarmed (no re-arm by
    //     level) until ARM is seen below 1300 on a healthy-RC tick; only then does ARM >= 1700 arm it again
    {
        Rig r;
        ModeStepOutput o = arm_in_m3(r);
        o = r.step(801);  // STAGE2
        assert(!o.armed && o.reason == ModeReason::LINK_LOSS_DISARM && !o.kill_latched);
        for (int i = 0; i < 100; ++i) {  // RC is back, ARM high, throttle low: 2 s of ticks, never armed
            o = r.step(0);
            assert(!o.armed && o.crsf_ch[4] == 1000 && o.crsf_ch[2] == 1000 && !o.kill_latched);
        }
        r.pin.raw_ch[4] = 1500;  // the 1300..1700 dead zone is not "low"
        for (int i = 0; i < 5; ++i) { o = r.step(0); assert(!o.armed); }
        r.pin.raw_ch[4] = 1900;
        o = r.step(0);
        assert(!o.armed);
        r.pin.raw_ch[4] = 1300;  // exactly 1300 is not below 1300
        o = r.step(0);
        r.pin.raw_ch[4] = 1900;
        o = r.step(0);
        assert(!o.armed);
        r.pin.raw_ch[4] = 1299;  // the edge: one low tick
        o = r.step(0);
        assert(!o.armed);
        r.pin.raw_ch[2] = 1500;  // edge seen, but the throttle stick is mid: the old throttle rule still holds
        r.pin.raw_ch[4] = 1900;
        o = r.step(0);
        assert(!o.armed);
        r.pin.raw_ch[2] = 1000;
        o = r.step(0);
        assert(o.armed && o.reason == ModeReason::USER_REQ);

        Rig q;  // a LOW ARM value that arrives while the RC is NOT healthy (STAGE2, STAGE1 stale) is not the edge
        arm_in_m3(q);
        o = q.step(801);
        assert(!o.armed);
        q.pin.raw_ch[4] = 1000;
        o = q.step(900);  // STAGE2 again
        o = q.step(300);  // STAGE1 (stale values)
        assert(!o.armed && !o.rc_hold);
        q.pin.raw_ch[4] = 1900;
        o = q.step(0);
        assert(!o.armed);
        q.pin.raw_ch[4] = 1000;  // the first low tick on a healthy link
        o = q.step(0);
        q.pin.raw_ch[4] = 1900;
        o = q.step(0);
        assert(o.armed);
    }
    {   // a low ARM seen while the craft sits in M0 SENSORS is a genuine edge too (it may change mode there)
        Rig r;
        ModeStepOutput o = arm_in_m3(r);
        o = r.step(801);
        assert(!o.armed);
        r.pin.req_mode = FlightMode::M0_SENSORS;
        r.pin.raw_ch[4] = 1000;
        o = r.step(0);
        assert(!o.armed && o.active_mode == FlightMode::M0_SENSORS);
        r.pin.req_mode = FlightMode::M3_NORMAL;
        r.pin.raw_ch[4] = 1900;
        o = r.step(0);
        assert(o.armed && o.active_mode == FlightMode::M3_NORMAL);
    }
    std::printf("[PASS] 21. STAGE2 then RC back with ARM still high: stays disarmed until ARM < 1300 then >= 1700 (stale lows do not count)\n");

    // 22. A PILOT disarm (ARM switch below 1700) does not need an edge: ARM high again re-arms at once
    {
        Rig r;
        ModeStepOutput o = arm_in_m3(r);
        r.pin.raw_ch[4] = 1000;
        o = r.step(0);
        assert(!o.armed && o.reason == ModeReason::USER_REQ);
        r.pin.raw_ch[4] = 1900;
        o = r.step(0);
        assert(o.armed && o.crsf_ch[4] == 1900);
        r.pin.raw_ch[4] = 1500;  // through the dead zone
        o = r.step(0);
        assert(!o.armed);
        r.pin.raw_ch[4] = 1900;
        o = r.step(0);
        assert(o.armed);
    }
    std::printf("[PASS] 22. Pilot disarm -> ARM high re-arms immediately (no regression)\n");

    // 23. STAGE1 (RC HOLD) and its return keep the craft armed and need no edge, even with stale ARM values
    {
        Rig r;
        ModeStepOutput o = arm_in_m3(r);
        r.pin.raw_ch[2] = 1400;
        for (int i = 0; i < 20; ++i) o = r.step(0);
        for (uint32_t sil = 220; sil <= 800; sil += 20) {
            r.pin.raw_ch[4] = (sil > 500) ? 1000 : 1900;  // a stale LOW ARM during the hold must not disarm
            o = r.step(sil);
            assert(o.armed && o.rc_hold);
        }
        r.pin.raw_ch[4] = 1900;
        o = r.step(0);
        assert(o.armed && !o.rc_hold && o.crsf_ch[4] == 1900);
        for (int i = 0; i < 10; ++i) { o = r.step(0); assert(o.armed); }
    }
    std::printf("[PASS] 23. STAGE1 hold and return keep the craft armed with no ARM edge needed\n");

    // 24. KILL and >60 deg tilt: still disarm at once, and the ARM edge is enforced after them as well
    {
        Rig r;
        ModeStepOutput o = arm_in_m3(r);
        r.pin.flags = kRcFlagKill;
        o = r.step(0);
        assert(!o.armed && o.kill_latched && o.reason == ModeReason::KILL_SWITCH);
        r.pin.flags = 0;
        for (int i = 0; i < 20; ++i) { o = r.step(0); assert(!o.armed && o.kill_latched); }  // ARM still high
        r.pin.raw_ch[4] = 1000;
        o = r.step(0);
        assert(!o.armed && !o.kill_latched);
        r.pin.raw_ch[4] = 1900;
        o = r.step(0);
        assert(o.armed);

        Rig q;
        arm_in_m3(q);
        q.att = AttitudeFeedback{70.0f, 0.0f, true};
        o = q.step(0);
        assert(!o.armed && o.kill_latched && o.reason == ModeReason::TILT_OVER_60_DISARM);
        q.att = AttitudeFeedback{0.0f, 0.0f, true};
        for (int i = 0; i < 20; ++i) { o = q.step(0); assert(!o.armed && o.kill_latched); }
        q.pin.raw_ch[4] = 1000;
        o = q.step(0);
        assert(!o.armed && !o.kill_latched);
        q.pin.raw_ch[4] = 1900;
        o = q.step(0);
        assert(o.armed);

        // KILL during STAGE1: instant as before; STAGE2 later does not change that
        Rig k;
        arm_in_m3(k);
        o = k.step(300);
        assert(o.armed && o.rc_hold);
        k.pin.flags = kRcFlagKill;
        o = k.step(300);
        assert(!o.armed && o.kill_latched);
    }
    std::printf("[PASS] 24. KILL and tilt > 60 deg: instant disarm; ARM must go low before the craft arms again\n");

    // 25. The M1 / M2 arming branch (calibrated hover + valid altimeter) is gated by the same ARM edge
    for (const FlightMode m : {FlightMode::M1_HOVER, FlightMode::M2_CALM}) {
        Rig r;
        r.pin.req_mode = m;
        r.pin.flags = kRcFlagSetHoverPwm;
        r.pin.hover_cal_pwm = 1300;
        ModeStepOutput o = r.step(0);
        assert(o.active_mode == m);
        r.pin.flags = 0;
        r.pin.raw_ch[4] = 1900;
        r.pin.raw_ch[2] = 1000;
        o = r.step(0);
        assert(o.armed && o.active_mode == m);
        for (int i = 0; i < 30; ++i) o = r.step(0);
        assert(o.armed);
        o = r.step(801);  // STAGE2
        assert(!o.armed && o.reason == ModeReason::LINK_LOSS_DISARM);
        for (int i = 0; i < 50; ++i) {  // healthy altimeter, calibrated hover, ARM high, throttle low
            o = r.step(0);
            assert(!o.armed && o.active_mode == m);
        }
        r.pin.raw_ch[4] = 1000;
        o = r.step(0);
        assert(!o.armed);
        r.pin.raw_ch[4] = 1900;
        o = r.step(0);
        assert(o.armed && o.active_mode == m && o.reason == ModeReason::USER_REQ);
    }
    std::printf("[PASS] 25. M1 and M2 arming is gated by the ARM edge after STAGE2 as well\n");

    // 26. Consequence of setting the latch in force_disarm(): before the first RC packet every tick is STAGE2
    //     (silence = 0xFFFFFFFF), so a fresh boot also needs a low ARM tick; a first packet with ARM high does not arm
    {
        Rig r;
        r.pin.req_mode = FlightMode::M3_NORMAL;
        r.pin.raw_ch[4] = 1900;
        ModeStepOutput o;
        for (int i = 0; i < 10; ++i) { o = r.step(0xFFFFFFFFu); assert(!o.armed && o.rc_stage == RcLinkStage::DISARM); }
        for (int i = 0; i < 10; ++i) { o = r.step(0); assert(!o.armed); }
        r.pin.raw_ch[4] = 1000;
        o = r.step(0);
        r.pin.raw_ch[4] = 1900;
        o = r.step(0);
        assert(o.armed);
    }
    std::printf("[PASS] 26. Boot: the first packets with ARM already high do not arm; a low ARM tick is needed first\n");


    // ---- 27-32: HoverEstimator (the sender's `h` key needs a STEADY >= 2 s window) -------------------------------------
    // 27. The window: nothing before 2 s, the mean of the throttle after it; each criterion breaks the run on its own
    {
        HoverEstimator he;
        auto feed = [&](HoverEstimator& e, int ticks, float h, float cosv, float vz, float thr, bool valid = true, float dt = 0.02f) {
            for (int i = 0; i < ticks; ++i) e.update(valid, h, cosv, vz, thr, dt);
        };
        feed(he, 100, 0.5f, 1.0f, 0.0f, 1500.0f);                 // 99 intervals = 1.98 s
        assert(he.pwm() == 0 && he.samples() == 0);               // NOT yet: the old EMA published after the very first tick
        feed(he, 2, 0.5f, 1.0f, 0.0f, 1500.0f);
        assert(he.pwm() == 1500 && he.samples() == 102);
        // boundaries: inclusive 0.25 / 1.0 m and 1120 us, strict |vz| < 0.08 and spread < 20
        HoverEstimator lo;  feed(lo, 120, 0.25f, 1.0f, 0.079f, 1120.0f);  assert(lo.pwm() == 1120);
        HoverEstimator hi;  feed(hi, 120, 1.0f, 0.85f, -0.079f, 1600.0f); assert(hi.pwm() == 1600);
        // every violation, applied to every tick, never yields an estimate
        HoverEstimator a;   feed(a, 300, 0.24f, 1.0f, 0.0f, 1500.0f);         assert(a.pwm() == 0);   // too low (ground effect)
        HoverEstimator b;   feed(b, 300, 1.01f, 1.0f, 0.0f, 1500.0f);         assert(b.pwm() == 0);   // too high
        HoverEstimator c;   feed(c, 300, 0.5f, 1.0f, 0.08f, 1500.0f);         assert(c.pwm() == 0);   // |vz| == 0.08 is not < 0.08
        HoverEstimator d;   feed(d, 300, 0.5f, 1.0f, -0.09f, 1500.0f);        assert(d.pwm() == 0);   // descending
        HoverEstimator e;   feed(e, 300, 0.5f, 0.84f, 0.0f, 1500.0f);         assert(e.pwm() == 0);   // tilted
        HoverEstimator f;   feed(f, 300, 0.5f, 1.0f, 0.0f, 1119.0f);          assert(f.pwm() == 0);   // below 1120 us
        HoverEstimator g;   feed(g, 300, 0.5f, 1.0f, 0.0f, 1500.0f, false);   assert(g.pwm() == 0);   // invalid sample
        HoverEstimator h;   feed(h, 300, 0.5f, 1.0f, 0.0f, 1500.0f, true, 0.11f); assert(h.pwm() == 0); // loop gap > 100 ms
        HoverEstimator n;   feed(n, 300, NAN, 1.0f, 0.0f, 1500.0f);           assert(n.pwm() == 0);   // garbage
        // one bad tick in the middle restarts the 2 s
        // the run time is the REAL time (dt), not a tick count: 44 ticks of 40 ms = 1.72 s, 52 ticks = 2.04 s
        HoverEstimator slow;
        feed(slow, 44, 0.5f, 1.0f, 0.0f, 1500.0f, true, 0.04f);
        assert(slow.pwm() == 0);
        feed(slow, 8, 0.5f, 1.0f, 0.0f, 1500.0f, true, 0.04f);
        assert(slow.pwm() == 1500);
        HoverEstimator r;
        feed(r, 90, 0.5f, 1.0f, 0.0f, 1500.0f);
        r.update(true, 0.5f, 1.0f, 0.2f, 1500.0f, 0.02f);          // a vz spike
        feed(r, 90, 0.5f, 1.0f, 0.0f, 1500.0f);
        assert(r.pwm() == 0);                                       // 90 + 90 ticks, but never 100 in a row
        feed(r, 15, 0.5f, 1.0f, 0.0f, 1500.0f);
        assert(r.pwm() == 1500);
    }
    std::printf("[PASS] 27. HoverEstimator: >= 2 s steady window, every criterion breaks it, bounds inclusive/strict as specified\n");

    // 28. Throttle spread < 20 us over the WHOLE run; a violation restarts the run AT that tick (no mixing of old samples)
    {
        auto feed = [](HoverEstimator& e, int ticks, float thr) { for (int i = 0; i < ticks; ++i) e.update(true, 0.5f, 1.0f, 0.0f, thr, 0.02f); };
        HoverEstimator a;                                           // 1500 / 1519: spread 19 -> valid, mean of the real samples
        for (int i = 0; i < 120; ++i) a.update(true, 0.5f, 1.0f, 0.0f, (i % 2) ? 1519.0f : 1500.0f, 0.02f);
        assert(a.pwm() == 1510 || a.pwm() == 1509);
        HoverEstimator b;                                           // 1500 / 1520: spread 20 -> restarts every other tick, never valid
        for (int i = 0; i < 600; ++i) b.update(true, 0.5f, 1.0f, 0.0f, (i % 2) ? 1520.0f : 1500.0f, 0.02f);
        assert(b.pwm() == 0);
        HoverEstimator c;                                           // 1.5 s at 1500, then a step to 1525: the estimate is 1525 only
        feed(c, 75, 1500.0f);
        feed(c, 60, 1525.0f);
        assert(c.pwm() == 0);                                       // 1.18 s after the step: not valid yet
        feed(c, 50, 1525.0f);
        assert(c.pwm() == 1525);                                    // never a blend with the 1500 samples
        HoverEstimator d;                                           // slow drift: 1 us per 0.1 s -> the spread passes 20 after 2 s
        for (int i = 0; i < 400; ++i) d.update(true, 0.5f, 1.0f, 0.0f, 1500.0f + 0.2f * static_cast<float>(i), 0.02f);
        assert(d.pwm() == 0 || d.run_seconds() < 2.2f);             // a run that grows past a 20 us band is cut, not averaged
    }
    std::printf("[PASS] 28. HoverEstimator: spread < 20 us over the run; a violation restarts the run at that tick\n");

    // 29. Hold time (our choice, 5 s) after the window broke, refresh by a new window, reset() clears at once
    {
        HoverEstimator he;
        for (int i = 0; i < 110; ++i) he.update(true, 0.5f, 1.0f, 0.0f, 1500.0f, 0.02f);
        assert(he.pwm() == 1500);
        for (int i = 0; i < 245; ++i) he.update(true, 0.5f, 1.0f, 0.3f, 1500.0f, 0.02f);   // 4.9 s of vz = 0.3
        assert(he.pwm() == 1500);                                   // still published
        for (int i = 0; i < 10; ++i) he.update(true, 0.5f, 1.0f, 0.3f, 1500.0f, 0.02f);   // 5.1 s
        assert(he.pwm() == 0 && he.samples() == 0);
        for (int i = 0; i < 110; ++i) he.update(true, 0.5f, 1.0f, 0.0f, 1480.0f, 0.02f);
        assert(he.pwm() == 1480);
        he.reset();
        assert(he.pwm() == 0 && he.samples() == 0 && he.run_seconds() == 0.0f);
        // the hold timer also runs while the conditions are fine but the run keeps restarting (throttle jitter >= 20 us)
        for (int i = 0; i < 110; ++i) he.update(true, 0.5f, 1.0f, 0.0f, 1500.0f, 0.02f);
        assert(he.pwm() == 1500);
        for (int i = 0; i < 245; ++i) he.update(true, 0.5f, 1.0f, 0.0f, (i % 2) ? 1530.0f : 1500.0f, 0.02f);
        assert(he.pwm() == 1500);                                   // 4.9 s
        for (int i = 0; i < 10; ++i) he.update(true, 0.5f, 1.0f, 0.0f, (i % 2) ? 1530.0f : 1500.0f, 0.02f);
        assert(he.pwm() == 0);                                      // 5.1 s: expired although every tick was otherwise fine
        // a garbage dt must not freeze the hold timer (NaN would never compare greater than hold_s)
        for (int i = 0; i < 110; ++i) he.update(true, 0.5f, 1.0f, 0.0f, 1500.0f, 0.02f);
        assert(he.pwm() == 1500);
        for (int i = 0; i < 300; ++i) he.update(true, 0.5f, 1.0f, 0.0f, 1500.0f, NAN);
        assert(he.pwm() == 0);
        he.reset();
        // a new window completing inside the hold time replaces the old estimate
        for (int i = 0; i < 110; ++i) he.update(true, 0.5f, 1.0f, 0.0f, 1500.0f, 0.02f);
        for (int i = 0; i < 100; ++i) he.update(true, 0.5f, 1.0f, 0.3f, 1500.0f, 0.02f);  // 2 s of drift: held
        assert(he.pwm() == 1500);
        for (int i = 0; i < 110; ++i) he.update(true, 0.5f, 1.0f, 0.0f, 1540.0f, 0.02f);
        assert(he.pwm() == 1540);
    }
    std::printf("[PASS] 29. HoverEstimator: 5 s hold after the window, replaced by a new window, reset() clears at once\n");

    // 30. Through the mode manager: M3, armed, 0.50 m. The estimate is the post-expo throttle command (stick 1500 -> 1462.5)
    {
        Rig r;
        arm_in_m3(r);
        r.pin.raw_ch[2] = 1500;
        ModeStepOutput o;
        int settled = -1, first_valid = -1;                    // tick numbers: the throttle reaches 1462.5 / the estimate appears
        for (int i = 0; i < 200; ++i) {
            o = r.step(0);
            if (settled < 0 && o.crsf_ch[2] >= 1462) settled = i;
            if (first_valid < 0 && o.hover_est_pwm != 0) first_valid = i;
            if (settled < 0) assert(o.hover_est_pwm == 0);      // while the throttle slews (24 us/tick) no run can complete
        }
        assert(settled >= 15 && settled <= 25);                 // 462.5 us at 1200 us/s
        assert(first_valid - settled >= 99 && first_valid - settled <= 102);   // 2.0 s of 20 ms ticks after it settled
        assert((o.hover_est_pwm == 1462 || o.hover_est_pwm == 1463) && o.hover_est_samples > 100);  // the post-expo command 1462.5 (float mean: +-1 us)
        // changing the stick by 15 us keeps the spread under 20 us: the run goes on; by 40 us it restarts
        r.pin.raw_ch[2] = 1515;
        for (int i = 0; i < 20; ++i) o = r.step(0);
        assert(o.hover_est_pwm != 0);
    }
    std::printf("[PASS] 30. M3 armed: the estimate appears ~2 s after the throttle settles and equals the post-expo command\n");

    // 31. The estimate is cleared at once by every non-M3-armed tick: disarm, RC HOLD, KILL, tilt cut-off, leaving M3
    {
        auto settle = [&](Rig& r) {
            arm_in_m3(r);
            r.pin.raw_ch[2] = 1500;
            ModeStepOutput o;
            for (int i = 0; i < 160; ++i) o = r.step(0);
            assert(o.hover_est_pwm != 0);
        };
        {   Rig r; settle(r);                                   // pilot disarm
            r.pin.raw_ch[4] = 1000;
            ModeStepOutput o = r.step(0);
            assert(!o.armed && o.hover_est_pwm == 0 && o.hover_est_samples == 0);
            r.pin.raw_ch[4] = 1900; r.pin.raw_ch[2] = 1000; o = r.step(0); o = r.step(0); assert(o.armed && o.hover_est_pwm == 0); }
        {   Rig r; settle(r);                                   // RC HOLD (STAGE1): cleared; 2 s needed again afterwards
            ModeStepOutput o = r.step(300);
            assert(o.armed && o.rc_hold && o.hover_est_pwm == 0);
            o = r.step(0);
            for (int i = 0; i < 90; ++i) o = r.step(0);
            assert(o.hover_est_pwm == 0);
            for (int i = 0; i < 20; ++i) o = r.step(0);
            assert(o.hover_est_pwm != 0); }
        {   Rig r; settle(r);                                   // KILL
            r.pin.flags = kRcFlagKill;
            ModeStepOutput o = r.step(0);
            assert(!o.armed && o.kill_latched && o.hover_est_pwm == 0 && o.hover_est_samples == 0); }
        {   Rig r; settle(r);                                   // STAGE2
            ModeStepOutput o = r.step(900);
            assert(!o.armed && o.hover_est_pwm == 0); }
        {   Rig r; settle(r);                                   // tilt > 60 deg (the attitude feedback drives the cut-off)
            r.att = AttitudeFeedback{70.0f, 0.0f, true};
            ModeStepOutput o = r.step(0);
            assert(!o.armed && o.hover_est_pwm == 0); }
        {   Rig r; settle(r);                                   // armed in another mode: M4 (more permissive) -> no estimate
            r.pin.req_mode = FlightMode::M4_UNLIMITED;
            r.pin.flags = kRcFlagM4UnlockCombo;
            ModeStepOutput o;
            for (int i = 0; i < 5; ++i) o = r.step(0);
            assert(o.armed && o.active_mode == FlightMode::M4_UNLIMITED && o.hover_est_pwm == 0); }
    }
    std::printf("[PASS] 31. The estimate is cleared at once on disarm / RC HOLD / KILL / STAGE2 / tilt / leaving M3\n");

    // 32. Through the mode manager: height, vz, invalid sample and tilt each keep the estimate from ever appearing
    {
        struct Case { const char* name; float slant; float vz; bool valid; float roll; float dt; };
        const Case cases[] = {
            {"too low (0.218 m)", 0.200f, 0.0f, true, 0.0f, 0.02f},
            {"too high (1.218 m)", 1.200f, 0.0f, true, 0.0f, 0.02f},
            {"climbing 0.20 m/s", 0.482f, 0.20f, true, 0.0f, 0.02f},
            {"vz 0.09 m/s", 0.482f, 0.09f, true, 0.0f, 0.02f},
            {"invalid altitude sample", 0.482f, 0.0f, false, 0.0f, 0.02f},
            {"tilted 40 deg", 0.482f, 0.0f, true, 0.70f, 0.02f},
            {"control loop stalled (dt 0.12 s)", 0.482f, 0.0f, true, 0.0f, 0.12f},
        };
        for (const Case& c : cases) {
            Rig r;
            arm_in_m3(r);
            r.pin.raw_ch[2] = 1500;
            r.slant_m = c.slant; r.vz_mps = c.vz; r.sample_valid = c.valid; r.roll_rad = c.roll; r.dt_s = c.dt;
            ModeStepOutput o;
            for (int i = 0; i < 400; ++i) { o = r.step(0); assert(o.armed && o.active_mode == FlightMode::M3_NORMAL); assert(o.hover_est_pwm == 0); }
            std::printf("    (%s: no estimate in 8 s, as required)\n", c.name);
        }
        // the same flight with 0.079 m/s is accepted
        Rig ok;
        arm_in_m3(ok);
        ok.pin.raw_ch[2] = 1500;
        ok.vz_mps = 0.079f;
        ModeStepOutput o;
        for (int i = 0; i < 200; ++i) o = ok.step(0);
        assert(o.armed && o.hover_est_pwm != 0);
    }
    std::printf("[PASS] 32. Height 0.25-1.0 m, |vz| < 0.08, a valid sample and tilt are all required\n");

    // 33. Wi-Fi TX power cap in flight_pins.hpp: IDF units (0.25 dBm, [8, 84]) and inside the requested 8.5..11 dBm
    {
        const int q = chong_fly::config::kDefaultFlightConfig.wifi_tx_power_qdbm;
        assert(q >= 8 && q <= 84);
        assert(q >= 34 && q <= 44);                             // 8.5 dBm = 34, 11 dBm = 44
        // esp_wifi.h: [34,43] -> an actual 34 (8.5 dBm); the cap must be a value the IDF reports back unchanged
        assert(q == 34);
    }
    std::printf("[PASS] 33. wifi_tx_power_qdbm = 34 (8.5 dBm), within IDF range and the requested 8.5-11 dBm\n");


    // ================= Auto take-off (TAKEOFF): tests 34-48 =================
    auto arm_on_floor = [](Rig& r, bool calibrated_hover = false) {
        // disarmed on the floor (slant 0.040 m -> height 0.058 m); optionally a hover calibration first; then arm in M3, throttle low
        r.slant_m = 0.040f;
        if (calibrated_hover) {
            r.pin.req_mode = FlightMode::M3_NORMAL;
            r.pin.flags = kRcFlagSetHoverPwm;
            r.pin.hover_cal_pwm = 1613;
            r.step(0);
            r.pin.flags = 0;
        }
        r.pin.req_mode = FlightMode::M3_NORMAL;
        r.pin.raw_ch[4] = 1900;
        r.pin.raw_ch[2] = 1000;
        ModeStepOutput o = r.step(0);
        o = r.step(0);
        assert(o.armed && o.active_mode == FlightMode::M3_NORMAL && !o.takeoff);
        return o;
    };
    // sender behaviour: `t` = flag for 10 frames AND req_mode = M1
    auto press_takeoff = [](Rig& r) { r.pin.req_mode = FlightMode::M1_HOVER; r.pin.flags |= kRcFlagTakeoff; };

    // 34. Closed loop: arm in M3 on the floor (NO hover calibration), take-off, hand-off to M1. Over uncertain hover throttle / motor lag:
    //     no AltitudeHold fault, M1 reached, peak < 0.75 m (tether 0.7 m), never back to the floor, NVS untouched, target 0.40 m.
    {
        int runs = 0;
        float worst_peak = 0.0f, worst_min = 9.0f, min_seed_err = 1e9f, max_seed_err = -1e9f;
        for (float H : {1480.0f, 1546.0f, 1587.0f, 1650.0f, 1700.0f}) {
            for (float lag : {0.04f, 0.08f}) {
                for (unsigned seed : {1u, 2u}) {
                    Rig r;
                    Plant pl(H, seed, lag);
                    arm_on_floor(r);
                    press_takeoff(r);
                    bool started = false, completed = false, saw_takeoff_bit = false;
                    float t_complete = 0.0f, min_after = 9.0f;
                    ModeStepOutput o{};
                    for (int i = 0; i < 2250; ++i) {  // 45 s
                        pl.feed(r);
                        o = r.step(0);
                        if (i == 12) r.pin.flags &= static_cast<uint8_t>(~kRcFlagTakeoff);  // the sender stops sending the flag after 10 frames
                        pl.advance(static_cast<float>(o.crsf_ch[2]), r.t, r.dt_s);
                        assert(o.reason != ModeReason::ALT_FAIL_HOLD_1S && o.reason != ModeReason::ALT_FAIL_FALLBACK_M3);
                        assert(o.reason != ModeReason::TAKEOFF_TIMEOUT && o.reason != ModeReason::DENY_TAKEOFF);
                        if (o.reason == ModeReason::TAKEOFF_START) started = true;
                        if (o.takeoff) { saw_takeoff_bit = true; assert(o.active_mode == FlightMode::M3_NORMAL && o.armed); }
                        if (o.reason == ModeReason::TAKEOFF_COMPLETE && !completed) {
                            completed = true;
                            t_complete = r.t;
                            const float seed_us = r.mgr.altitude_hold().hover_pwm();
                            min_seed_err = std::min(min_seed_err, seed_us - H);
                            max_seed_err = std::max(max_seed_err, seed_us - H);
                        }
                        if (completed && r.t > t_complete + 1.0f) min_after = std::min(min_after, pl.z);
                        assert(o.nvs_hover_pwm == 0);  // the seed never reaches NVS
                    }
                    assert(started && completed && saw_takeoff_bit);
                    assert(o.active_mode == FlightMode::M1_HOVER && o.armed && !o.takeoff && !o.alt_fail_hold);
                    assert(o.target_height_mm == 400);
                    assert(pl.peak < 0.75f);
                    assert(min_after > 0.25f);
                    worst_peak = std::max(worst_peak, pl.peak);
                    worst_min = std::min(worst_min, min_after);
                    ++runs;
                }
            }
        }
        std::printf("    (%d closed-loop runs: worst peak %.2f m, worst minimum %.2f m after hand-off, seed - true hover = %+.0f..%+.0f us)\n",
                    runs, worst_peak, worst_min, min_seed_err, max_seed_err);
        assert(std::abs(min_seed_err) < 30.0f && std::abs(max_seed_err) < 30.0f);
    }
    std::printf("[PASS] 34. Closed-loop take-off (hover 1480..1700 us, motor lag 40/80 ms): M1 reached, peak < 0.75 m, no fault, NVS untouched\n");

    // 35. Ramp shape: fast stage to the knee, fine stage after it, ceiling 1750 without a hover_cal / min(1800, cal + 200) with one;
    //     a plant that never lifts -> TAKEOFF_TIMEOUT after 2.5 s at the ceiling, M3, throttle slides down 300 us/s to idle.
    {
        for (bool cal : {false, true}) {
            Rig r;
            arm_on_floor(r, cal);
            press_takeoff(r);
            ModeStepOutput o = r.step(0);
            r.pin.flags &= static_cast<uint8_t>(~kRcFlagTakeoff);
            assert(o.takeoff && o.reason == ModeReason::TAKEOFF_START && o.active_mode == FlightMode::M3_NORMAL);
            assert(o.crsf_ch[2] >= 1090 && o.crsf_ch[2] <= 1105);         // starts at motor idle: 1090 + 600 us/s * 20 ms
            int t_knee = -1, t_cap = -1, t_timeout = -1;
            uint16_t prev = o.crsf_ch[2], at_knee = 0;
            for (int i = 1; i < 700 && t_timeout < 0; ++i) {                   // the altimeter sees nothing but the floor
                o = r.step(0);
                if (o.reason == ModeReason::TAKEOFF_TIMEOUT) { t_timeout = i; break; }
                assert(o.takeoff && o.crsf_ch[2] >= prev);
                const float d = static_cast<float>(o.crsf_ch[2] - prev);
                if (o.crsf_ch[2] < 1395) assert(std::abs(d - 12.0f) <= 1.0f);                // 600 us/s * 20 ms
                else if (o.crsf_ch[2] > 1405 && t_cap < 0) assert(std::abs(d - 1.2f) <= 1.0f);   // 60 us/s * 20 ms
                if (t_knee < 0 && o.crsf_ch[2] >= 1395) { t_knee = i; at_knee = o.crsf_ch[2]; }
                if (t_cap < 0 && o.crsf_ch[2] >= (cal ? 1800 : 1750) - 1) t_cap = i;
                prev = o.crsf_ch[2];
            }
            assert(t_knee > 0 && t_cap > t_knee && t_timeout > t_cap);
            assert(at_knee >= 1395 && at_knee <= 1412);
            // the ceiling: 1750 uncalibrated; 1613 + 200 = 1813 -> min(1800, 1813) = 1800 calibrated
            assert(prev == (cal ? 1800 : 1750) || prev == (cal ? 1799 : 1749));
            assert(std::abs((t_timeout - t_cap) * 0.02f - 2.5f) <= 0.1f);       // 2.5 s at the ceiling
            assert(!o.takeoff && o.active_mode == FlightMode::M3_NORMAL && o.armed);
            // slide down: 300 us/s = 6 us per tick down to idle, M3 stays, no re-trigger while the request / flag stays up
            uint16_t last = o.crsf_ch[2];
            for (int i = 0; i < 200; ++i) {
                o = r.step(0);
                assert(!o.takeoff && o.active_mode == FlightMode::M3_NORMAL && o.armed);
                if (last > 1095) assert(std::abs(static_cast<int>(last) - static_cast<int>(o.crsf_ch[2]) - 6) <= 1);
                assert(o.crsf_ch[2] <= last);
                last = o.crsf_ch[2];
            }
            assert(o.crsf_ch[2] <= 1000 + 0 || o.crsf_ch[2] <= 1090);
            // a NEW request (M3 first, then M1 again = a fresh edge) starts another take-off
            r.pin.req_mode = FlightMode::M3_NORMAL;
            for (int i = 0; i < 3; ++i) o = r.step(0);
            r.pin.req_mode = FlightMode::M1_HOVER;
            o = r.step(0);
            assert(o.takeoff && o.reason == ModeReason::TAKEOFF_START);
        }
    }
    std::printf("[PASS] 35. Ramp 600 -> knee 1400 -> 60 us/s, ceiling 1750 / min(1800, cal+200), timeout 2.5 s, slide 300 us/s, re-request needs a new edge\n");

    // 36. Aborts: stick, tilt > 45, pilot M3, altimeter lost > 0.3 s (0.25 s is tolerated): -> M3, throttle continues then slides, and the
    //     latch ignores the stale M1 request in the air (calibrated NVS hover) until the pilot requests M3
    {
        struct Case { const char* name; ModeReason reason; };
        const Case cases[] = {{"roll stick", ModeReason::TAKEOFF_ABORT_STICKS}, {"tilt 46 deg", ModeReason::TAKEOFF_ABORT_TILT},
                              {"pilot M3", ModeReason::TAKEOFF_ABORT_USER}, {"altimeter lost", ModeReason::TAKEOFF_ABORT_ALT_LOST}};
        for (const Case& c : cases) {
            Rig r;
            arm_on_floor(r, true);                       // stale hover calibration 1613 present (NVS-like)
            press_takeoff(r);
            ModeStepOutput o = r.step(0);
            r.pin.flags &= static_cast<uint8_t>(~kRcFlagTakeoff);
            for (int i = 0; i < 100; ++i) o = r.step(0);  // 2 s of ramp
            assert(o.takeoff);
            const uint16_t thr_before = o.crsf_ch[2];
            assert(thr_before > 1150);
            switch (&c - cases) {
                case 0: r.pin.raw_ch[0] = 1600; break;
                case 1: r.att.roll_deg = 46.0f; break;
                case 2: r.pin.req_mode = FlightMode::M3_NORMAL; break;
                case 3: r.sample_valid = false; for (int i = 0; i < 13; ++i) { o = r.step(0); assert(o.takeoff); } break;  // 0.26 s: tolerated
            }
            o = r.step(0);
            if (&c - cases == 3) { assert(o.takeoff); for (int i = 0; i < 4; ++i) o = r.step(0); }   // 0.34 s: aborts
            if (!(!o.takeoff && o.reason == c.reason && o.active_mode == FlightMode::M3_NORMAL && o.armed)) std::printf("case %s: takeoff=%d reason=%d mode=%d armed=%d\n", c.name, o.takeoff, (int)o.reason, (int)o.active_mode, o.armed);
            assert(!o.takeoff && o.reason == c.reason && o.active_mode == FlightMode::M3_NORMAL && o.armed);
            assert(o.crsf_ch[2] >= thr_before - 12 && o.crsf_ch[2] <= thr_before + 12);   // bumpless: continues from the ramp value
            // restore a calm pilot, but keep the M1 request (the sender still says M1) and lift the craft to 0.5 m
            r.pin.raw_ch[0] = 1500; r.att.roll_deg = 0.0f; r.sample_valid = true; r.slant_m = 0.482f;
            // case 2: the pilot's own request stays M3 (it IS the acknowledgement); the others keep the sender's stale M1 request
            uint16_t last = o.crsf_ch[2];
            for (int i = 0; i < 40; ++i) {
                o = r.step(0);
                assert(o.active_mode == FlightMode::M3_NORMAL);          // M1 is NOT re-engaged by the stale request
                assert(o.crsf_ch[2] <= last && o.crsf_ch[2] >= last - 7); // gentle slide (300 us/s), not the 1200 us/s M3 slew
                last = o.crsf_ch[2];
            }
            r.pin.req_mode = FlightMode::M3_NORMAL;                      // the pilot acknowledges with M3 ...
            for (int i = 0; i < 3; ++i) { o = r.step(0); assert(o.active_mode == FlightMode::M3_NORMAL); }
            r.pin.req_mode = FlightMode::M1_HOVER;                       // ... and may then ask for M1 again (airborne, calibrated)
            o = r.step(0); o = r.step(0);
            assert(o.active_mode == FlightMode::M1_HOVER);
        }
    }
    std::printf("[PASS] 36. Abort by stick / tilt 46 / pilot M3 / altimeter lost -> M3, bumpless, gentle slide, stale M1 request ignored until M3\n");

    // 37. KILL, tilt > 60 deg, ARM low, STAGE1 and STAGE2 during the ramp
    {
        { Rig r; arm_on_floor(r); press_takeoff(r); ModeStepOutput o = r.step(0); r.pin.flags = 0;
          for (int i = 0; i < 50; ++i) o = r.step(0);
          assert(o.takeoff);
          r.pin.flags = kRcFlagKill; o = r.step(0);
          assert(!o.armed && o.kill_latched && !o.takeoff && o.crsf_ch[2] == 1000 && o.reason == ModeReason::KILL_SWITCH); }
        { Rig r; arm_on_floor(r); press_takeoff(r); ModeStepOutput o = r.step(0); r.pin.flags = 0;
          for (int i = 0; i < 50; ++i) o = r.step(0);
          r.att.pitch_deg = -61.0f; o = r.step(0);
          assert(!o.armed && o.kill_latched && !o.takeoff && o.reason == ModeReason::TILT_OVER_60_DISARM); }
        { Rig r; arm_on_floor(r); press_takeoff(r); ModeStepOutput o = r.step(0); r.pin.flags = 0;
          for (int i = 0; i < 50; ++i) o = r.step(0);
          r.pin.raw_ch[4] = 1000; o = r.step(0);                  // ARM low
          assert(!o.armed && !o.takeoff && o.crsf_ch[2] == 1000);
          r.pin.raw_ch[4] = 1900; o = r.step(0); o = r.step(0);
          assert(o.armed && !o.takeoff); }                        // plain re-arm in M3, no take-off by itself
        { Rig r; arm_on_floor(r); press_takeoff(r); ModeStepOutput o = r.step(0); r.pin.flags = 0;
          for (int i = 0; i < 100; ++i) o = r.step(0);
          const uint16_t thr0 = o.crsf_ch[2];
          o = r.step(300);                                          // STAGE1
          assert(o.armed && o.rc_hold && !o.takeoff && o.reason == ModeReason::TAKEOFF_ABORT_RC_HOLD && o.active_mode == FlightMode::M3_NORMAL);
          assert(o.crsf_ch[2] < thr0 && o.crsf_ch[2] >= thr0 - 8);  // STAGE1 slides the current throttle down 150 us/s
          for (int i = 0; i < 5; ++i) o = r.step(300);
          assert(o.crsf_ch[2] < thr0 - 10 && o.crsf_ch[0] == 1500 && o.crsf_ch[1] == 1500);
          o = r.step(801);                                          // STAGE2
          assert(!o.armed && o.reason == ModeReason::LINK_LOSS_DISARM && !o.kill_latched && !o.takeoff); }
    }
    std::printf("[PASS] 37. KILL / tilt > 60 / ARM low / STAGE1 (slides from the ramp value) / STAGE2 handled during the ramp\n");

    // 38. Refusals: nothing starts (DENY_TAKEOFF, throttle stays idle) when the craft is in the air, the throttle stick is up, sticks are off
    //     centre, tilted > 20 deg, RC is degraded, or KILL is latched; a flag held from before arming does not start one either
    {
        struct Case { const char* name; };
        for (int c = 0; c < 6; ++c) {
            Rig r;
            if (c == 5) { r.pin.flags = kRcFlagTakeoff; r.step(0); }   // flag already high while disarmed: the edge is spent
            arm_on_floor(r);
            switch (c) {
                case 0: r.slant_m = 0.482f; break;                      // 0.50 m: not on the floor
                case 1: r.pin.raw_ch[2] = 1200; break;
                case 2: r.pin.raw_ch[3] = 1600; break;
                case 3: r.att.pitch_deg = 25.0f; break;
                case 4: r.sample_valid = false; break;                  // no altimeter reading at all
                default: break;
            }
            if (c != 5) press_takeoff(r);
            ModeStepOutput o = r.step(0);
            for (int i = 0; i < 10; ++i) { o = r.step(0); assert(!o.takeoff); assert(o.crsf_ch[2] <= 1000 + (c == 1 ? 250 : 0)); }
            // in the air (case 0) the flag is refused by the take-off and the M1 request by the existing no-hover-cal rule (that one speaks last)
            if (c != 5 && c != 4) assert(o.reason == ModeReason::DENY_TAKEOFF || (c == 0 && o.reason == ModeReason::DENY_NO_HOVER_CAL));
            assert(o.active_mode == FlightMode::M3_NORMAL);
            if (c == 0 || c == 2 || c == 3) assert(o.crsf_ch[2] == 1000 || c == 1);
        }
        // not armed: the flag does nothing, and does not arm
        Rig r; r.slant_m = 0.040f; r.pin.req_mode = FlightMode::M3_NORMAL; r.step(0);
        press_takeoff(r);
        ModeStepOutput o = r.step(0); o = r.step(0);
        assert(!o.armed && !o.takeoff && o.crsf_ch[2] == 1000);
    }
    std::printf("[PASS] 38. Take-off refused (DENY_TAKEOFF) in the air / throttle up / sticks / tilt / no altimeter / stale flag; not armed -> nothing\n");

    // 39. The M1 request from the floor (path a) starts the take-off WITHOUT the flag, needs no hover calibration, and replaces the
    //     old ALT_FAIL_HOLD path; M2 / M5 requests from the floor are refused; arming IN M1/M2 on the floor is refused (calibrated)
    {
        Rig r;
        arm_on_floor(r);
        r.pin.req_mode = FlightMode::M1_HOVER;
        ModeStepOutput o = r.step(0);
        assert(o.takeoff && o.reason == ModeReason::TAKEOFF_START && o.active_mode == FlightMode::M3_NORMAL);
        Rig r2;
        arm_on_floor(r2, true);                       // calibrated
        r2.pin.req_mode = FlightMode::M2_CALM;
        o = r2.step(0);
        for (int i = 0; i < 100; ++i) { o = r2.step(0); assert(o.active_mode == FlightMode::M3_NORMAL && !o.takeoff && !o.alt_fail_hold); assert(o.crsf_ch[2] == 1000); }
        assert(o.reason == ModeReason::DENY_TAKEOFF);
        // arm in M1 on the floor with a calibration: refused, motors stay at 1000
        Rig r3;
        r3.slant_m = 0.040f;
        r3.pin.req_mode = FlightMode::M3_NORMAL; r3.pin.flags = kRcFlagSetHoverPwm; r3.pin.hover_cal_pwm = 1300; r3.step(0);
        r3.pin.flags = 0; r3.pin.req_mode = FlightMode::M1_HOVER; r3.step(0);
        assert(r3.step(0).active_mode == FlightMode::M1_HOVER);
        r3.pin.raw_ch[4] = 1900; r3.pin.raw_ch[2] = 1000;
        for (int i = 0; i < 20; ++i) { o = r3.step(0); assert(!o.armed && o.crsf_ch[2] == 1000 && o.crsf_ch[4] == 1000); }
        assert(o.reason == ModeReason::DENY_TAKEOFF);
        r3.slant_m = 0.482f;                             // the same switch in the air still arms (unchanged behaviour)
        o = r3.step(0); o = r3.step(0);
        assert(o.armed && o.active_mode == FlightMode::M1_HOVER);
        // the same for M5: a disarmed craft may sit in M5 (the mode survives KILL / disarm; the sender keeps the request), and an arm
        // there on the floor with no lease would run AltitudeHold on the floor (ALT_FAIL_HOLD_1S: hover throttle for 1 s)
        Rig r4;
        r4.slant_m = 0.040f;
        r4.pin.req_mode = FlightMode::M3_NORMAL; r4.pin.flags = kRcFlagSetHoverPwm; r4.pin.hover_cal_pwm = 1300; r4.step(0);
        r4.pin.flags = kRcFlagEnableAuto; r4.pin.req_mode = FlightMode::M5_AUTO; r4.step(0);
        assert(r4.step(0).active_mode == FlightMode::M5_AUTO);
        r4.pin.raw_ch[4] = 1900; r4.pin.raw_ch[2] = 1000;
        for (int i = 0; i < 20; ++i) { o = r4.step(0); assert(!o.armed && o.crsf_ch[2] == 1000 && o.crsf_ch[4] == 1000 && !o.alt_fail_hold); }
        assert(o.reason == ModeReason::DENY_TAKEOFF);
        r4.slant_m = 0.482f;                             // in the air it arms as before (a mid-air re-arm after a failsafe is not blocked)
        o = r4.step(0); o = r4.step(0);
        assert(o.armed);
    }
    std::printf("[PASS] 39. M1 request from the floor starts the take-off (no flag, no hover_cal); M2/M5 and arm-in-M1/M5 on the floor are refused\n");

    // 40. Hand-off details: AltitudeHold seeded with (throttle - 30) in RAM, calibrated flag, NVS value untouched (stale 1613 stays the
    //     persisted value, an uncalibrated craft persists 0), a SET_HOVER during the ramp is ignored, the target is 0.40 m until the pilot's
    //     target moves by >= 30 mm
    {
        for (bool cal : {false, true}) {
            Rig r;
            Plant pl(1587.0f);
            arm_on_floor(r, cal);
            press_takeoff(r);
            ModeStepOutput o{};
            bool done = false, ignored_set_hover = false;
            uint16_t thr_at_handoff = 0;
            for (int i = 0; i < 1200 && !done; ++i) {
                pl.feed(r);
                if (i == 5) r.pin.flags = kRcFlagSetHoverPwm, r.pin.hover_cal_pwm = 1500;  // mid-ramp (the take-off flag is gone)
                if (i == 6) r.pin.flags = 0;
                o = r.step(0);
                pl.advance(static_cast<float>(o.crsf_ch[2]), r.t, r.dt_s);
                if (i == 5 || i == 6) { assert(o.takeoff); ignored_set_hover = true; }
                if (o.reason == ModeReason::TAKEOFF_COMPLETE) { done = true; thr_at_handoff = o.crsf_ch[2]; }
            }
            assert(done && ignored_set_hover);
            assert(o.active_mode == FlightMode::M1_HOVER && o.prev_mode == FlightMode::M3_NORMAL);
            assert(o.nvs_hover_pwm == (cal ? 1613 : 0));                      // the ramp-time SET_HOVER 1500 was ignored, the seed is RAM only
            assert(o.target_height_mm == 400);
            (void)thr_at_handoff;
            // the pilot moves the target: 500 (unchanged) keeps 400, 540 (+40 mm) takes over
            for (int i = 0; i < 10; ++i) { pl.feed(r); o = r.step(0); pl.advance(static_cast<float>(o.crsf_ch[2]), r.t, r.dt_s); assert(o.target_height_mm == 400); }
            r.pin.target_alt_mm = 540;
            pl.feed(r); o = r.step(0);
            assert(o.target_height_mm == 540);
            r.pin.target_alt_mm = 500;
            pl.feed(r); o = r.step(0);
            assert(o.target_height_mm == 500);                                // the override is gone for good
            // an explicit CLEAR still clears the persisted value after the flight
            r.pin.raw_ch[4] = 1000; o = r.step(0);                             // disarm
            r.pin.flags = kRcFlagClearHoverPwm; o = r.step(0);
            assert(o.nvs_hover_pwm == 0);
        }
    }
    std::printf("[PASS] 40. Hand-off: seed in RAM only (NVS value kept / 0), SET_HOVER ignored during the ramp, target 0.40 m until the pilot moves it\n");

    // 41. Lift-off hold: after the height rises 0.02 m above the floor the throttle is held 0.7 s, then the fine ramp resumes
    {
        Rig r;
        arm_on_floor(r);
        press_takeoff(r);
        ModeStepOutput o = r.step(0);
        r.pin.flags = 0;
        int lifted_at = -1;
        std::vector<uint16_t> thr;
        for (int i = 1; i < 260; ++i) {
            if (i == 80) r.slant_m = 0.040f + 0.030f;       // the craft rose 30 mm (ground effect stall) and stays there
            o = r.step(0);
            thr.push_back(o.crsf_ch[2]);
            if (lifted_at < 0 && i >= 80 && thr.size() >= 2 && thr[thr.size() - 1] == thr[thr.size() - 2]) lifted_at = i;
            assert(o.takeoff);
        }
        assert(lifted_at >= 80 && lifted_at <= 84);
        const size_t k = static_cast<size_t>(lifted_at - 1);      // thr[k] is the value from `lifted_at`
        for (size_t j = k; j < k + 33; ++j) assert(thr[j] == thr[k]);        // 0.7 s = 35 ticks flat
        assert(thr[k + 45] > thr[k]);                                          // then it climbs again (fine ramp)
        assert(std::abs((thr[k + 45] - thr[k + 36]) - 9 * 1.2f) <= 3.0f);      // 60 us/s
    }
    std::printf("[PASS] 41. Lift-off detected at +0.02 m: throttle held 0.7 s, fine ramp resumes\n");

    // 42. Contract with the sender: the THROTTLE channel is not an abort criterion. The rate-mode sender sends the ramp value back to the ESP
    //     while TAKEOFF runs (it follows the ESP throttle), and a stick-throttle sender may sit anywhere: neither aborts the take-off
    {
        for (int variant = 0; variant < 3; ++variant) {
            Rig r;
            Plant pl(1587.0f, 3);
            arm_on_floor(r);
            press_takeoff(r);
            ModeStepOutput o{};
            bool completed = false;
            for (int i = 0; i < 1500 && !completed; ++i) {
                pl.feed(r);
                o = r.step(0);
                if (i == 12) r.pin.flags &= static_cast<uint8_t>(~kRcFlagTakeoff);
                if (o.takeoff) {
                    if (variant == 0) r.pin.raw_ch[2] = o.crsf_ch[2];          // follows the ESP (rate mode)
                    else if (variant == 1) r.pin.raw_ch[2] = 2000;              // stick fully up
                    else r.pin.raw_ch[2] = 1000;                                // stick down
                }
                pl.advance(static_cast<float>(o.crsf_ch[2]), r.t, r.dt_s);
                assert(o.reason != ModeReason::TAKEOFF_ABORT_STICKS && o.reason != ModeReason::TAKEOFF_ABORT_USER);
                assert(o.reason != ModeReason::TAKEOFF_TIMEOUT && o.reason != ModeReason::DENY_TAKEOFF);
                if (o.reason == ModeReason::TAKEOFF_COMPLETE) completed = true;
            }
            assert(completed && o.active_mode == FlightMode::M1_HOVER && o.armed && pl.peak < 0.75f);
        }
    }
    std::printf("[PASS] 42. Throttle channel (following the ESP / 2000 / 1000) during TAKEOFF never aborts it; only roll/pitch/yaw, M3 request, tilt, KILL do\n");

    // 43. Start rules: STAGE1 refuses a start; a flag that rises while DISARMED does not start anything once armed (also when ARM rises in the same
    //     tick); the flag needs the M1 request (flag with M3 = DENY_TAKEOFF); the flag works when M1 was already requested before (path b)
    {
        { Rig r; arm_on_floor(r); press_takeoff(r); ModeStepOutput o = r.step(300);                  // STAGE1 on the start tick
          assert(!o.takeoff && o.armed && o.rc_hold);
          r.pin.flags = 0;
          for (int i = 0; i < 10; ++i) { o = r.step(0); assert(!o.takeoff && o.crsf_ch[2] == 1000); } }
        { Rig r; r.slant_m = 0.040f; r.pin.req_mode = FlightMode::M3_NORMAL; r.step(0);                  // disarmed: flag + M1 request + ARM in one tick
          press_takeoff(r); r.pin.raw_ch[4] = 1900; r.pin.raw_ch[2] = 1000;
          ModeStepOutput o{};
          for (int i = 0; i < 12; ++i) { o = r.step(0); if (i == 1) r.pin.flags = 0; assert(!o.takeoff); assert(o.crsf_ch[2] == 1000 || !o.armed); }
          assert(o.armed && !o.takeoff && o.crsf_ch[2] == 1000); }
        { Rig r; arm_on_floor(r); r.pin.flags |= kRcFlagTakeoff;                                         // flag with the M3 request still standing
          ModeStepOutput o = r.step(0);
          assert(!o.takeoff && o.reason == ModeReason::DENY_TAKEOFF && o.crsf_ch[2] == 1000);
          for (int i = 0; i < 5; ++i) { o = r.step(0); assert(!o.takeoff); } }
        { Rig r; r.slant_m = 0.040f; r.pin.req_mode = FlightMode::M3_NORMAL; r.step(0); r.step(0);
          r.pin.req_mode = FlightMode::M1_HOVER; r.step(0); r.step(0);                                      // M1 requested while disarmed (no calibration: stays M3)
          r.pin.raw_ch[4] = 1900; r.pin.raw_ch[2] = 1000;
          ModeStepOutput o{};
          for (int i = 0; i < 5; ++i) { o = r.step(0); assert(o.armed && !o.takeoff && o.active_mode == FlightMode::M3_NORMAL); }
          r.pin.flags = kRcFlagTakeoff;                                                                   // path b
          o = r.step(0);
          assert(o.takeoff && o.reason == ModeReason::TAKEOFF_START); }
    }
    std::printf("[PASS] 43. Start: not in STAGE1, not by a flag that rose while disarmed, flag needs the M1 request, flag works with M1 already requested\n");

    // 44. Noise tolerance: the hand-off needs 3 CONSECUTIVE ticks >= 0.15 m (1-2 tick spikes do not count); an altimeter outage is counted per
    //     outage (0.26 s, valid, 0.26 s again is fine), not summed
    {
        Rig r;
        arm_on_floor(r);
        press_takeoff(r);
        ModeStepOutput o = r.step(0);
        r.pin.flags = 0;
        for (int i = 0; i < 40; ++i) o = r.step(0);
        assert(o.takeoff);
        for (int rep = 0; rep < 2; ++rep) {                                            // 2-tick spikes, twice, with a floor reading between
            r.slant_m = 0.140f; o = r.step(0); assert(o.takeoff); o = r.step(0); assert(o.takeoff);
            r.slant_m = 0.040f; o = r.step(0); assert(o.takeoff);
        }
        r.slant_m = 0.140f;
        o = r.step(0); assert(o.takeoff && o.reason != ModeReason::TAKEOFF_COMPLETE);
        o = r.step(0); assert(o.takeoff && o.reason != ModeReason::TAKEOFF_COMPLETE);
        o = r.step(0);                                                                  // the third consecutive tick
        assert(!o.takeoff && o.reason == ModeReason::TAKEOFF_COMPLETE && o.active_mode == FlightMode::M1_HOVER);

        Rig q;
        arm_on_floor(q);
        press_takeoff(q);
        o = q.step(0);
        q.pin.flags = 0;
        for (int i = 0; i < 40; ++i) o = q.step(0);
        for (int rep = 0; rep < 3; ++rep) {                                            // 3 x 0.20 s outage = 0.60 s in total, never > 0.3 s at once
            q.sample_valid = false;
            for (int i = 0; i < 10; ++i) { o = q.step(0); assert(o.takeoff); }
            q.sample_valid = true;
            for (int i = 0; i < 25; ++i) { o = q.step(0); assert(o.takeoff); }
        }
    }
    std::printf("[PASS] 44. Hand-off needs 3 consecutive ticks; altimeter-outage timer counts one outage at a time\n");

    // 45. The hand-off clears a LATCHED AltitudeHold fault: flew M1, lost the altimeter (ALT_FAIL -> M3), never disarmed, lowered to the floor,
    //     a new take-off must give a working M1 (no immediate ALT_FAIL)
    {
        Rig r;
        Plant pl(1587.0f, 5);
        arm_on_floor(r, true);                           // hover_cal 1613
        r.slant_m = 0.482f; r.pin.req_mode = FlightMode::M1_HOVER;
        ModeStepOutput o{};
        for (int i = 0; i < 20; ++i) o = r.step(0);
        assert(o.active_mode == FlightMode::M1_HOVER);
        r.sample_valid = false;                           // altimeter lost in the air: ALT_FAIL_HOLD_1S -> M3
        for (int i = 0; i < 120 && o.active_mode == FlightMode::M1_HOVER; ++i) o = r.step(0);
        for (int i = 0; i < 70; ++i) o = r.step(0);
        assert(o.active_mode == FlightMode::M3_NORMAL && o.alt_fail_manual_latch);
        r.sample_valid = true; r.slant_m = 0.040f;       // back on the floor, still armed
        r.pin.req_mode = FlightMode::M3_NORMAL;
        for (int i = 0; i < 100; ++i) o = r.step(0);     // the slide / M3 settle, throttle stick low
        assert(o.armed && o.active_mode == FlightMode::M3_NORMAL);
        r.pin.req_mode = FlightMode::M1_HOVER;           // a fresh M1 request from the floor = take-off
        pl.z = pl.z0; pl.thr_eff = 1000.0f;
        bool completed = false;
        for (int i = 0; i < 1500 && !completed; ++i) {
            pl.feed(r); o = r.step(0); pl.advance(static_cast<float>(o.crsf_ch[2]), r.t, r.dt_s);
            assert(o.reason != ModeReason::TAKEOFF_TIMEOUT);
            if (o.reason == ModeReason::TAKEOFF_COMPLETE) completed = true;
        }
        assert(completed);
        for (int i = 0; i < 250; ++i) {                  // 5 s of M1 in the air: no fault, still M1
            pl.feed(r); o = r.step(0); pl.advance(static_cast<float>(o.crsf_ch[2]), r.t, r.dt_s);
            assert(o.active_mode == FlightMode::M1_HOVER && !o.alt_fail_hold && o.reason != ModeReason::ALT_FAIL_HOLD_1S);
        }
    }
    std::printf("[PASS] 45. Hand-off after an earlier ALT_FAIL (armed throughout): AltitudeHold fault cleared, M1 works\n");

    // 46. During the ramp roll / pitch / yaw go out at exactly 1500 even when the sticks sit inside the abort threshold (+-45 us)
    {
        Rig r;
        arm_on_floor(r);
        press_takeoff(r);
        ModeStepOutput o = r.step(0);
        r.pin.flags = 0;
        r.pin.raw_ch[0] = 1530; r.pin.raw_ch[1] = 1470; r.pin.raw_ch[3] = 1540;
        for (int i = 0; i < 30; ++i) {
            o = r.step(0);
            assert(o.takeoff && o.crsf_ch[0] == 1500 && o.crsf_ch[1] == 1500 && o.crsf_ch[3] == 1500);
        }
    }
    std::printf("[PASS] 46. TAKEOFF outputs roll/pitch/yaw = 1500 whatever the (small) stick offsets\n");

    // ================= Automatic hover calibration (AUTOCAL): tests 47-55 =================
    // The plants below have GROUND EFFECT (thrust x (1 + g0 * exp(-height / lam))): lift-off happens ~30..70 us below the hover at 0.4 m.
    // The plants of the tests 34-46 have none, which is why test 34 passed while the real 12.12 flights sagged after the hand-off.
    auto press_cal = [](Rig& r) { r.pin.req_mode = FlightMode::M1_HOVER; r.pin.flags |= kRcFlagAutoCal; };
    auto true_hover_at = [](const Plant& p, float h) {
        return 1000.0f + (p.H * (1.0f + p.sag * p.age) - 1000.0f) / std::sqrt(1.0f + p.g0 * std::exp(-(h - p.z0) / p.lam));
    };
    auto make_ge_plant = [](float H, float g0, float lam, unsigned seed, float lag, float delay, float sag = 0.0f) {
        Plant p(H, seed, lag);
        p.g0 = g0; p.lam = lam; p.delay = delay; p.sag = sag;
        return p;
    };
    struct CalRun {
        ModeReason end = ModeReason::BOOT;
        bool started = false, saw_autocal = false, ended = false;
        float t_end = 0.0f, min_z_in_control = 9.0f, peak = 0.0f, max_thr = 0.0f;
        ModeStepOutput last{};
    };
    auto is_cal_end = [](ModeReason m) {
        return m == ModeReason::CAL_COMPLETE || m == ModeReason::CAL_TIMEOUT || m == ModeReason::CAL_ABORT_HIGH ||
               m == ModeReason::CAL_RESULT_BAD || m == ModeReason::TAKEOFF_TIMEOUT || m == ModeReason::TAKEOFF_ABORT_STICKS ||
               m == ModeReason::TAKEOFF_ABORT_TILT || m == ModeReason::TAKEOFF_ABORT_ALT_LOST || m == ModeReason::TAKEOFF_ABORT_USER ||
               m == ModeReason::TAKEOFF_ABORT_RC_HOLD;
    };
    // Steps the rig with the plant until the calibration ends (any reason in is_cal_end) or max_ticks. `inject(tick, z_true, o_prev)` runs
    // before each step (it may spoil the sensor / the pilot input once the control phase has begun).
    auto run_cal = [&](Rig& r, Plant& pl, int max_ticks, const std::function<void(int, float, const ModeStepOutput&)>& inject) {
        CalRun c;
        ModeStepOutput o{};
        bool reached = false;                                   // the true height has been >= 0.20 m once: from then on a dip is a sag
        float prev_thr = -1.0f;
        for (int i = 0; i < max_ticks; ++i) {
            pl.feed(r);
            inject(i, pl.z, o);
            o = r.step(0);
            pl.advance(static_cast<float>(o.crsf_ch[2]), r.t, r.dt_s);
            if (i == 0) r.pin.flags &= static_cast<uint8_t>(~kRcFlagAutoCal);
            if (o.reason == ModeReason::CAL_START) c.started = true;
            if (o.autocal) {
                c.saw_autocal = true;
                assert(o.takeoff && o.active_mode == FlightMode::M3_NORMAL && o.armed);  // bit 15 only together with bit 14, in M3
                c.max_thr = std::max(c.max_thr, static_cast<float>(o.crsf_ch[2]));
                if (pl.z >= 0.20f) reached = true;
                if (reached) c.min_z_in_control = std::min(c.min_z_in_control, pl.z);
                // closed-loop phase: the throttle never moves faster than cal_slew_us_s (250 us/s = 5 us per 20 ms tick; +1 for the rounding)
                if (reached && prev_thr >= 0.0f) assert(std::fabs(static_cast<float>(o.crsf_ch[2]) - prev_thr) <= 6.0f);
                prev_thr = static_cast<float>(o.crsf_ch[2]);
            } else if (c.saw_autocal) {
                assert(!o.takeoff || o.reason != ModeReason::CAL_COMPLETE);
            }
            if (is_cal_end(o.reason) && (c.started || o.reason == ModeReason::TAKEOFF_TIMEOUT)) {
                c.end = o.reason; c.ended = true; c.t_end = r.t; c.last = o; break;
            }
        }
        c.peak = pl.peak;
        return c;
    };
    const auto no_inject = [](int, float, const ModeStepOutput&) {};

    // 47. The ground-effect plant reproduces the 12.12 failure of the PLAIN take-off (`t`): seed = ramp throttle - 30 us is below the hover at
    //     0.4 m, AltitudeHold at 0.5x gain cannot make up for it, and the craft sinks back toward the floor after the hand-off.
    {
        Rig r;
        Plant pl = make_ge_plant(1640.0f, 0.30f, 0.40f, 1u, 0.06f, 0.06f);
        arm_on_floor(r);
        press_takeoff(r);
        ModeStepOutput o{};
        float min_after = 9.0f, t_complete = -1.0f;
        bool fault = false;
        for (int i = 0; i < 1500; ++i) {
            pl.feed(r); o = r.step(0); pl.advance(static_cast<float>(o.crsf_ch[2]), r.t, r.dt_s);
            if (i == 0) r.pin.flags &= static_cast<uint8_t>(~kRcFlagTakeoff);
            if (o.reason == ModeReason::TAKEOFF_COMPLETE && t_complete < 0.0f) t_complete = r.t;
            if (t_complete >= 0.0f && r.t > t_complete + 1.0f) min_after = std::min(min_after, pl.z);
            if (o.alt_fail_hold || o.reason == ModeReason::ALT_FAIL_HOLD_1S) fault = true;
        }
        std::printf("    (plain take-off on the ground-effect plant, hover 1640 us OGE: minimum after the hand-off %.3f m, AltitudeHold fault: %s)\n",
                    min_after, fault ? "yes" : "no");
        assert(t_complete > 0.0f);
        assert(fault || min_after < 0.20f);              // the 12.12 failure: sag and/or OUT_OF_RANGE fallback
    }
    std::printf("[PASS] 47. Plant check: the plain take-off sags / faults after the hand-off on a ground-effect plant (as on 12.12)\n");

    // 48. AUTOCAL closed loop over hover 1580..1700 us (out of ground effect), ground effect g0 0.15..0.5, lam 0.3..0.7 m, motor lag 60/120 ms,
    //     altimeter delay 40/120 ms, hover drift 0 / +0.12 %/s (battery sag): CAL_COMPLETE, peak < 0.66 m (tether 0.7 m), never back under 0.17 m once it has passed 0.20 m,
    //     the measured hover within 15 us of the plant's true hover at 0.40 m, then M1 holds ~0.40 m for 8 s without a fault.
    {
        struct Ge { float g0, lam; };
        int runs = 0;
        float worst_peak = 0.0f, worst_min = 9.0f, worst_err = 0.0f, worst_t = 0.0f, worst_dev = 0.0f, max_thr_seen = 0.0f;
        for (float H : {1580.0f, 1640.0f, 1700.0f}) {
            for (Ge ge : {Ge{0.30f, 0.40f}, Ge{0.15f, 0.30f}, Ge{0.50f, 0.70f}}) {
                for (float lag : {0.06f, 0.12f}) {
                    for (float delay : {0.04f, 0.12f}) {
                      for (float sag : {0.0f, 0.0012f}) {
                        for (unsigned seed : {1u, 2u}) {
                            Rig r;
                            Plant pl = make_ge_plant(H, ge.g0, ge.lam, seed, lag, delay, sag);
                            arm_on_floor(r);
                            press_cal(r);
                            const CalRun c = run_cal(r, pl, 2500, no_inject);
                            assert(c.started && c.saw_autocal && c.ended && c.end == ModeReason::CAL_COMPLETE);
                            assert(c.last.active_mode == FlightMode::M1_HOVER && c.last.armed && !c.last.takeoff && !c.last.autocal);
                            assert(!c.last.alt_fail_hold && c.last.target_height_mm == 400);
                            assert(c.peak < 0.66f && c.min_z_in_control > 0.17f);
                            const float est = static_cast<float>(c.last.nvs_hover_pwm);   // the persisted value IS the measurement
                            const float truth = true_hover_at(pl, 0.40f);
                            assert(std::fabs(est - truth) <= 15.0f);
                            assert(std::fabs(r.mgr.altitude_hold().hover_pwm() - est) < 0.6f && r.mgr.altitude_hold().calibrated());
                            assert(!c.last.hover_from_nvs);
                            ModeStepOutput o = c.last;
                            float dev = 0.0f;
                            for (int i = 0; i < 400; ++i) {                              // 8 s of M1 on the measured hover
                                pl.feed(r); o = r.step(0); pl.advance(static_cast<float>(o.crsf_ch[2]), r.t, r.dt_s);
                                assert(o.active_mode == FlightMode::M1_HOVER && !o.alt_fail_hold && o.reason != ModeReason::ALT_FAIL_HOLD_1S);
                                dev = std::max(dev, std::fabs(pl.z - 0.40f));
                            }
                            assert(dev < (sag > 0.0f ? 0.20f : 0.12f));      // with the +0.12 %/s drift AltitudeHold (0.5x) lags the hover a little
                            worst_peak = std::max(worst_peak, c.peak);
                            worst_min = std::min(worst_min, c.min_z_in_control);
                            worst_err = std::max(worst_err, std::fabs(est - truth));
                            worst_t = std::max(worst_t, c.t_end);
                            worst_dev = std::max(worst_dev, dev);
                            max_thr_seen = std::max(max_thr_seen, c.max_thr);
                            ++runs;
                        }
                      }
                    }
                }
            }
        }
        std::printf("    (%d closed-loop runs: peak <= %.2f m, minimum in the control phase %.2f m, |estimate - true hover| <= %.1f us, "
                    "M1 deviation after <= %.3f m, ceiling reached %.0f us)\n", runs, worst_peak, worst_min, worst_err, worst_dev, max_thr_seen);
    }
    std::printf("[PASS] 48. AUTOCAL on ground-effect plants (hover 1580..1700, g0 .15-.5, lag 60/120 ms, delay 40/120 ms): CAL_COMPLETE, peak < 0.66 m, estimate within 15 us, M1 holds 0.40 m\n");


    // 49. Start rules: the flag needs the M1 request and a rising edge; on the floor, armed, M3, throttle low, sticks centred, level.
    //     Not armed -> nothing; in the air / throttle up / sticks / tilt / RC HOLD -> DENY_TAKEOFF; both flags together -> AUTOCAL;
    //     the plain take-off flag / the M1 request alone stay a plain take-off (autocal bit 0).
    {
        { Rig r; arm_on_floor(r); press_cal(r); ModeStepOutput o = r.step(0);                  // the normal start
          assert(o.reason == ModeReason::CAL_START && o.takeoff && o.autocal && o.active_mode == FlightMode::M3_NORMAL); }
        { Rig r; arm_on_floor(r); r.pin.flags |= kRcFlagAutoCal; ModeStepOutput o = r.step(0);   // the flag without an M1 request
          assert(o.reason == ModeReason::DENY_TAKEOFF && !o.takeoff && !o.autocal); }
        { Rig r; r.slant_m = 0.040f; r.pin.req_mode = FlightMode::M3_NORMAL; r.step(0);          // disarmed: flag + M1 request -> nothing
          r.pin.req_mode = FlightMode::M1_HOVER; r.pin.flags |= kRcFlagAutoCal;
          ModeStepOutput o = r.step(0);
          assert(!o.takeoff && !o.autocal && o.reason != ModeReason::CAL_START); }
        { Rig r; arm_on_floor(r); r.slant_m = 0.482f; press_cal(r); ModeStepOutput o = r.step(0);   // in the air (0.50 m)
          // (the existing no-hover-cal rule for the M1 request may speak last, as in test 38)
          assert((o.reason == ModeReason::DENY_TAKEOFF || o.reason == ModeReason::DENY_NO_HOVER_CAL) && !o.autocal && !o.takeoff &&
                 o.active_mode == FlightMode::M3_NORMAL && o.crsf_ch[2] == 1000); }
        { Rig r; arm_on_floor(r); r.pin.raw_ch[2] = 1200; press_cal(r); ModeStepOutput o = r.step(0);  // throttle up
          assert(o.reason == ModeReason::DENY_TAKEOFF && !o.autocal); }
        { Rig r; arm_on_floor(r); r.pin.raw_ch[0] = 1600; press_cal(r); ModeStepOutput o = r.step(0);  // sticks off centre
          assert(o.reason == ModeReason::DENY_TAKEOFF && !o.autocal); }
        { Rig r; arm_on_floor(r); r.att.roll_deg = 25.0f; press_cal(r); ModeStepOutput o = r.step(0);  // not level
          assert(o.reason == ModeReason::DENY_TAKEOFF && !o.autocal); }
        { Rig r; arm_on_floor(r); press_cal(r); ModeStepOutput o = r.step(300);                  // STAGE1 RC HOLD
          assert(!o.autocal && o.reason != ModeReason::CAL_START); }
        { Rig r; arm_on_floor(r); press_cal(r); r.pin.flags |= kRcFlagTakeoff; ModeStepOutput o = r.step(0);   // both flags: AUTOCAL wins
          assert(o.reason == ModeReason::CAL_START && o.autocal); }
        { Rig r; arm_on_floor(r); press_takeoff(r); ModeStepOutput o = r.step(0);                // the plain take-off stays plain
          assert(o.reason == ModeReason::TAKEOFF_START && o.takeoff && !o.autocal); }
        { Rig r; arm_on_floor(r); r.pin.req_mode = FlightMode::M1_HOVER; ModeStepOutput o = r.step(0);   // M1 request alone = plain take-off
          assert(o.reason == ModeReason::TAKEOFF_START && o.takeoff && !o.autocal); }
        { Rig r; r.slant_m = 0.040f; r.pin.req_mode = FlightMode::M3_NORMAL; r.pin.flags |= kRcFlagAutoCal;   // flag HIGH before arming: no edge later
          r.step(0); r.pin.raw_ch[4] = 1900; r.pin.raw_ch[2] = 1000; r.step(0); ModeStepOutput o = r.step(0);
          assert(o.armed && !o.takeoff);
          r.pin.req_mode = FlightMode::M1_HOVER;                                               // M1 request edge with the stale flag: plain take-off at most
          o = r.step(0);
          assert(!o.autocal); }
    }
    std::printf("[PASS] 49. AUTOCAL start: M1 request + rising edge + armed M3 on the floor; every other case refused / plain take-off / both flags -> AUTOCAL\n");

    // 50. Aborts in the closed-loop phase (after the hand-off, plant at the calibration's climb): stick, tilt 46, M3 request, STAGE1 RC HOLD, altimeter
    //     lost 0.4 s -> M3, still armed, throttle slides down <= 300 us/s, NVS untouched, the held flag does not restart it; KILL / STAGE2 disarm.
    {
        enum Fault { STICK, TILT, M3REQ, HOLD, ALTLOST, KILL, STAGE2 };
        for (Fault f : {STICK, TILT, M3REQ, HOLD, ALTLOST, KILL, STAGE2}) {
            Rig r;
            Plant pl = make_ge_plant(1640.0f, 0.30f, 0.40f, 3u, 0.06f, 0.06f);
            arm_on_floor(r);
            press_cal(r);
            ModeStepOutput o{};
            int armed_at = -1;
            for (int i = 0; i < 1500 && armed_at < 0; ++i) {                                   // up to the closed-loop phase at ~0.30 m
                pl.feed(r); o = r.step(0); pl.advance(static_cast<float>(o.crsf_ch[2]), r.t, r.dt_s);
                if (i == 0) r.pin.flags &= static_cast<uint8_t>(~kRcFlagAutoCal);
                if (o.autocal && pl.z >= 0.30f) armed_at = i;
            }
            assert(armed_at > 0 && o.autocal);
            const float thr_before = static_cast<float>(o.crsf_ch[2]);
            ModeReason want = ModeReason::BOOT;
            uint32_t silence = 0;
            switch (f) {
                case STICK:   r.pin.raw_ch[0] = 1560; want = ModeReason::TAKEOFF_ABORT_STICKS; break;
                case TILT:    r.att.roll_deg = 46.0f; want = ModeReason::TAKEOFF_ABORT_TILT; break;
                case M3REQ:   r.pin.req_mode = FlightMode::M3_NORMAL; want = ModeReason::TAKEOFF_ABORT_USER; break;
                case HOLD:    silence = 300; want = ModeReason::TAKEOFF_ABORT_RC_HOLD; break;
                case ALTLOST: r.sample_valid = false; want = ModeReason::TAKEOFF_ABORT_ALT_LOST; break;
                case KILL:    r.pin.flags |= kRcFlagKill; want = ModeReason::KILL_SWITCH; break;
                case STAGE2:  silence = 900; want = ModeReason::LINK_LOSS_DISARM; break;
            }
            bool seen = false;
            float prev = thr_before, worst_drop = 0.0f;
            for (int i = 0; i < 60 && !seen; ++i) {
                pl.feed(r); o = r.step(silence); pl.advance(static_cast<float>(o.crsf_ch[2]), r.t, r.dt_s);
                if (o.reason == want) seen = true;
                prev = static_cast<float>(o.crsf_ch[2]);
            }
            assert(seen);
            assert(!o.autocal && !o.takeoff && o.nvs_hover_pwm == 0 && !o.alt_fail_hold);
            if (f == KILL) { assert(o.kill_latched && !o.armed); continue; }
            if (f == STAGE2) { assert(!o.armed && !o.kill_latched); continue; }
            assert(o.armed && o.active_mode == FlightMode::M3_NORMAL);
            if (f == HOLD) { assert(o.rc_hold); continue; }                                     // STAGE1 slides the throttle by its own rule
            r.sample_valid = true;
            for (int i = 0; i < 40; ++i) {                                                     // the slide: <= 300 us/s = 6 us per 20 ms tick
                pl.feed(r); o = r.step(0); pl.advance(static_cast<float>(o.crsf_ch[2]), r.t, r.dt_s);
                const float now = static_cast<float>(o.crsf_ch[2]);
                worst_drop = std::max(worst_drop, prev - now);
                assert(now <= prev + 0.5f);
                prev = now;
            }
            assert(worst_drop <= 6.5f && !o.autocal && o.active_mode == FlightMode::M3_NORMAL);
            (void)thr_before;
        }
    }
    std::printf("[PASS] 50. AUTOCAL aborts (sticks / tilt 46 / M3 request / RC HOLD / altimeter lost / KILL / STAGE2): M3 or disarm, slide <= 300 us/s, NVS untouched\n");

    // 51. The calibration's own failures end in M3 with a slide-down and NOTHING written to NVS:
    //     height > 0.62 m (CAL_ABORT_HIGH), the throttle stuck at the ceiling (a height that never rises: CAL_TIMEOUT),
    //     no steady window within cal_timeout_s (CAL_TIMEOUT), a result outside the sane range (CAL_RESULT_BAD, both ends).
    {
        auto expect_end = [&](const chong_fly::config::FlightHardwareConfig& hw, ModeReason want,
                              const std::function<void(int, float, const ModeStepOutput&, Rig&)>& spoil) -> CalRun {
            Rig r;
            r = Rig();                                                                         // (default-constructed manager = default config)
            FlightModeManager mgr_custom(hw);
            r.mgr = mgr_custom;
            Plant pl = make_ge_plant(1640.0f, 0.30f, 0.40f, 4u, 0.06f, 0.06f);
            arm_on_floor(r);
            press_cal(r);
            const CalRun c = run_cal(r, pl, 3000, [&](int i, float z, const ModeStepOutput& o) { spoil(i, z, o, r); });
            assert(c.started && c.ended && c.end == want);
            assert(!c.last.autocal && !c.last.takeoff && c.last.armed && c.last.active_mode == FlightMode::M3_NORMAL);
            assert(c.last.nvs_hover_pwm == 0 && !r.mgr.altitude_hold().calibrated());
            float prev = static_cast<float>(c.last.crsf_ch[2]);
            ModeStepOutput o = c.last;
            for (int i = 0; i < 30; ++i) {                                                      // slide-down
                pl.feed(r); r.sample_valid = true; o = r.step(0); pl.advance(static_cast<float>(o.crsf_ch[2]), r.t, r.dt_s);
                const float now = static_cast<float>(o.crsf_ch[2]);
                assert(now <= prev + 0.5f && prev - now <= 6.5f);
                prev = now;
            }
            assert(prev < static_cast<float>(c.last.crsf_ch[2]) || c.last.crsf_ch[2] <= 1100);
            return c;
        };
        const chong_fly::config::FlightHardwareConfig base = chong_fly::config::kDefaultFlightConfig;
        // (a) the sensor jumps to 0.64 m once the craft is climbing -> CAL_ABORT_HIGH
        expect_end(base, ModeReason::CAL_ABORT_HIGH, [](int, float z, const ModeStepOutput& o, Rig& r) {
            if (o.autocal && z >= 0.25f) r.slant_m = 0.64f - 0.018f + 0.02f;
        });
        // (b) the altimeter freezes at 0.25 m: the regulator raises the throttle to the ceiling -> CAL_TIMEOUT after 2.5 s there
        {
            float t_spoil = -1.0f;
            const CalRun c = expect_end(base, ModeReason::CAL_TIMEOUT, [&t_spoil](int, float z, const ModeStepOutput& o, Rig& r) {
                if (o.autocal && z >= 0.25f) { r.slant_m = 0.25f - 0.018f; if (t_spoil < 0.0f) t_spoil = r.t; }
            });
            // the 2.5 s at the ceiling cut the run, not the 25 s timeout: the integrator (search 30 us/s) needs several seconds to reach it
            std::printf("    (frozen altimeter at 0.25 m: CAL_TIMEOUT %.1f s after the freeze)\n", c.t_end - t_spoil);
            assert(t_spoil > 0.0f && c.t_end - t_spoil < 12.0f);
        }
        // (c) no steady window within cal_timeout_s (shorter than the 2.5 s window itself) -> CAL_TIMEOUT
        { chong_fly::config::FlightHardwareConfig hw = base; hw.cal_timeout_s = 2.0f;
          expect_end(hw, ModeReason::CAL_TIMEOUT, [](int, float, const ModeStepOutput&, Rig&) {}); }
        // (d) result below / above the believable range -> CAL_RESULT_BAD
        { chong_fly::config::FlightHardwareConfig hw = base; hw.cal_result_min_us = 1800.0f;
          expect_end(hw, ModeReason::CAL_RESULT_BAD, [](int, float, const ModeStepOutput&, Rig&) {}); }
        { chong_fly::config::FlightHardwareConfig hw = base; hw.cal_result_cap_margin_us = 400.0f;
          expect_end(hw, ModeReason::CAL_RESULT_BAD, [](int, float, const ModeStepOutput&, Rig&) {}); }
    }
    // 51e. Every steady-window criterion is APPLIED: made unreachable one by one, the run ends in CAL_TIMEOUT instead of CAL_COMPLETE
    {
        const chong_fly::config::FlightHardwareConfig base = chong_fly::config::kDefaultFlightConfig;
        for (int k = 0; k < 5; ++k) {
            chong_fly::config::FlightHardwareConfig hw = base;
            switch (k) {
                case 0: hw.cal_h_pp_m = 0.0005f; break;       // height peak-to-peak
                case 1: hw.cal_thr_pp_us = 0.01f; break;      // throttle peak-to-peak
                case 2: hw.cal_h_net_m = 1e-6f; break;        // net drift of the height
                case 3: hw.cal_h_mean_m = 1e-6f; break;       // mean height vs the target
                default: hw.cal_capture_m = 1e-6f; break;     // the window only runs inside the capture band
            }
            Rig r;
            r.mgr = FlightModeManager(hw);
            Plant pl = make_ge_plant(1640.0f, 0.30f, 0.40f, 4u, 0.06f, 0.06f);
            arm_on_floor(r);
            press_cal(r);
            const CalRun c = run_cal(r, pl, 3000, no_inject);
            assert(c.started && c.ended && c.end == ModeReason::CAL_TIMEOUT && c.last.nvs_hover_pwm == 0);
        }
    }
    std::printf("[PASS] 51. AUTOCAL failures (height > 0.62 m, throttle stuck at the ceiling, no window in time, result out of range): M3, slide-down, NVS untouched\n");

    // 52. A stored (stale) hover calibration does not bias the run: the ramp keeps the uncalibrated ceiling 1750 us (not min(1800, cal+200)) and the
    //     result replaces the stored value in NVS (nvs_hover_pwm) - it is NOT the stored 1613.
    {
        { Rig r;                                                                               // a plant that never lifts: the ramp ends at the ceiling
          arm_on_floor(r, true);                                                               // hover_cal 1613 stored
          press_cal(r);
          ModeStepOutput o{}; float max_thr = 0.0f; bool timeout = false;
          for (int i = 0; i < 700 && !timeout; ++i) {
              o = r.step(0);
              if (i == 0) r.pin.flags &= static_cast<uint8_t>(~kRcFlagAutoCal);
              max_thr = std::max(max_thr, static_cast<float>(o.crsf_ch[2]));
              if (o.reason == ModeReason::TAKEOFF_TIMEOUT) timeout = true;
          }
          assert(timeout && max_thr <= 1750.5f && max_thr >= 1749.0f);
          assert(o.nvs_hover_pwm == 1613);                                                     // an aborted calibration leaves the stored value alone
        }
        { Rig r;
          Plant pl = make_ge_plant(1540.0f, 0.30f, 0.40f, 5u, 0.06f, 0.06f);                   // true hover at 0.4 m ~1500
          arm_on_floor(r, true);
          press_cal(r);
          const CalRun c = run_cal(r, pl, 2500, no_inject);
          assert(c.ended && c.end == ModeReason::CAL_COMPLETE);
          const float truth = true_hover_at(pl, 0.40f);
          assert(c.last.nvs_hover_pwm != 1613 && std::fabs(static_cast<float>(c.last.nvs_hover_pwm) - truth) <= 15.0f);
          assert(c.max_thr < 1700.0f);
        }
    }
    // 52b. A hover loaded from NVS at boot is flagged (status bit 12); the measurement replaces it and the flag goes away
    {
        Rig r;
        Plant pl = make_ge_plant(1540.0f, 0.30f, 0.40f, 5u, 0.06f, 0.06f);
        r.mgr.load_nvs_hover_pwm(1613);
        ModeStepOutput o = arm_on_floor(r);
        assert(o.hover_from_nvs && o.nvs_hover_pwm == 1613);
        press_cal(r);
        const CalRun c = run_cal(r, pl, 2500, no_inject);
        assert(c.ended && c.end == ModeReason::CAL_COMPLETE && !c.last.hover_from_nvs && c.last.nvs_hover_pwm != 1613);
    }
    std::printf("[PASS] 52. AUTOCAL ignores a stored hover: ceiling 1750 us, the new measurement replaces it\n");

    // 53. SET_HOVER / CLEAR_HOVER during the calibration are ignored (locked like in every take-off); the result is the calibration's, not the flag's.
    {
        Rig r;
        Plant pl = make_ge_plant(1640.0f, 0.30f, 0.40f, 6u, 0.06f, 0.06f);
        arm_on_floor(r);
        press_cal(r);
        bool tried = false;
        const CalRun c = run_cal(r, pl, 2500, [&](int i, float z, const ModeStepOutput& o) {
            if (o.autocal && z >= 0.25f) {
                tried = true;
                r.pin.flags |= static_cast<uint8_t>(((i / 25) % 2) ? kRcFlagSetHoverPwm : kRcFlagClearHoverPwm);
                r.pin.hover_cal_pwm = 1300;
            }
        });
        assert(tried && c.ended && c.end == ModeReason::CAL_COMPLETE);
        assert(std::fabs(static_cast<float>(c.last.nvs_hover_pwm) - true_hover_at(pl, 0.40f)) <= 15.0f);
    }
    std::printf("[PASS] 53. SET_HOVER / CLEAR_HOVER are locked while the calibration runs\n");

    // 54. NVS timing: the measurement is live in RAM (AltitudeHold) and in nvs_hover_pwm at CAL_COMPLETE; disarming keeps it (main.cpp writes the NVS
    //     only while disarmed); a later plain take-off with this stored value still takes the old seed path (unchanged behaviour).
    {
        Rig r;
        Plant pl = make_ge_plant(1640.0f, 0.30f, 0.40f, 7u, 0.06f, 0.06f);
        arm_on_floor(r);
        press_cal(r);
        const CalRun c = run_cal(r, pl, 2500, no_inject);
        assert(c.ended && c.end == ModeReason::CAL_COMPLETE);
        const uint16_t est = c.last.nvs_hover_pwm;
        assert(est > 0 && c.last.hover_from_nvs == false);
        r.pin.raw_ch[4] = 1000;                                                                // pilot disarms
        ModeStepOutput o{};
        for (int i = 0; i < 5; ++i) { pl.feed(r); o = r.step(0); pl.advance(static_cast<float>(o.crsf_ch[2]), r.t, r.dt_s); }
        assert(!o.armed && o.nvs_hover_pwm == est);
    }
    std::printf("[PASS] 54. AUTOCAL result: live in RAM at CAL_COMPLETE, nvs_hover_pwm keeps it through the disarm (NVS write happens only when disarmed)\n");

    // 55. Flow drift damping in the closed-loop phase (same law and +-3 deg limit as M1): a forward flow of ~0.24 m/s produces a counter-trim on pitch
    //     (PWM < 1500, the same sign as M1's law; never beyond the 3 deg = 156 us limit, roll untouched); during the ramp roll / pitch stay at 1500 (test 46 for the plain take-off).
    {
        chong_fly::config::FlightHardwareConfig hw = chong_fly::config::kDefaultFlightConfig;
        hw.cal_flow_trim = true;                          // the switch is OFF by default; this test is for ON
        Rig r;
        r.mgr = FlightModeManager(hw);
        Plant pl = make_ge_plant(1640.0f, 0.30f, 0.40f, 8u, 0.06f, 0.06f);
        arm_on_floor(r);
        press_cal(r);
        r.flow.valid = true;
        int ramp_ticks = 0, ctl_ticks_with_trim = 0, ctl_ticks = 0;
        ModeStepOutput o{};
        for (int i = 0; i < 2500; ++i) {
            pl.feed(r);
            r.flow.flow_x_rads = (o.autocal && pl.z >= 0.25f) ? 0.8f : 0.0f;                 // 0.8 rad/s * ~0.3 m = ~0.24 m/s
            o = r.step(0); pl.advance(static_cast<float>(o.crsf_ch[2]), r.t, r.dt_s);
            if (i == 0) r.pin.flags &= static_cast<uint8_t>(~kRcFlagAutoCal);
            if (o.autocal && pl.z < 0.15f) { ++ramp_ticks; assert(o.crsf_ch[0] == 1500 && o.crsf_ch[1] == 1500); }
            if (o.autocal && pl.z >= 0.25f) {
                ++ctl_ticks;
                if (o.crsf_ch[1] != 1500) ++ctl_ticks_with_trim;
                assert(o.crsf_ch[0] == 1500);                                          // no lateral flow: no roll trim
                assert(o.crsf_ch[1] <= 1500 && o.crsf_ch[1] >= 1500 - 157);            // forward flow -> pitch PWM below 1500 (M1's sign), <= 3 deg (= 156 us at the 25 deg limit)
            }
            if (o.reason == ModeReason::CAL_COMPLETE) break;
        }
        assert(ramp_ticks > 10 && ctl_ticks > 20 && ctl_ticks_with_trim > 10);
    }
    // 55b. DEFAULT config (cal_flow_trim = false, the user's decision 12.12): roll / pitch / yaw stay 1500 through the whole calibration, with a flow input
    {
        assert(chong_fly::config::kDefaultFlightConfig.cal_flow_trim == false);
        Rig r;
        Plant pl = make_ge_plant(1640.0f, 0.30f, 0.40f, 8u, 0.06f, 0.06f);
        arm_on_floor(r);
        press_cal(r);
        r.flow.valid = true;
        ModeStepOutput o{};
        int ctl_ticks = 0;
        for (int i = 0; i < 2500; ++i) {
            pl.feed(r);
            r.flow.flow_x_rads = (o.autocal && pl.z >= 0.25f) ? 0.8f : 0.0f;
            o = r.step(0); pl.advance(static_cast<float>(o.crsf_ch[2]), r.t, r.dt_s);
            if (i == 0) r.pin.flags &= static_cast<uint8_t>(~kRcFlagAutoCal);
            if (o.autocal) { assert(o.crsf_ch[0] == 1500 && o.crsf_ch[1] == 1500 && o.crsf_ch[3] == 1500); if (pl.z >= 0.25f) ++ctl_ticks; }
            if (o.reason == ModeReason::CAL_COMPLETE) break;
        }
        assert(ctl_ticks > 20 && o.reason == ModeReason::CAL_COMPLETE);
    }
    std::printf("[PASS] 55. cal_flow_trim = true applies the M1 optical-flow drift trim (pitch trimmed against a forward flow), the ramp stays at 1500; the DEFAULT (false) keeps 1500\n");

    // 56. A calibration after an earlier ALT_FAIL flight (armed throughout, fault latched in AltitudeHold): the old state does not leak into the
    //     M1 that follows (no fault, holds ~0.40 m).
    {
        Rig r;
        Plant pl = make_ge_plant(1640.0f, 0.30f, 0.40f, 9u, 0.06f, 0.06f);
        arm_on_floor(r, true);                           // hover_cal 1613
        r.slant_m = 0.482f; r.pin.req_mode = FlightMode::M1_HOVER;
        ModeStepOutput o{};
        for (int i = 0; i < 20; ++i) o = r.step(0);
        assert(o.active_mode == FlightMode::M1_HOVER);
        r.sample_valid = false;                           // altimeter lost in the air: ALT_FAIL_HOLD_1S -> M3
        for (int i = 0; i < 120 && o.active_mode == FlightMode::M1_HOVER; ++i) o = r.step(0);
        for (int i = 0; i < 70; ++i) o = r.step(0);
        assert(o.active_mode == FlightMode::M3_NORMAL && o.alt_fail_manual_latch);
        r.sample_valid = true; r.slant_m = 0.040f;       // back on the floor, still armed
        r.pin.req_mode = FlightMode::M3_NORMAL;
        for (int i = 0; i < 100; ++i) o = r.step(0);
        assert(o.armed && o.active_mode == FlightMode::M3_NORMAL);
        press_cal(r);
        const CalRun c = run_cal(r, pl, 2500, no_inject);
        assert(c.started && c.ended && c.end == ModeReason::CAL_COMPLETE && !c.last.alt_fail_hold && !c.last.alt_fail_manual_latch);
        o = c.last;
        for (int i = 0; i < 250; ++i) {                  // 5 s of M1 on the measured hover: no fault
            pl.feed(r); o = r.step(0); pl.advance(static_cast<float>(o.crsf_ch[2]), r.t, r.dt_s);
            assert(o.active_mode == FlightMode::M1_HOVER && !o.alt_fail_hold && o.reason != ModeReason::ALT_FAIL_HOLD_1S);
        }
    }
    std::printf("[PASS] 56. AUTOCAL after an earlier ALT_FAIL flight: the latched fault does not leak into the new M1\n");

    // 57. The steady window RESTARTS when the height leaves the capture band: from the moment the climb passes 0.30 m the altimeter reads exactly
    //     0.40 m, except for a 0.3 s excursion to 0.52 m (outside the 0.08 m band) after the window has been running ~1.2 s.
    //     No completion before a full NEW 2.5 s window after it.
    {
        Rig r;
        Plant pl = make_ge_plant(1640.0f, 0.30f, 0.40f, 10u, 0.06f, 0.06f);
        arm_on_floor(r);
        press_cal(r);
        float t0 = -1.0f;
        const CalRun c = run_cal(r, pl, 2500, [&](int, float z, const ModeStepOutput& o) {
            if (t0 < 0.0f && o.autocal && z >= 0.30f) t0 = r.t;
            if (t0 >= 0.0f) {
                const float dt = r.t - t0;
                r.slant_m = ((dt >= 3.0f && dt < 3.3f) ? 0.52f : 0.40f) - 0.018f;
            }
        });
        assert(t0 > 0.0f && c.ended && c.end == ModeReason::CAL_COMPLETE);
        std::printf("    (window restarted by a 0.3 s excursion: completed %.2f s after its end)\n", c.t_end - (t0 + 3.3f));
        assert(c.t_end - (t0 + 3.3f) >= 2.45f);          // a full window after the excursion (2.5 s); the reference reaches 0.40 m only ~1.8 s after t0
    }
    std::printf("[PASS] 57. AUTOCAL steady window restarts after an excursion out of the capture band\n");

    // 58. The measurement is the MEAN throttle of the window, not its last value: a 2 Hz +-0.03 m ripple on the altimeter (exactly 5 cycles in the
    //     2.5 s window, height peak-to-peak ~0.07 m with the noise, inside the 0.09 m limit) makes the throttle ripple too; the mean stays on the true hover.
    {
        float worst = 0.0f;
        int runs = 0;
        for (unsigned seed : {1u, 2u, 3u, 4u}) {
            Rig r;
            Plant pl = make_ge_plant(1640.0f, 0.30f, 0.40f, seed, 0.06f, 0.06f);
            arm_on_floor(r);
            press_cal(r);
            float t0 = -1.0f;
            const CalRun c = run_cal(r, pl, 2500, [&](int, float z, const ModeStepOutput& o) {
                if (t0 < 0.0f && o.autocal && z >= 0.30f) t0 = r.t;
                if (t0 >= 0.0f) r.slant_m += 0.03f * std::sin(6.2831853f * 2.0f * (r.t - t0));
            });
            if (!(c.ended && c.end == ModeReason::CAL_COMPLETE)) continue;   // (a run without a steady window is not counted; two must complete)
            const float err = std::fabs(static_cast<float>(c.last.nvs_hover_pwm) - true_hover_at(pl, 0.40f));
            worst = std::max(worst, err);
            ++runs;
        }
        std::printf("    (ripple runs completed: %d of 4, worst |estimate - true hover| = %.1f us)\n", runs, worst);
        assert(runs >= 2 && worst <= 6.0f);
    }
    std::printf("[PASS] 58. AUTOCAL estimate = window mean (stays within 6 us of the true hover under a 2 Hz +-0.03 m altimeter ripple)\n");


    // ---- 59-64: AltitudeHold late-sample tolerance (limit 120 ms, STALE_TELEMETRY after 3 CONSECUTIVE late update() calls) -------------------
    // Helper: an AltitudeHold that has accepted 10 samples (30 Hz captures, delivered 15 ms late, one update per capture).
    auto primed_hold = [](AltitudeHold& ah, float& last_ts, float& last_now) {
        assert(ah.configure_hover(1600.0f));
        last_ts = 1.0f; last_now = 1.015f;
        for (int k = 0; k < 10; ++k) {
            last_ts = 1.0f + static_cast<float>(k) / 30.0f; last_now = last_ts + 0.015f;
            const AltitudeCommand c = ah.update(AltitudeSample{0.482f, 0.0f, 0.0f, last_ts, true}, last_now, 0.50f);
            assert(c.ok);
        }
    };

    // The control loop ticks every 20 ms. `AltStep` replays one tick: it advances `now` by 20 ms and hands AltitudeHold the sample `sts` (a capture time).
    struct AltStep {
        AltitudeHold ah; float ts = 0.0f, now = 0.0f;
        AltitudeCommand step(float sample_ts, float slant = 0.482f) { now += 0.020f; return ah.update(AltitudeSample{slant, 0.0f, 0.0f, sample_ts, true}, now, 0.50f); }
        float age(float sample_ts) const { return now + 0.020f - sample_ts; }   // age the NEXT step() will see
    };
    auto fresh_stream = [&](AltStep& a) { primed_hold(a.ah, a.ts, a.now); };   // S0 captured at a.ts, last tick at a.ts + 15 ms

    // 59. Default limit is 120 ms: ages 35..115 ms of the SAME held sample (a dropped capture, the 12.12 event peaked at 73 ms) are all ordinary ticks;
    //     the first tick past 120 ms is a LATE tick (held, counter 1)
    {
        AltStep a; fresh_stream(a);
        assert(a.ah.config().max_age_s > 0.1199f && a.ah.config().max_age_s < 0.1201f && a.ah.config().stale_ticks_to_fault == 3);
        float seen_73 = -1.0f;
        for (int j = 0; j < 5; ++j) {                                      // ages 35, 55, 75, 95, 115 ms
            const float age = a.age(a.ts);
            const AltitudeCommand c = a.step(a.ts);
            assert(c.ok && c.fault == AltFault::NONE && a.ah.stale_ticks() == 0);
            if (age > 0.070f && age < 0.080f) seen_73 = age;
        }
        assert(seen_73 > 0.0f);
        const AltitudeCommand late = a.step(a.ts);                          // age 135 ms
        assert(late.ok && a.ah.stale_ticks() == 1 && a.ah.fault() == AltFault::NONE);
    }
    std::printf("[PASS] 59. AltitudeHold: limit 120 ms (ages 35..115 ms incl. ~75 ms are ordinary, the first tick past 120 ms is counted as late)\n");

    // 60. A late tick is HELD (previous output, no fault latch); a fresh sample resets the counter; 1 late, 2 late, 2+fresh+2+fresh never fault;
    //     3 consecutive late ticks do, and the fault stays latched until reset()
    {
        for (int late_ticks = 1; late_ticks <= 2; ++late_ticks) {          // the old sample goes late for 1 or 2 ticks, then a delayed capture arrives
            AltStep a; fresh_stream(a);
            for (int j = 0; j < 5; ++j) assert(a.step(a.ts).ok);              // ages 35..115
            const float held_pwm = a.ah.last_pwm(), held_h = a.ah.last_command().height_m;
            for (int j = 0; j < late_ticks; ++j) {                            // ages 135, 155: held
                const AltitudeCommand c = a.step(a.ts);
                assert(c.ok && c.fault == AltFault::NONE && std::fabs(c.throttle_pwm - held_pwm) < 1e-3f && std::fabs(c.height_m - held_h) < 1e-6f);
                assert(a.ah.stale_ticks() == j + 1 && a.ah.fault() == AltFault::NONE);
            }
            // a capture taken 45/65 ms after S0 and delivered late (age 110 ms when the loop sees it): fresh, dt 45/65 ms < 100 ms
            const float ts1 = a.ts + (late_ticks == 1 ? 0.045f : 0.065f);
            const float pwm_before = a.ah.last_pwm();
            const AltitudeCommand c = a.step(ts1, 0.40f);                     // the new capture reads 0.10 m lower: the loop wants MORE throttle, slew-limited
            assert(c.ok && c.fault == AltFault::NONE && a.ah.stale_ticks() == 0 && a.ah.fault() == AltFault::NONE);
            assert(c.throttle_pwm > pwm_before && c.throttle_pwm - pwm_before <= 150.0f * 0.020f + 0.05f);   // one 20 ms tick of slew, not 2-3 ticks'
            // the counter really restarted: two more late ticks on the new sample are tolerated again (1+1 or 2+2 never add up to 3)
            for (int j = 0; j < 6 && a.age(ts1) < 0.125f; ++j) assert(a.step(ts1).ok);
            for (int j = 0; j < late_ticks; ++j) assert(a.step(ts1).ok && a.ah.stale_ticks() == j + 1);
            assert(a.ah.fault() == AltFault::NONE);
        }
        AltStep c3; fresh_stream(c3);
        for (int j = 0; j < 5; ++j) assert(c3.step(c3.ts).ok);
        assert(c3.step(c3.ts).ok);                                          // 135 ms: late #1
        assert(c3.step(c3.ts).ok);                                          // 155 ms: late #2
        const AltitudeCommand f = c3.step(c3.ts);                           // 175 ms: late #3 -> fault
        assert(!f.ok && f.fault == AltFault::STALE_TELEMETRY && c3.ah.fault() == AltFault::STALE_TELEMETRY);
        const AltitudeCommand still = c3.step(c3.ts + 0.150f);              // a fresh sample does not clear a latched fault
        assert(!still.ok && still.fault == AltFault::STALE_TELEMETRY);
        c3.ah.reset(); assert(c3.ah.stale_ticks() == 0 && c3.ah.fault() == AltFault::NONE);
    }
    std::printf("[PASS] 60. Late ticks are held (output unchanged, no latch); a fresh sample resets the counter; 3 consecutive late ticks fault (latched)\n");

    // 61. A frozen altimeter (no new sample ever) still faults: 3 late ticks after the age passes 120 ms (~175 ms), not never. A future timestamp and a
    //     first update with nothing to hold fault at once.
    {
        AltStep a; fresh_stream(a);
        float fault_age = -1.0f; int ok_ticks = 0;
        for (int i = 0; i < 40; ++i) {
            const float age = a.age(a.ts);
            const AltitudeCommand c = a.step(a.ts);
            if (!c.ok) { fault_age = age; assert(c.fault == AltFault::STALE_TELEMETRY); break; }
            ++ok_ticks;
        }
        std::printf("    (frozen altimeter: STALE_TELEMETRY at sample age %.0f ms after %d accepted ticks)\n", fault_age * 1000.0f, ok_ticks);
        assert(fault_age > 0.1199f && fault_age <= 0.1901f);
        AltStep fut; fresh_stream(fut);
        const AltitudeCommand f = fut.step(fut.now + 0.040f);                // capture time 20 ms in the FUTURE of this tick
        assert(!f.ok && f.fault == AltFault::STALE_TELEMETRY);
        AltitudeHold first; assert(first.configure_hover(1600.0f));
        const AltitudeCommand g = first.update(AltitudeSample{0.482f, 0.0f, 0.0f, 1.0f, true}, 1.130f, 0.50f);   // late on the very first update
        assert(!g.ok && g.fault == AltFault::STALE_TELEMETRY);
    }
    std::printf("[PASS] 61. Frozen altimeter still faults (~175 ms); future timestamp and a first update with nothing to hold fault at once\n");

    // 62. max_sample_gap_s is NOT widened: a recovery sample taken 130 ms after the held one trips NONMONOTONIC_GAP (a sensor stall > 100 ms still ends
    //     the hold, the late-tick tolerance does not change that); 99 ms is allowed
    {
        AltStep a; fresh_stream(a);
        for (int j = 0; j < 5; ++j) assert(a.step(a.ts).ok);                 // ages 35..115
        assert(a.step(a.ts).ok && a.ah.stale_ticks() == 1);                    // 135 ms: late #1, held
        const AltitudeCommand c = a.step(a.ts + 0.130f);                       // the next capture is 130 ms after S0 (a real stall, not a late delivery)
        assert(!c.ok && c.fault == AltFault::NONMONOTONIC_GAP);
        AltStep b; fresh_stream(b);
        for (int j = 0; j < 5; ++j) assert(b.step(b.ts).ok);
        assert(b.step(b.ts + 0.099f).ok);                                      // 99 ms between captures: fine
    }
    std::printf("[PASS] 62. max_sample_gap_s unchanged: a recovery sample 130 ms after the held one faults NONMONOTONIC_GAP, 99 ms does not\n");

    // M1 level (Rig): a 30 Hz altimeter whose captures are k/30 s, delivered 15 ms late; some captures can be dropped.
    auto newest_capture = [](float t, float lag, float drop_lo, float drop_hi) -> float {
        for (int k = static_cast<int>(std::floor((t - lag) * 30.0f)); k > 0; --k) {
            const float tc = static_cast<float>(k) / 30.0f;
            if (tc >= drop_lo && tc < drop_hi) continue;     // this capture never reaches the control loop
            return tc;
        }
        return 0.0f;
    };
    auto start_m1 = [&](Rig& r) {
        arm_on_floor(r, true);
        r.slant_m = 0.482f; r.pin.req_mode = FlightMode::M1_HOVER;
        ModeStepOutput o{};
        for (int i = 0; i < 20; ++i) { r.sample_ts = newest_capture(r.t, 0.015f, 1e9f, 1e9f); o = r.step(0); }
        assert(o.active_mode == FlightMode::M1_HOVER && !o.alt_fail_hold);
        return o;
    };

    // 63. M1 survives ONE dropped capture (sample age peaks ~70-80 ms, the 12.12 event); the same stream used to trip the 60 ms limit
    {
        Rig r; ModeStepOutput o = start_m1(r);
        const float drop_tc = std::ceil((r.t + 0.30f) * 30.0f) / 30.0f;
        float max_age = 0.0f;
        for (int i = 0; i < 80; ++i) {
            r.sample_ts = newest_capture(r.t, 0.030f, drop_tc, drop_tc + 1.0f / 60.0f);   // delivered 30 ms late: the dropped capture ages the held one to >= 73 ms
            max_age = std::max(max_age, r.t - r.sample_ts);
            o = r.step(0);
            assert(o.active_mode == FlightMode::M1_HOVER && !o.alt_fail_hold && o.reason != ModeReason::ALT_FAIL_HOLD_1S);
        }
        std::printf("    (one dropped capture: max sample age seen by the control loop %.0f ms, M1 held)\n", max_age * 1000.0f);
        assert(max_age >= 0.073f && max_age < 0.12f);         // as bad as the 12.12 event (73 ms) and inside the 60..120 ms band
    }
    std::printf("[PASS] 63. M1 holds through one dropped altimeter capture (sample age in the 60..120 ms band)\n");

    // 64. A frozen altimeter in M1: ALT_FAIL_HOLD_1S starts 3 late ticks after the age passes 120 ms (<= ~190 ms), then M3 after 1 s as before
    {
        Rig r; ModeStepOutput o = start_m1(r);
        const float freeze_tc = std::ceil((r.t + 0.30f) * 30.0f) / 30.0f;
        float age_at_hold = -1.0f; int hold_tick = -1;
        for (int i = 0; i < 160 && o.active_mode == FlightMode::M1_HOVER; ++i) {
            r.sample_ts = newest_capture(r.t, 0.015f, freeze_tc, 1e9f);
            const float age = r.t - r.sample_ts;
            o = r.step(0);
            if (hold_tick < 0 && o.alt_fail_hold) { hold_tick = i; age_at_hold = age; }
        }
        std::printf("    (frozen altimeter in M1: ALT_FAIL_HOLD_1S at sample age %.0f ms, fallback to M3 afterwards)\n", age_at_hold * 1000.0f);
        assert(hold_tick >= 0 && age_at_hold >= 0.12f && age_at_hold <= 0.195f);
        assert(o.active_mode == FlightMode::M3_NORMAL && o.reason == ModeReason::ALT_FAIL_FALLBACK_M3 && o.alt_fail_manual_latch);
        // and a stall that RECOVERS after >100 ms between captures: the recovery sample trips the unchanged gap rule (reported, not widened)
        Rig q; ModeStepOutput p = start_m1(q);
        const float stall_lo = std::ceil((q.t + 0.30f) * 30.0f) / 30.0f;
        bool saw_hold = false;
        for (int i = 0; i < 80; ++i) {
            q.sample_ts = newest_capture(q.t, 0.015f, stall_lo, stall_lo + 0.150f);
            p = q.step(0);
            if (p.alt_fail_hold || p.reason == ModeReason::ALT_FAIL_HOLD_1S) saw_hold = true;
        }
        assert(saw_hold && q.mgr.altitude_hold().fault() != AltFault::NONE);
        std::printf("    (150 ms stall that recovers: AltitudeHold fault = %d, 6 = NONMONOTONIC_GAP, 3 = STALE_TELEMETRY)\n",
                    static_cast<int>(q.mgr.altitude_hold().fault()));
    }
    std::printf("[PASS] 64. M1 with a frozen altimeter: hold within ~190 ms of sample age, M3 fallback after 1 s; a recovered 150 ms stall still ends M1\n");

    // 65. M5 requested with the AUTO flag but NO lease (the bridge never issues one at 0.50 m): inside EVERY step the ESP enters M5 and drops back to M2
    //     (AUTO_LEASE_EXPIRED, prev_mode = M5), so the telemetry shows M2 / prev M5 / reason 12 on every tick. From an M1 hold at 0.40 m this must stay a
    //     harmless altitude hold: no ALT_FAIL, height moves toward the 0.50 m target without overshooting the 0.7 m tether, roll / pitch / yaw stay 1500,
    //     and AltitudeHold is not re-seeded by the repeated transitions.
    {
        Rig r; Plant pl(1587.0f, 3, 0.06f);
        arm_on_floor(r); press_takeoff(r);
        ModeStepOutput o{}; bool completed = false; float t_done = 0.0f;
        for (int i = 0; i < 1500 && !(completed && r.t > t_done + 5.0f); ++i) {          // take-off, then 5 s of M1 at 0.40 m
            pl.feed(r); o = r.step(0); pl.advance(static_cast<float>(o.crsf_ch[2]), r.t, r.dt_s);
            if (i == 12) r.pin.flags &= static_cast<uint8_t>(~kRcFlagTakeoff);
            if (o.reason == ModeReason::TAKEOFF_COMPLETE && !completed) { completed = true; t_done = r.t; }
        }
        assert(completed && o.active_mode == FlightMode::M1_HOVER && !o.alt_fail_hold);
        const float z_start = pl.z;
        r.pin.req_mode = FlightMode::M5_AUTO; r.pin.flags |= kRcFlagEnableAuto;           // the pilot presses 5 (sender --enable-auto), no lease
        r.fresh_lease = false; r.lease.valid = false;
        int expired_ticks = 0; float peak = 0.0f, max_step_us = 0.0f; uint16_t prev_thr = o.crsf_ch[2];
        for (int i = 0; i < 250; ++i) {                                                    // 5 s
            pl.feed(r); o = r.step(0); pl.advance(static_cast<float>(o.crsf_ch[2]), r.t, r.dt_s);
            assert(!o.alt_fail_hold && o.reason != ModeReason::ALT_FAIL_HOLD_1S && o.reason != ModeReason::ALT_FAIL_FALLBACK_M3);
            assert(o.armed && !o.kill_latched && o.active_mode == FlightMode::M2_CALM);
            assert(o.crsf_ch[0] == 1500 && o.crsf_ch[1] == 1500 && o.crsf_ch[3] == 1500);
            if (o.prev_mode == FlightMode::M5_AUTO && o.reason == ModeReason::AUTO_LEASE_EXPIRED) ++expired_ticks;
            max_step_us = std::max(max_step_us, std::fabs(static_cast<float>(o.crsf_ch[2]) - static_cast<float>(prev_thr)));
            prev_thr = o.crsf_ch[2];
            peak = std::max(peak, pl.z);
        }
        std::printf("    (M5 without a lease: M2/prev M5/AUTO_LEASE_EXPIRED on %d of 250 ticks; height %.2f -> %.2f m, peak %.2f m, largest throttle step %.0f us/tick)\n",
                    expired_ticks, z_start, pl.z, peak, max_step_us);
        assert(expired_ticks >= 245);                                                        // the signature the docs describe, every tick
        assert(pl.z > z_start + 0.04f && peak < 0.62f);                                      // toward 0.50 m, no overshoot toward the 0.7 m tether
        assert(max_step_us <= 4.0f);                                                         // AltitudeHold's slew (150 us/s = 3 us/tick), no re-seed jumps
        assert(r.mgr.altitude_hold().fault() == AltFault::NONE);
    }
    std::printf("[PASS] 65. M5 requested without a lease = M2 with AUTO_LEASE_EXPIRED every tick: no ALT_FAIL, climbs toward 0.50 m (< 0.62 m), R/P/Y 1500, no throttle jumps\n");

    // 66. The wording of the change: THREE DISTINCT samples, each 130 ms old, fault on the third tick; ONE 130 ms-old sample followed by a fresh one does not
    {
        AltStep three; fresh_stream(three);
        assert(three.step(three.now + 0.020f - 0.130f).ok && three.ah.stale_ticks() == 1);   // each tick brings a NEW sample (its own capture time), 130 ms old
        assert(three.step(three.now + 0.020f - 0.130f).ok && three.ah.stale_ticks() == 2);
        const AltitudeCommand f = three.step(three.now + 0.020f - 0.130f);
        assert(!f.ok && f.fault == AltFault::STALE_TELEMETRY);
        AltStep one; fresh_stream(one);
        const float pwm_before = one.ah.last_pwm();
        const AltitudeCommand held = one.step(one.now + 0.020f - 0.130f);                   // one distinct sample, 130 ms old: held
        assert(held.ok && std::fabs(held.throttle_pwm - pwm_before) < 1e-3f && one.ah.stale_ticks() == 1);
        assert(one.step(one.now + 0.020f - 0.015f).ok && one.ah.stale_ticks() == 0);         // the next sample is fresh (15 ms old): counter back to 0
        assert(one.step(one.now + 0.020f - 0.130f).ok && one.step(one.now + 0.020f - 0.130f).ok);   // two more late ones are tolerated again
        assert(one.ah.fault() == AltFault::NONE);
    }
    std::printf("[PASS] 66. Three distinct 130 ms-old samples fault on the third; one 130 ms-old sample then a fresh one never does\n");

    std::printf("=== ALL HOST FLIGHT MODE TESTS PASSED (66/66) ===\n");
    return 0;
}
