#ifdef NDEBUG
#error "test_flight_modes_host.cpp relies on assert() (some asserts wrap side effects); build without -DNDEBUG"
#endif

#include <cassert>
#include <cmath>
#include <cstdio>

#include "../include/altitude_hold.hpp"
#include "../include/flight_modes.hpp"

using namespace chong_fly::control;
using namespace chong_fly::protocol;
using namespace chong_fly::filters;

int main() {
    FlightModeManager mgr;
    AutoLeaseInput no_auto{};
    AttitudeFeedback level_att{0.0f, 0.0f, true};
    OpticalFlowOutput zero_flow{};

    // 1. Boot in M0_SENSORS, M1 refused because hover_pwm is not calibrated
    PilotInput p{};
    p.link_ok = true;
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
    const uint32_t timeout_ms = chong_fly::config::kDefaultFlightConfig.udp_timeout_ms; // 200 ms

    uint32_t now_ms = 10000u;
    uint32_t last_rx_ms = 10000u;
    wp.link_ok = is_rc_link_alive(true, now_ms, last_rx_ms, timeout_ms);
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
    wp.link_ok = is_rc_link_alive(true, now_ms, last_rx_ms, timeout_ms);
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
    wp.link_ok = is_rc_link_alive(true, now_post_wrap_ok, rx_pre_wrap, timeout_ms);
    assert(wp.link_ok);
    out = wd_mgr.step(wp, no_auto, level_att, AltitudeSample{0.482f, 0.0f, 0.0f, 5.08f, true},
                      zero_flow, 0.0f, 5.08f, 0.02f, 204, 0x00000020u);
    assert(out.armed);

    // 8b. Simultaneous wraparound + cross-core race: now = 0xFFFFFFFF, last_rx = 0x00000000 (now + 1) -> age = 0!
    assert(safe_age_u32(0xFFFFFFFFu, 0x00000000u) == 0u);
    assert(is_rc_link_alive(true, 0xFFFFFFFFu, 0x00000000u, timeout_ms));

    // 8c. Genuine timeout across wraparound: last_rx = 0xFFFFFFF0, now = 0x000000D0 -> 224 ms > 200 ms -> DISARM!
    const uint32_t now_post_wrap_timeout = 0x000000D0u;
    assert(safe_age_u32(now_post_wrap_timeout, rx_pre_wrap) == 224u);
    wp.link_ok = is_rc_link_alive(true, now_post_wrap_timeout, rx_pre_wrap, timeout_ms);
    assert(!wp.link_ok);
    out = wd_mgr.step(wp, no_auto, level_att, AltitudeSample{0.482f, 0.0f, 0.0f, 5.10f, true},
                      zero_flow, 0.0f, 5.10f, 0.02f, 205, 0x000000D0u);
    assert(!out.armed);
    assert(out.reason == ModeReason::LINK_LOSS_DISARM);
    assert(out.crsf_ch[2] == 1000 && out.crsf_ch[4] == 1000);
    std::printf("[PASS] 8. 49.7-day millis() wraparound (48 ms OK, boundary race=0, 224 ms -> DISARM) verified\n");

    // 9. M3 throttle slew = 1200 us/s (24 us per 20 ms tick -> full 1000..2000 in 42 ticks = 0.84 s) & idle = 1090
    static_assert(sizeof(FlightTelemUdpPacket) == 282, "Telemetry packet must be 282 bytes");
    assert(std::abs(chong_fly::config::kDefaultFlightConfig.bf_motor_idle_pwm - 1090.0f) < 1e-4f);
    assert(std::abs(chong_fly::config::kDefaultFlightConfig.m3_throttle_slew_us_per_s - 1200.0f) < 1e-4f);

    FlightModeManager slew_mgr;
    PilotInput sp{};
    sp.link_ok = true;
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
    np.link_ok = true;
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
    kp.link_ok = true;
    kp.req_mode = FlightMode::M0_SENSORS;
    ModeStepOutput ko = keep_step(kp, level_att);                 // disarmed idle in M0
    kp.req_mode = FlightMode::M3_NORMAL;
    ko = keep_step(kp, level_att);                                // disarmed idle in M3
    kp.raw_ch[4] = 1900;
    ko = keep_step(kp, level_att);                                // armed in M3
    assert(ko.armed);
    kp.link_ok = false;
    ko = keep_step(kp, level_att);                                // link loss -> disarm
    assert(!ko.armed && ko.reason == ModeReason::LINK_LOSS_DISARM);
    kp.link_ok = true;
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

    std::printf("=== ALL HOST FLIGHT MODE TESTS PASSED (12/12) ===\n");
    return 0;
}
