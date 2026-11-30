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
    // Cross 1.0 s -> switches to M3_NORMAL, alt_fail_manual_latch=true, bumpless start at held_thr then 300 us/s (6 us/tick)!
    for (int i = 0; i < 8; ++i) {
        AltitudeSample bad_s{0.0f, 0.0f, 0.0f, t, false};
        out = mgr.step(p, no_auto, level_att, bad_s, zero_flow, 0.0f, t, 0.02f, 80 + i);
        t += 0.02f;
    }
    assert(out.active_mode == FlightMode::M3_NORMAL);
    assert(out.alt_fail_manual_latch);
    assert(out.crsf_ch[2] < held_thr && out.crsf_ch[2] >= held_thr - 30);
    std::printf("[PASS] 4. Altimeter fault 1.0s hold (%u us) -> bumpless M3 slew (%u us) verified\n",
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

    std::printf("=== ALL HOST FLIGHT MODE TESTS PASSED (6/6) ===\n");
    return 0;
}
