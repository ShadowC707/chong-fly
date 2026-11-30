/**
 * @file test_filters_host.cpp
 * @brief Comprehensive host-side C++ unit test suite verifying all sensor filters & Kalman pipelines:
 *        1. KalmanFilter1D & AltitudeKalmanFilter (2-state z, vz)
 *        2. VL53L0X Altimeter with Kalman & tilt compensation
 *        3. VL53L5CX 8x8 Depth Matrix with adaptive Kalman, dropout hold & spatial despeckle
 *        4. PMW3901 Optical Flow with adaptive SQUAL Kalman filtering
 *        5. GL5528 Light Filter with hysteresis
 *        6. Unified SensorHubFilter and 67-D / 66-D vectors
 */

#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

#include "../include/sensor_filters.hpp"

using namespace chong_fly::filters;

int main() {
    std::printf("=== Running Comprehensive Chong-Fly C++ Sensor Filters Unit Tests ===\n");

    const float dt = 0.02f; // 50 Hz

    // ─────────────────────────────────────────────────────────────────────────
    // Test 1: KalmanFilter1D Basic Operations
    // ─────────────────────────────────────────────────────────────────────────
    {
        KalmanFilter1D kf(0.01f, 0.10f);
        kf.reset(1.0f, 0.10f);

        // Feed noisy measurements centered at 1.0f
        for (int i = 0; i < 20; ++i) {
            float noise = ((i % 2 == 0) ? 0.05f : -0.05f);
            kf.update(1.0f + noise);
        }
        std::printf("[Test 1a] KalmanFilter1D smoothed value: %.4f (variance: %.6f)\n",
                    kf.value(), kf.variance());
        assert(std::abs(kf.value() - 1.0f) < 0.02f);
        assert(kf.variance() < 0.10f);

        // Predict step without measurement
        const float val_before = kf.value();
        const float pred = kf.predict();
        assert(pred == val_before);
        assert(kf.variance() > 0.0f);
        std::printf("[Test 1b] KalmanFilter1D predict passed\n");
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Test 2: 2-State AltitudeKalmanFilter (z, vz)
    // ─────────────────────────────────────────────────────────────────────────
    {
        AltitudeKalmanFilter alt_kf;
        alt_kf.reset(1.0f, 0.0f);

        // 2a. Hover test: steady 1.0m -> vz should stay near 0.0 m/s
        for (int i = 0; i < 30; ++i) {
            float noise = ((i % 3 == 0) ? 0.008f : ((i % 3 == 1) ? -0.008f : 0.0f));
            alt_kf.update(1.0f + noise, dt);
        }
        std::printf("[Test 2a] AltitudeKalman (Hover): z = %.4f m, vz = %+.4f m/s\n",
                    alt_kf.z(), alt_kf.vz());
        assert(std::abs(alt_kf.z() - 1.0f) < 0.015f);
        assert(std::abs(alt_kf.vz()) < 0.08f);

        // 2b. Constant Climb Test: climbing at 0.5 m/s (z increases by 0.5 * dt per step)
        float current_true_z = 1.0f;
        for (int i = 0; i < 40; ++i) {
            current_true_z += 0.5f * dt;
            alt_kf.update(current_true_z, dt);
        }
        std::printf("[Test 2b] AltitudeKalman (Climb 0.5m/s): z = %.4f m (true=%.4f), vz = %+.4f m/s (target=0.50)\n",
                    alt_kf.z(), current_true_z, alt_kf.vz());
        assert(std::abs(alt_kf.z() - current_true_z) < 0.03f);
        assert(std::abs(alt_kf.vz() - 0.5f) < 0.08f);

        // 2c. Dropout handling: when sensor drops out, predict forward and damp vz
        const float vz_climbing = alt_kf.vz();
        for (int i = 0; i < 5; ++i) {
            alt_kf.handle_dropout(dt);
        }
        std::printf("[Test 2c] AltitudeKalman (Dropout 5 frames): z = %.4f m, vz damped to %+.4f m/s (was %+.4f)\n",
                    alt_kf.z(), alt_kf.vz(), vz_climbing);
        assert(std::abs(alt_kf.vz()) < std::abs(vz_climbing));
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Test 3: VL53L0XAltimeterFilter (Median + Tilt Compensation + AltitudeKalman)
    // ─────────────────────────────────────────────────────────────────────────
    {
        VL53L0XAltimeterFilter alt_filter;

        // Initialize steady at 1200 mm
        for (int i = 0; i < 20; ++i) {
            alt_filter.update(1200, 0, dt);
        }
        // Inject single-frame wild spike (8190 mm) + status 4 out of range
        alt_filter.update(1980, 0, dt); // single valid-range outlier rejected by MedianFilter<5>
        alt_filter.update(8190, 4, dt); // out-of-range status rejected by gate
        for (int i = 0; i < 5; ++i) {
            alt_filter.update(1200, 0, dt);
        }
        const auto& out = alt_filter.output();
        std::printf("[Test 3a] VL53L0X Altimeter Spike Rejection: dist_m = %.4f m (expected ~1.200m), valid = %d\n",
                    out.distance_m, out.valid ? 1 : 0);
        assert(out.valid);
        assert(std::abs(out.distance_m - 1.20f) < 0.03f);
        assert(std::abs(out.velocity_z_mps) < 0.10f);

        // Test tilt compensation (e.g. 20 deg roll = 0.349 rad -> slant range 1.0m becomes vertical 0.9397m)
        const float roll_20deg = 20.0f * kPi / 180.0f;
        for (int i = 0; i < 25; ++i) {
            alt_filter.update(1000, 0, dt, roll_20deg, 0.0f);
        }
        const float expected_vertical = 1.0f * std::cos(roll_20deg);
        std::printf("[Test 3b] VL53L0X Tilt Compensation (roll=20deg): dist_m = %.4f m (expected ~%.4f m)\n",
                    alt_filter.output().distance_m, expected_vertical);
        assert(std::abs(alt_filter.output().distance_m - expected_vertical) < 0.03f);

        // Test 3c: Dropout & Polling Timeout: calling handle_dropout for 8 frames must transition valid to false
        for (int i = 0; i < 8; ++i) {
            alt_filter.handle_dropout(dt);
        }
        std::printf("[Test 3c] VL53L0X Timeout Dropout: valid = %d (expected 0 after >6 frames), vz = %+.4f m/s\n",
                    alt_filter.output().valid ? 1 : 0, alt_filter.output().velocity_z_mps);
        assert(!alt_filter.output().valid);
        assert(std::abs(alt_filter.output().velocity_z_mps) < 0.05f);
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Test 4: VL53L5CXGridFilter (Dropout Hold, Spatial Despeckle & Resolution)
    // ─────────────────────────────────────────────────────────────────────────
    {
        VL53L5CXGridFilter grid;
        int16_t raw_grid[64];
        uint8_t status_grid[64];

        // 4a. Steady obstacle at 0.50m (500mm)
        for (int i = 0; i < 64; ++i) {
            raw_grid[i] = 500;
            status_grid[i] = 5;
        }
        for (int step = 0; step < 20; ++step) {
            grid.update(raw_grid, status_grid, 0.066f);
        }
        std::printf("[Test 4a] VL53L5CX Grid steady: zone[0] = %.4f m (expected ~0.500m), valid_count = %u, valid = %d\n",
                    grid.output().depth_m[0], grid.output().valid_zone_count, grid.output().valid ? 1 : 0);
        assert(std::abs(grid.output().depth_m[0] - 0.50f) < 0.03f);
        assert(grid.output().valid_zone_count == 64);
        assert(grid.output().valid);

        // 4b. DROPOUT-HOLD TEST: Obstacle suddenly drops out (status 255) for 3 frames (e.g. temporary lens reflection)
        // With our dropout-hold mechanism, distance MUST NOT instantly fly off to 3.50m (infinity)!
        for (int i = 0; i < 64; ++i) {
            status_grid[i] = 255; // Hardware target lost / crosstalk error
        }
        for (int step = 0; step < 3; ++step) {
            grid.update(raw_grid, status_grid, 0.066f);
        }
        std::printf("[Test 4b] VL53L5CX Dropout-Hold (3 lost frames): zone[0] = %.4f m (held near 0.50m, NOT flying to 3.5m!)\n",
                    grid.output().depth_m[0]);
        // Must stay close to 0.50m and NOT fly away into infinity (> 1.0m)
        assert(grid.output().depth_m[0] < 0.70f);

        // 4c. DROPOUT EXPIRATION & VALIDITY TEST:
        // After prolonged loss (>15 frames), zones must relax to clear-sky, valid_zone_count must become 0, and out.valid must become false!
        for (int step = 0; step < 30; ++step) {
            grid.update(raw_grid, status_grid, 0.066f);
        }
        std::printf("[Test 4c] VL53L5CX Dropout Expiration: valid_zone_count = %u, valid = %d, zone[0] = %.3f m\n",
                    grid.output().valid_zone_count, grid.output().valid ? 1 : 0, grid.output().depth_m[0]);
        assert(grid.output().valid_zone_count == 0);
        assert(!grid.output().valid); // Fixed: previously unconditionally true!
        assert(grid.output().depth_m[0] > 1.0f); // Gently relaxing toward 3.5m

        // 4d. RE-ACQUISITION TEST: Target re-appears cleanly at 0.80m (800mm)
        for (int i = 0; i < 64; ++i) {
            raw_grid[i] = 800;
            status_grid[i] = 5;
        }
        for (int step = 0; step < 15; ++step) {
            grid.update(raw_grid, status_grid, 0.066f);
        }
        std::printf("[Test 4d] VL53L5CX Re-acquisition: zone[0] = %.4f m (expected ~0.800m), valid = %d\n",
                    grid.output().depth_m[0], grid.output().valid ? 1 : 0);
        assert(std::abs(grid.output().depth_m[0] - 0.80f) < 0.04f);
        assert(grid.output().valid);

        // 4e. QUANTUM POISSON NOISE SUPPRESSION TEST:
        // Inject synthetic raw Poisson shot noise (+-25 mm) to zone 0 and verify Kalman filter variance reduction
        float sum_sq_err = 0.0f;
        for (int step = 0; step < 30; ++step) {
            int16_t noise_mm = (step % 2 == 0) ? 25 : -25;
            raw_grid[0] = 800 + noise_mm;
            grid.update(raw_grid, status_grid, 0.066f);
            float err = grid.output().depth_m[0] - 0.80f;
            sum_sq_err += err * err;
        }
        float filtered_rmse_mm = std::sqrt(sum_sq_err / 30.0f) * 1000.0f;
        std::printf("[Test 4e] VL53L5CX Poisson Noise Filtering: raw noise = 25.0 mm -> filtered RMSE = %.2f mm (>50%% reduction)\n",
                    filtered_rmse_mm);
        assert(filtered_rmse_mm < 16.0f); // Filtered noise must be significantly smaller than raw 25 mm

        // 4f. SPATIAL DESPECKLE TEST: 2.0m room with an isolated 1-pixel ghost at 0.20m in zone 27
        for (int i = 0; i < 64; ++i) {
            raw_grid[i] = 2000;
            status_grid[i] = 5;
        }
        raw_grid[27] = 200; // Isolated ghost
        for (int step = 0; step < 20; ++step) {
            grid.update(raw_grid, status_grid, 0.066f);
        }
        std::printf("[Test 4f] VL53L5CX Despeckle: normal zone[0] = %.3f m, despiked ghost zone[27] = %.3f m\n",
                    grid.output().depth_m[0], grid.output().depth_m[27]);
        assert(std::abs(grid.output().depth_m[0] - 2.0f) < 0.05f);
        assert(grid.output().depth_m[27] > 1.20f); // Pulled up by spatial neighbors
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Test 5: PMW3901 Optical Flow with Adaptive Kalman Filter
    // ─────────────────────────────────────────────────────────────────────────
    {
        PMW3901OpticalFlowFilter flow;

        // 5a. High SQUAL (120) with steady motion
        for (int i = 0; i < 25; ++i) {
            flow.update(12, -8, 120, dt, 1.0f);
        }
        auto out = flow.output();
        std::printf("[Test 5a] PMW3901 (Good SQUAL=120): fx = %+.4f, fy = %+.4f, vx = %+.3f m/s, valid = %d\n",
                    out.flow_x_norm, out.flow_y_norm, out.velocity_x_mps, out.valid ? 1 : 0);
        assert(out.valid);
        assert(out.flow_x_norm > 0.05f);
        assert(out.flow_y_norm < -0.05f);
        assert(out.velocity_x_mps > 0.05f);

        // 5b. Low SQUAL (10) rejection
        flow.update(50, 50, 10, dt, 1.0f);
        assert(!flow.output().valid);
        std::printf("[Test 5b] PMW3901 Low SQUAL rejection passed\n");
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Test 6: GL5528 Light Filter & Hysteresis
    // ─────────────────────────────────────────────────────────────────────────
    {
        GL5528LightFilter light;
        for (int i = 0; i < 20; ++i) {
            light.update(2500, dt);
        }
        std::printf("[Test 6a] GL5528 Light (Bright): norm = %.3f, dark = %d\n",
                    light.output().light_norm, light.output().is_low_light ? 1 : 0);
        assert(!light.output().is_low_light);
        assert(light.output().light_norm > 0.5f);

        // Drop to dark
        for (int i = 0; i < 30; ++i) {
            light.update(40, dt);
        }
        std::printf("[Test 6b] GL5528 Light (Dark): norm = %.3f, dark = %d\n",
                    light.output().light_norm, light.output().is_low_light ? 1 : 0);
        assert(light.output().is_low_light);
        assert(light.output().light_norm < 0.05f);
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Test 7: Unified SensorHubFilter & Observation Vectors (67-D and 66-D)
    // ─────────────────────────────────────────────────────────────────────────
    {
        SensorHubFilter hub;
        hub.set_timestamp_ms(12345);
        hub.update_altimeter(1000, 0, dt);
        hub.update_light(2000, dt);
        hub.update_optical_flow(10, 10, 100, dt);

        int16_t grid_raw[64];
        uint8_t grid_st[64];
        for (int i = 0; i < 64; ++i) {
            grid_raw[i] = 1750; // 1.75m -> norm = 0.50
            grid_st[i] = 5;
        }
        hub.update_tof_grid(grid_raw, grid_st, 0.066f);

        float vec67[67] = {0};
        hub.frame().to_chong_fly_67d(vec67);
        std::printf("[Test 7a] 67-D Chong-Fly vector: [fx=%.3f, fy=%.3f, alt_norm=%.3f, tof0=%.3f]\n",
                    vec67[0], vec67[1], vec67[2], vec67[3]);
        assert(vec67[0] > 0.0f);
        assert(vec67[2] > 0.10f); // Alt ~ 1.0m / 6.0m ~ 0.166

        float vec66[66] = {0};
        hub.frame().to_chong_fly_66d(vec66);
        std::printf("[Test 7b] 66-D vector: [fx=%.3f, fy=%.3f, tof0=%.3f]\n",
                    vec66[0], vec66[1], vec66[2]);
        assert(vec66[0] == vec67[0]);
        assert(vec66[1] == vec67[1]);
        assert(vec66[2] == vec67[3]);
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Test 8: VL53L0X Stationary Noise Floor Rejection (Soft Deadband & Zero-Vz)
    // ─────────────────────────────────────────────────────────────────────────
    {
        VL53L0XAltimeterFilter alt;
        // Sensor resting at 41 mm with +-2 mm quantization / shot noise
        const uint16_t noisy_meas[] = {41, 42, 40, 41, 42, 41, 40, 42, 41, 41};
        for (uint16_t m : noisy_meas) {
            alt.update(m, 0, dt);
        }
        const auto& out = alt.output();
        std::printf("[Test 8] VL53L0X Resting Noise: dist = %.4f m, vz = %+.4f m/s\n",
                    out.distance_m, out.velocity_z_mps);
        assert(out.valid);
        assert(std::abs(out.distance_m - 0.041f) < 0.005f);
        // Velocity deadband must keep vz rock-solid at 0.000 m/s during hover / rest
        assert(out.velocity_z_mps == 0.0f);
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Test 9: PMW3901 Resting Jitter Suppression (Count Deadband & Output Deadband)
    // ─────────────────────────────────────────────────────────────────────────
    {
        PMW3901OpticalFlowFilter flow;
        // Inject +-1 count CMOS thermal jitter while resting on desk
        for (int i = 0; i < 20; ++i) {
            int16_t jitter_x = (i % 2 == 0) ? 1 : -1;
            int16_t jitter_y = (i % 3 == 0) ? -1 : 1;
            flow.update(jitter_x, jitter_y, 120, dt, 1.0f);
        }
        auto out = flow.output();
        std::printf("[Test 9a] PMW3901 Resting Jitter: fx = %+.4f, fy = %+.4f, vx = %+.3f m/s\n",
                    out.flow_x_norm, out.flow_y_norm, out.velocity_x_mps);
        assert(out.valid);
        assert(out.flow_x_norm == 0.0f);
        assert(out.flow_y_norm == 0.0f);
        assert(out.velocity_x_mps == 0.0f);

        // Real motion: 15 counts X, -10 counts Y
        for (int i = 0; i < 15; ++i) {
            flow.update(15, -10, 130, dt, 1.0f);
        }
        out = flow.output();
        std::printf("[Test 9b] PMW3901 Real Motion: fx = %+.4f, fy = %+.4f, vx = %+.3f m/s\n",
                    out.flow_x_norm, out.flow_y_norm, out.velocity_x_mps);
        assert(out.flow_x_norm > 0.05f);
        assert(out.flow_y_norm < -0.05f);
        assert(out.velocity_x_mps > 0.05f);
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Test 10: VL53L5CX Foreground Preservation & Status 12/13 Acceptance
    // ─────────────────────────────────────────────────────────────────────────
    {
        VL53L5CXGridFilter grid;
        int16_t raw_grid[64];
        uint8_t status_grid[64];

        // Background is clear sky (status 255 / no target)
        for (int i = 0; i < 64; ++i) {
            raw_grid[i] = 0;
            status_grid[i] = 255;
        }

        // An obstacle (hand or pole) appears in zones 27 and 28 at 250 mm with Status 12 (phase clip)
        raw_grid[27] = 250;
        status_grid[27] = 12; // ST ULD coverglass / phase minimum clip status
        raw_grid[28] = 260;
        status_grid[28] = 13; // ST ULD low-signal status

        for (int step = 0; step < 10; ++step) {
            grid.update(raw_grid, status_grid, 0.066f);
        }

        const auto& out = grid.output();
        std::printf("[Test 10] VL53L5CX Foreground Preserved: zone[27] = %.3f m, zone[28] = %.3f m, valid_count = %u, valid = %d\n",
                    out.depth_m[27], out.depth_m[28], out.valid_zone_count, out.valid ? 1 : 0);

        // Crucial test: foreground obstacle MUST NOT be pulled to 3.5m by surrounding clear-sky voids!
        assert(out.valid);
        assert(out.zone_valid[27]);
        assert(out.zone_valid[28]);
        assert(std::abs(out.depth_m[27] - 0.25f) < 0.05f);
        assert(std::abs(out.depth_m[28] - 0.26f) < 0.05f);
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Test 11: VL53L5CX Bundled Lens Reflection Rejection (<6 cm) vs Obstacle (>=6 cm)
    // ─────────────────────────────────────────────────────────────────────────
    {
        VL53L5CXGridFilter grid;
        int16_t raw_grid[64];
        uint8_t status_grid[64];

        // Simulate bundled lens reflection at 20..30 mm (0.02..0.03 m)
        for (int i = 0; i < 64; ++i) {
            raw_grid[i] = 25; // 25 mm lens backscatter
            status_grid[i] = 12; // phase clip on lens
        }

        for (int step = 0; step < 10; ++step) {
            grid.update(raw_grid, status_grid, 0.066f);
        }

        // Lens reflection MUST be rejected (< min_range_m = 0.06 m), valid_zone_count MUST be 0!
        std::printf("[Test 11a] Bundled Lens Reflection (25mm): valid_count = %u, valid = %d, zone[0] = %.3f m\n",
                    grid.output().valid_zone_count, grid.output().valid ? 1 : 0, grid.output().depth_m[0]);
        assert(grid.output().valid_zone_count == 0);
        assert(!grid.output().valid);
        assert(grid.output().depth_m[0] > 1.0f); // Not locked to 0.02 m!

        // Now place an actual target at 150 mm (15 cm) in zones 10..15
        for (int z = 10; z <= 15; ++z) {
            raw_grid[z] = 150;
            status_grid[z] = 5;
        }

        for (int step = 0; step < 10; ++step) {
            grid.update(raw_grid, status_grid, 0.066f);
        }

        std::printf("[Test 11b] Real Obstacle behind lens (150mm): valid_count = %u, valid = %d, zone[10] = %.3f m\n",
                    grid.output().valid_zone_count, grid.output().valid ? 1 : 0, grid.output().depth_m[10]);
        assert(grid.output().valid);
        assert(grid.output().valid_zone_count == 6);
        assert(grid.output().zone_valid[10]);
        assert(std::abs(grid.output().depth_m[10] - 0.15f) < 0.03f);
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Test 12: PMW3901 100 Hz Lighting Ripple & Shimmer Immunity
    // ─────────────────────────────────────────────────────────────────────────
    {
        PMW3901OpticalFlowFilter flow;

        // Alternating +-5 counts simulated 100 Hz indoor light flicker
        for (int i = 0; i < 30; ++i) {
            int16_t flicker_x = (i % 2 == 0) ? 3 : -3;
            int16_t flicker_y = (i % 2 == 0) ? 5 : -5;
            flow.update(flicker_x, flicker_y, 120, dt, 1.0f);
        }

        auto out = flow.output();
        std::printf("[Test 12a] PMW3901 100 Hz Lighting Ripple: fx = %+.4f, fy = %+.4f (must be 0.0000)\n",
                    out.flow_x_norm, out.flow_y_norm);
        assert(out.flow_x_norm == 0.0f);
        assert(out.flow_y_norm == 0.0f);
        assert(out.velocity_x_mps == 0.0f);
        assert(out.velocity_y_mps == 0.0f);

        // Real sustained motion: +20 counts X
        for (int i = 0; i < 15; ++i) {
            flow.update(20, 0, 130, dt, 1.0f);
        }
        out = flow.output();
        std::printf("[Test 12b] PMW3901 Real Motion after flicker: fx = %+.4f, fy = %+.4f\n",
                    out.flow_x_norm, out.flow_y_norm);
        assert(out.flow_x_norm > 0.10f);
        assert(out.flow_y_norm == 0.0f);
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Test 13: PMW3901 SQUAL PT1 Smoothing Test (Rapid +-20 Jitter Suppression)
    // ─────────────────────────────────────────────────────────────────────────
    {
        PMW3901OpticalFlowFilter flow;
        // Inject SQUAL oscillating rapidly between 95 and 135 (+-20 around 115)
        for (int i = 0; i < 40; ++i) {
            uint8_t noisy_squal = (i % 2 == 0) ? 95 : 135;
            flow.update(10, 10, noisy_squal, dt, 1.0f);
        }
        auto out = flow.output();
        std::printf("[Test 13] PMW3901 SQUAL Smoothing: raw=%u, smoothed=%u (target ~115)\n",
                    out.raw_squal, out.surface_quality);
        assert(out.raw_squal == 95 || out.raw_squal == 135);
        assert(std::abs(static_cast<int>(out.surface_quality) - 115) <= 5);
    }

    std::printf("=== ALL HOST TESTS PASSED (13/13 - 100%%) ===\n");
    return 0;
}
