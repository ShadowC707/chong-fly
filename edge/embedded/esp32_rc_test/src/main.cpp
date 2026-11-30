/**
 * @file main.cpp
 * @brief Hybrid Wi-Fi UDP -> CRSF RC (Serial1 @ 420000, 50 Hz) + MSP Telemetry (Serial2 @ 115200) for ESP32-S3.
 *
 * Confirmed Wiring (2026-11-26):
 *   Serial1 (RC -> AIO UART1 RX_SERIAL / CRSF @ 420000):
 *     AIO T1 -> ESP32 GPIO 17 (RX1)  [incoming CRSF telemetry drained/ignored]
 *     AIO R1 -> ESP32 GPIO 18 (TX1)
 *   Serial2 (Telemetry <-> AIO UART2 MSP @ 115200):
 *     AIO T2 (gray)  -> ESP32 GPIO 14 (RX2)
 *     AIO R2 (white) -> ESP32 GPIO 6  (TX2)
 *   Notes: GPIO 16 physically broken; GPIO 15/21/38 suspect (0V on HIGH test).
 *
 * Safety mechanisms:
 *   1. Starts DISARMED (Throttle=1000, AUX1=1000).
 *   2. 200 ms UDP watchdog & KILL flag: immediately sets Throttle=1000 & AUX1=1000,
 *      sends 5 CRSF DISARM frames (100 ms), then stops CRSF transmission so Betaflight's
 *      native RX_SERIAL failsafe (RXLOSS -> DROP) also engages.
 *   3. Polls MSP_ATTITUDE (cmd 108) and MSP_ANALOG (cmd 110) over Serial2 for live telemetry.
 */

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <cstring>
#include "secrets.h"

// ── Hardware UARTs <-> Betaflight AIO ────────────────────────────────────────
static constexpr int kCrsfRxPin = 17;     // AIO T1 -> ESP32 RX1
static constexpr int kCrsfTxPin = 18;     // AIO R1 -> ESP32 TX1
static constexpr int kMspRxPin  = 14;     // AIO T2 (gray)  -> ESP32 RX2
static constexpr int kMspTxPin  = 6;      // AIO R2 (white) -> ESP32 TX2
static constexpr uint32_t kCrsfBaud = 420000;
static constexpr uint32_t kMspBaud  = 115200;

// ── Wi-Fi STA (with 10s SoftAP Fallback) & UDP Settings ──────────────────────
static constexpr const char* kApSsid = WIFI_AP_SSID;
static constexpr const char* kApPass = WIFI_AP_PASS;
static constexpr uint32_t kStaConnectTimeoutMs = 10000;
static constexpr uint16_t kUdpPort = 4210;
static bool wifi_is_sta = false;
static String wifi_ip_str = "0.0.0.0";

// ── Timing & Safety Constants ────────────────────────────────────────────────
static constexpr uint32_t kCrsfPeriodMs = 20;        // 50 Hz CRSF RC
static constexpr uint32_t kUdpTimeoutMs = 200;       // 200 ms failsafe timeout
static constexpr uint8_t kDisarmBurstFrames = 5;     // 5 frames (100 ms) of DISARM before silence
static constexpr uint32_t kMspPollPeriodMs = 100;    // 10 Hz alternating ATTITUDE / ANALOG
static constexpr uint32_t kTelemTxPeriodMs = 200;    // 5 Hz UDP telemetry back to sender
static constexpr uint16_t kPacketMagic = 0xCF50;
static constexpr uint16_t kTelemMagic  = 0xCF51;
static constexpr uint8_t kFlagKill = 0x01;

static constexpr uint8_t kMspAttitudeCmd = 108;
static constexpr uint8_t kMspAnalogCmd   = 110;

#pragma pack(push, 1)
struct RcUdpPacket {
    uint16_t magic;      // 0xCF50
    uint16_t seq;        // Monotonic sequence number
    uint16_t ch[8];      // AETR1234: Roll, Pitch, Throttle, Yaw, AUX1(ARM), AUX2, AUX3, AUX4
    uint8_t flags;       // bit 0 = KILL
    uint8_t crc8;        // XOR of all preceding bytes
};
struct TelemUdpPacket {
    uint16_t magic;      // 0xCF51
    uint16_t vbat_cv;    // 0.01 V
    int16_t  amps_ca;    // 0.01 A
    uint16_t mah;        // mAh drawn
    int16_t  roll_d;     // 0.1 deg
    int16_t  pitch_d;    // 0.1 deg
    int16_t  yaw_d;      // 1 deg
    uint8_t  flags;      // bit0=analog_ok, bit1=att_ok, bit2=msp_fresh
    uint8_t  crc8;       // XOR of bytes [0..14]
};
#pragma pack(pop)
static_assert(sizeof(RcUdpPacket) == 22, "RcUdpPacket must be 22 bytes");
static_assert(sizeof(TelemUdpPacket) == 16, "TelemUdpPacket must be 16 bytes");

struct MspTelemetry {
    float roll_deg = 0.0f;
    float pitch_deg = 0.0f;
    int16_t yaw_deg = 0;
    float vbat_v = 0.0f;
    uint16_t mah_drawn = 0;
    float amps_a = 0.0f;
    bool att_ok = false;
    bool analog_ok = false;
    uint32_t last_rx_ms = 0;
};

static WiFiUDP udp;
static uint16_t active_ch[8] = {1500, 1500, 1000, 1500, 1000, 1000, 1000, 1000};
static uint32_t last_valid_udp_ms = 0;
static uint32_t last_crsf_ms = 0;
static uint32_t last_crsf_stats_ms = 0;
static uint32_t crsf_tx_cnt = 0;
static uint32_t last_msp_poll_ms = 0;
static uint32_t last_telem_tx_ms = 0;
static uint32_t last_log_ms = 0;
static IPAddress last_sender_ip;
static uint16_t last_sender_port = 0;
static bool has_sender = false;
static bool link_active = false;
static bool kill_latched = false;
static uint8_t disarm_burst_remaining = 0;
static bool poll_toggle = false;
static MspTelemetry telem{};

// Non-blocking MSPv1 parser state for Serial2
enum class MspState : uint8_t { IDLE, HEADER_M, HEADER_DIR, LEN, CMD, PAYLOAD, CRC };
static MspState msp_state = MspState::IDLE;
static uint8_t msp_len = 0;
static uint8_t msp_cmd = 0;
static uint8_t msp_crc = 0;
static uint8_t msp_idx = 0;
static uint8_t msp_buf[64];

static uint16_t clamp_rc(uint16_t v) {
    if (v < 1000) return 1000;
    if (v > 2000) return 2000;
    return v;
}

static uint8_t calc_xor(const uint8_t* data, size_t len) {
    uint8_t c = 0;
    for (size_t i = 0; i < len; ++i) c ^= data[i];
    return c;
}

static uint8_t crc8_dvb_s2(const uint8_t* data, size_t len) {
    uint8_t crc = 0;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 0x80) ? static_cast<uint8_t>((crc << 1) ^ 0xD5) : static_cast<uint8_t>(crc << 1);
        }
    }
    return crc;
}

/**
 * @brief Converts microseconds [1000..2000] to CRSF 11-bit channel ticks [192..1792] (center 992).
 */
static uint16_t us_to_crsf(uint16_t us) {
    const int32_t clamped = static_cast<int32_t>(clamp_rc(us));
    const int32_t ticks = ((clamped - 1500) * 8) / 5 + 992;
    if (ticks < 172) return 172;
    if (ticks > 1811) return 1811;
    return static_cast<uint16_t>(ticks);
}

/**
 * @brief Sends a 26-byte CRSF RC_CHANNELS_PACKED (0x16) frame on Serial1 @ 420000 baud.
 */
static void send_crsf_frame(const uint16_t ch[8]) {
    uint16_t c[16];
    for (int i = 0; i < 16; ++i) {
        c[i] = (i < 8) ? us_to_crsf(ch[i]) : 992;  // Unused channels centered
    }

    uint8_t pkt[26];
    pkt[0] = 0xC8;  // CRSF_ADDRESS_FLIGHT_CONTROLLER
    pkt[1] = 24;    // Frame length: type(1) + payload(22) + crc(1)
    pkt[2] = 0x16;  // CRSF_FRAMETYPE_RC_CHANNELS_PACKED

    // Pack 16 x 11-bit channels into 22 bytes (little-endian bitstream)
    std::memset(&pkt[3], 0, 22);
    uint32_t bit_pos = 0;
    for (int i = 0; i < 16; ++i) {
        uint32_t val = c[i] & 0x7FFu;
        for (int b = 0; b < 11; ++b) {
            if (val & (1u << b)) {
                pkt[3 + (bit_pos >> 3)] |= static_cast<uint8_t>(1u << (bit_pos & 7u));
            }
            ++bit_pos;
        }
    }

    pkt[25] = crc8_dvb_s2(&pkt[2], 23);  // CRC over type + payload
    Serial1.write(pkt, sizeof(pkt));
}

/**
 * @brief Sends CRSF_FRAMETYPE_LINK_STATISTICS (0x14) so Betaflight clears RXLOSS & reports LQ=100%.
 */
static void send_crsf_link_stats() {
    uint8_t pkt[14];
    pkt[0]  = 0xC8;  // CRSF_ADDRESS_FLIGHT_CONTROLLER
    pkt[1]  = 12;    // type(1) + payload(10) + crc(1)
    pkt[2]  = 0x14;  // CRSF_FRAMETYPE_LINK_STATISTICS
    pkt[3]  = 50;    // uplink RSSI ant1 (-50 dBm)
    pkt[4]  = 50;    // uplink RSSI ant2 (-50 dBm)
    pkt[5]  = 100;   // uplink Link Quality (100%)
    pkt[6]  = 10;    // uplink SNR (+10 dB)
    pkt[7]  = 0;     // active antenna
    pkt[8]  = 2;     // RF mode (50 Hz)
    pkt[9]  = 1;     // uplink TX power (25 mW)
    pkt[10] = 50;    // downlink RSSI (-50 dBm)
    pkt[11] = 100;   // downlink Link Quality (100%)
    pkt[12] = 10;    // downlink SNR (+10 dB)
    pkt[13] = crc8_dvb_s2(&pkt[2], 11);
    Serial1.write(pkt, sizeof(pkt));
}

static void send_msp_request(uint8_t cmd) {
    const uint8_t req[6] = {'$', 'M', '<', 0, cmd, cmd};
    Serial2.write(req, sizeof(req));
}

static void handle_msp_packet(uint8_t cmd, const uint8_t* data, uint8_t len) {
    telem.last_rx_ms = millis();
    if (cmd == kMspAttitudeCmd && len >= 6) {
        int16_t roll_d = static_cast<int16_t>(data[0] | (data[1] << 8));
        int16_t pitch_d = static_cast<int16_t>(data[2] | (data[3] << 8));
        int16_t yaw_d = static_cast<int16_t>(data[4] | (data[5] << 8));
        telem.roll_deg = roll_d * 0.1f;
        telem.pitch_deg = pitch_d * 0.1f;
        telem.yaw_deg = yaw_d;
        telem.att_ok = true;
    } else if (cmd == kMspAnalogCmd && len >= 7) {
        const uint8_t vbat_legacy = data[0];
        telem.mah_drawn = static_cast<uint16_t>(data[1] | (data[2] << 8));
        const int16_t amps_cA = static_cast<int16_t>(data[5] | (data[6] << 8));
        telem.amps_a = amps_cA * 0.01f;
        if (len >= 9) {
            const uint16_t vbat_cv = static_cast<uint16_t>(data[7] | (data[8] << 8));
            telem.vbat_v = vbat_cv * 0.01f;
        } else {
            telem.vbat_v = vbat_legacy * 0.1f;
        }
        telem.analog_ok = true;
    }
}

static void pump_msp_rx() {
    while (Serial2.available()) {
        const uint8_t b = static_cast<uint8_t>(Serial2.read());
        switch (msp_state) {
            case MspState::IDLE:
                if (b == '$') msp_state = MspState::HEADER_M;
                break;
            case MspState::HEADER_M:
                msp_state = (b == 'M') ? MspState::HEADER_DIR : MspState::IDLE;
                break;
            case MspState::HEADER_DIR:
                msp_state = (b == '>') ? MspState::LEN : MspState::IDLE;
                break;
            case MspState::LEN:
                msp_len = b;
                msp_crc = b;
                msp_idx = 0;
                msp_state = (msp_len <= sizeof(msp_buf)) ? MspState::CMD : MspState::IDLE;
                break;
            case MspState::CMD:
                msp_cmd = b;
                msp_crc ^= b;
                msp_state = (msp_len > 0) ? MspState::PAYLOAD : MspState::CRC;
                break;
            case MspState::PAYLOAD:
                msp_buf[msp_idx++] = b;
                msp_crc ^= b;
                if (msp_idx >= msp_len) msp_state = MspState::CRC;
                break;
            case MspState::CRC:
                if (b == msp_crc) {
                    handle_msp_packet(msp_cmd, msp_buf, msp_len);
                }
                msp_state = MspState::IDLE;
                break;
        }
    }
}

static void set_safe_disarm_channels() {
    active_ch[0] = 1500;  // Roll center
    active_ch[1] = 1500;  // Pitch center
    active_ch[2] = 1000;  // Throttle MIN
    active_ch[3] = 1500;  // Yaw center
    active_ch[4] = 1000;  // AUX1 = DISARM
    active_ch[5] = 1000;  // AUX2
    active_ch[6] = 1000;  // AUX3
    active_ch[7] = 1000;  // AUX4
}

void setup() {
    Serial.begin(115200);
    delay(600);

    set_safe_disarm_channels();
    Serial1.begin(kCrsfBaud, SERIAL_8N1, kCrsfRxPin, kCrsfTxPin);
    Serial2.begin(kMspBaud, SERIAL_8N1, kMspRxPin, kMspTxPin);

    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);
    WiFi.begin(WIFI_STA_SSID, WIFI_STA_PASS);
    Serial.printf("\n[WIFI] Connecting to STA SSID '%s' (timeout %lu ms)...",
                  WIFI_STA_SSID, static_cast<unsigned long>(kStaConnectTimeoutMs));
    const uint32_t t0 = millis();
    while (WiFi.status() != WL_CONNECTED && (millis() - t0 < kStaConnectTimeoutMs)) {
        delay(250);
        Serial.print(".");
    }
    Serial.println();

    if (WiFi.status() == WL_CONNECTED) {
        wifi_is_sta = true;
        wifi_ip_str = WiFi.localIP().toString();
        Serial.printf("[WIFI] STA connected! IP: %s | UDP port: %u\n", wifi_ip_str.c_str(), kUdpPort);
    } else {
        wifi_is_sta = false;
        WiFi.disconnect(true);
        delay(100);
        WiFi.mode(WIFI_AP);
        WiFi.softAP(kApSsid, kApPass, 6 /*channel*/, 0 /*visible*/, 2 /*max conn*/);
        wifi_ip_str = WiFi.softAPIP().toString();
        Serial.printf("[WIFI] STA timeout -> Fallback SoftAP '%s' | IP: %s | UDP port: %u\n",
                      kApSsid, wifi_ip_str.c_str(), kUdpPort);
    }
    udp.begin(kUdpPort);

    Serial.println("=== Chong-Fly Hybrid: Wi-Fi UDP -> CRSF (Serial1 @ 420k, 50Hz) + MSP (Serial2) ===");
    Serial.printf("Serial1 CRSF: RX=GPIO%d, TX=GPIO%d @ %lu baud\n",
                  kCrsfRxPin, kCrsfTxPin, static_cast<unsigned long>(kCrsfBaud));
    Serial.printf("Serial2 MSP : RX=GPIO%d, TX=GPIO%d @ %lu baud\n",
                  kMspRxPin, kMspTxPin, static_cast<unsigned long>(kMspBaud));
}

void loop() {
    const uint32_t now = millis();

    // Drain any incoming CRSF telemetry from AIO on Serial1 so RX buffer never overflows
    while (Serial1.available()) {
        Serial1.read();
    }

    // 1. Poll incoming UDP packets (drain to freshest packet)
    int pkt_size = 0;
    while ((pkt_size = udp.parsePacket()) > 0) {
        if (pkt_size == sizeof(RcUdpPacket)) {
            RcUdpPacket pkt{};
            udp.read(reinterpret_cast<uint8_t*>(&pkt), sizeof(pkt));
            const uint8_t expected_crc = calc_xor(reinterpret_cast<const uint8_t*>(&pkt), sizeof(pkt) - 1);
            if (pkt.magic == kPacketMagic && pkt.crc8 == expected_crc) {
                last_valid_udp_ms = now;
                last_sender_ip = udp.remoteIP();
                last_sender_port = udp.remotePort();
                has_sender = (last_sender_port != 0);
                if (pkt.flags & kFlagKill) {
                    kill_latched = true;
                    set_safe_disarm_channels();
                    disarm_burst_remaining = kDisarmBurstFrames;
                } else {
                    kill_latched = false;
                    link_active = true;
                    for (int i = 0; i < 8; ++i) {
                        active_ch[i] = clamp_rc(pkt.ch[i]);
                    }
                }
            }
        } else {
            udp.clear();
        }
    }

    // 2. 200 ms UDP Watchdog Failsafe
    if (link_active && (now - last_valid_udp_ms > kUdpTimeoutMs)) {
        link_active = false;
        set_safe_disarm_channels();
        disarm_burst_remaining = kDisarmBurstFrames;
        Serial.println("[FAILSAFE] UDP timeout (>200 ms) -> Throttle=1000, DISARM!");
    }

    // 3. 50 Hz CRSF RC transmission on Serial1 (staggered 10 Hz LINK_STATISTICS 0x14 by 10 ms)
    if (now - last_crsf_ms >= kCrsfPeriodMs) {
        last_crsf_ms = now;
        if (link_active && !kill_latched) {
            send_crsf_frame(active_ch);
            ++crsf_tx_cnt;
        } else if (disarm_burst_remaining > 0) {
            set_safe_disarm_channels();
            send_crsf_frame(active_ch);
            ++crsf_tx_cnt;
            --disarm_burst_remaining;
        }
        // After 5 DISARM frames (100 ms), stop sending CRSF so Betaflight's
        // native RX_SERIAL failsafe (RXLOSS -> DROP) also engages.
    }
    if (link_active && !kill_latched && (now - last_crsf_ms >= 10) && (now - last_crsf_stats_ms >= 100)) {
        last_crsf_stats_ms = now;
        send_crsf_link_stats();
    }

    // 4. 10 Hz alternating MSP_ATTITUDE / MSP_ANALOG polling on Serial2
    pump_msp_rx();
    if (now - last_msp_poll_ms >= kMspPollPeriodMs) {
        last_msp_poll_ms = now;
        poll_toggle = !poll_toggle;
        send_msp_request(poll_toggle ? kMspAttitudeCmd : kMspAnalogCmd);
    }

    // 4b. 5 Hz UDP telemetry packet back to active laptop sender (vbat, amps, attitude)
    if (has_sender && (now - last_telem_tx_ms >= kTelemTxPeriodMs)) {
        last_telem_tx_ms = now;
        const bool msp_fresh = (telem.last_rx_ms > 0) && (now - telem.last_rx_ms < 1000);
        TelemUdpPacket tp{};
        tp.magic   = kTelemMagic;
        tp.vbat_cv = static_cast<uint16_t>(telem.vbat_v * 100.0f + 0.5f);
        tp.amps_ca = static_cast<int16_t>(telem.amps_a * 100.0f);
        tp.mah     = telem.mah_drawn;
        tp.roll_d  = static_cast<int16_t>(telem.roll_deg * 10.0f);
        tp.pitch_d = static_cast<int16_t>(telem.pitch_deg * 10.0f);
        tp.yaw_d   = telem.yaw_deg;
        tp.flags   = (telem.analog_ok ? 0x01 : 0) | (telem.att_ok ? 0x02 : 0) | (msp_fresh ? 0x04 : 0);
        tp.crc8    = calc_xor(reinterpret_cast<const uint8_t*>(&tp), sizeof(tp) - 1);
        udp.beginPacket(last_sender_ip, last_sender_port);
        udp.write(reinterpret_cast<const uint8_t*>(&tp), sizeof(tp));
        udp.endPacket();
    }

    // 5. 2 Hz status log over USB Serial (NON-BLOCKING: never stall CRSF if USB host isn't reading!)
    if (now - last_log_ms >= 500) {
        last_log_ms = now;
        if (Serial && Serial.availableForWrite() >= 96) {
            const char* state = kill_latched ? "KILL" : (link_active ? "LINK_OK" : "FAILSAFE");
            const bool msp_fresh = (telem.last_rx_ms > 0) && (now - telem.last_rx_ms < 1000);
            Serial.printf("[%s|%s %s] tx=%lu A=%u E=%u T=%u R=%u ARM=%u | MSP:%s V=%.2f R=%+.1f P=%+.1f Y=%d\n",
                          state,
                          wifi_is_sta ? "STA" : "AP",
                          wifi_ip_str.c_str(),
                          static_cast<unsigned long>(crsf_tx_cnt),
                          active_ch[0], active_ch[1], active_ch[2], active_ch[3], active_ch[4],
                          msp_fresh ? "OK" : "NO",
                          telem.vbat_v,
                          telem.roll_deg, telem.pitch_deg, telem.yaw_deg);
        }
    }
}
