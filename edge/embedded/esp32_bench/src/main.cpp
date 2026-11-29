/**
 * @file main.cpp
 * @brief Pure 50 Hz CRSF TX test on Serial1 (RX=17, TX=18 @ 420000) without Wi-Fi.
 * Isolates whether 420k baud CRSF drops are caused by Wi-Fi or wire/protocol.
 */
#include <Arduino.h>
#include <cstring>

static constexpr int kCrsfRxPin = 17;
static constexpr int kCrsfTxPin = 18;
static constexpr uint32_t kCrsfBaud = 420000;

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

static uint16_t us_to_crsf(uint16_t us) {
    return static_cast<uint16_t>(((static_cast<int32_t>(us) - 1500) * 8) / 5 + 992);
}

static void send_crsf(uint16_t a, uint16_t e, uint16_t t, uint16_t r) {
    uint16_t c[16];
    c[0] = us_to_crsf(a);
    c[1] = us_to_crsf(e);
    c[2] = us_to_crsf(t);
    c[3] = us_to_crsf(r);
    for (int i = 4; i < 16; ++i) c[i] = us_to_crsf(1000);

    uint8_t pkt[26];
    pkt[0] = 0xC8;
    pkt[1] = 24;
    pkt[2] = 0x16;
    std::memset(&pkt[3], 0, 22);
    uint32_t bit_pos = 0;
    for (int i = 0; i < 16; ++i) {
        uint32_t val = c[i] & 0x7FFu;
        for (int b = 0; b < 11; ++b) {
            if (val & (1u << b)) pkt[3 + (bit_pos >> 3)] |= static_cast<uint8_t>(1u << (bit_pos & 7u));
            ++bit_pos;
        }
    }
    pkt[25] = crc8_dvb_s2(&pkt[2], 23);
    Serial1.write(pkt, sizeof(pkt));
}

void setup() {
    Serial.begin(115200);
    Serial1.begin(kCrsfBaud, SERIAL_8N1, kCrsfRxPin, kCrsfTxPin);
}

void loop() {
    while (Serial1.available()) Serial1.read();
    send_crsf(1500, 1500, 1000, 1500);
    delay(20);  // Exact 50 Hz
}
