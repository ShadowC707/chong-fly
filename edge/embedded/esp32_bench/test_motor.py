#!/usr/bin/env python3
"""Safe single-motor spin tester over Betaflight MSP_SET_MOTOR (cmd 214).
Usage: python3 test_motor.py <1|2|3|4> [seconds=2.5] [throttle=1085]
Max throttle is hard-capped at 1120. Always stops all motors on exit/Ctrl+C.
"""
import serial
import struct
import sys
import time

PORT = "/dev/serial/by-id/usb-Betaflight_Betaflight_STM32G473_304739433235-if00"


def msp_set_motors(ser: serial.Serial, vals: list[int]) -> None:
    payload = struct.pack("<8H", *vals)
    crc = len(payload) ^ 214
    for b in payload:
        crc ^= b
    ser.write(b"$M<" + bytes([len(payload), 214]) + payload + bytes([crc]))
    ser.flush()


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("1", "2", "3", "4"):
        print("Використання: test_motor.py <1|2|3|4> [секунд=2.5] [оберти=1085]")
        sys.exit(1)

    m_num = int(sys.argv[1])
    dur = min(5.0, float(sys.argv[2])) if len(sys.argv) >= 3 else 2.5
    thr = min(1120, max(1040, int(sys.argv[3]))) if len(sys.argv) >= 4 else 1085

    vals = [1000] * 8
    vals[m_num - 1] = thr

    ser = serial.Serial(PORT, 115200, timeout=0.5)
    time.sleep(0.1)
    try:
        print(f"Кручу Мотор {m_num} на {thr} протягом {dur:.1f} с... (Ctrl+C — миттєва зупинка)")
        msp_set_motors(ser, vals)
        time.sleep(dur)
    finally:
        msp_set_motors(ser, [1000] * 8)
        time.sleep(0.1)
        ser.close()
        print(f"Мотор {m_num} зупинено (1000).")


if __name__ == "__main__":
    main()
