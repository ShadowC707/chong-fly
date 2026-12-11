"""Binary codec for edge/embedded/esp32_flight/include/flight_protocol.hpp.

Layout facts (verified against the C++ header, see tests/test_flight_link_protocol.py):
  * every struct sits inside `#pragma pack(push, 1)` -> no padding, offsets are
    plain running sums of field widths;
  * the ESP32-S3 (Xtensa LX7) is little-endian -> struct prefix '<';
  * 0xCF52 telemetry: 264 bytes, trailing CRC16-CCITT (poly 0x1021, init 0xFFFF,
    no reflection, no final xor) over the first 262 bytes, stored little-endian;
  * 0xCF53 AUTO setpoint: 18 bytes, trailing XOR crc8 over the first 17 bytes
    (the header comment says "20-byte", the static_assert and the firmware say 18);
  * 0xCF54 RC: 31 bytes, XOR crc8 over the first 30 bytes.
Pure stdlib; no NumPy.
"""
from dataclasses import make_dataclass
from enum import IntEnum
import struct

MAGIC_LEGACY_RC = 0xCF50
MAGIC_FLIGHT_RC = 0xCF54
MAGIC_AUTO_SETPOINT = 0xCF53
MAGIC_TELEMETRY = 0xCF52

TELEMETRY_SIZE = 264
AUTO_SETPOINT_SIZE = 18
FLIGHT_RC_SIZE = 31
MAX_TTL_MS = 40


class FlightMode(IntEnum):
    M0_SENSORS = 0
    M1_HOVER = 1
    M2_CALM = 2
    M3_NORMAL = 3
    M4_UNLIMITED = 4
    M5_AUTO = 5


class ModeReason(IntEnum):
    BOOT = 0
    USER_REQ = 1
    DENY_STICKS_NOT_CENTER = 2
    DENY_NO_HOVER_CAL = 3
    DENY_M4_COMBO_REQUIRED = 4
    DENY_AUTO_DISABLED = 5
    ALT_FAIL_HOLD_1S = 6
    ALT_FAIL_FALLBACK_M3 = 7
    STICK_OVERRIDE_TO_M2 = 8
    TILT_OVER_60_DISARM = 9
    LINK_LOSS_DISARM = 10
    KILL_SWITCH = 11
    AUTO_LEASE_EXPIRED = 12


# FlightRcUdpPacket::flags
RC_FLAG_KILL = 0x01
RC_FLAG_M4_UNLOCK_COMBO = 0x02
RC_FLAG_SET_HOVER_PWM = 0x04
RC_FLAG_ALT_GAIN_1X = 0x08
RC_FLAG_ENABLE_AUTO = 0x10

# FlightTelemUdpPacket::status_flags
STATUS_ARMED = 1 << 0
STATUS_KILL_LATCHED = 1 << 1
STATUS_LINK_OK = 1 << 2
STATUS_ALT_VALID = 1 << 3
STATUS_FLOW_VALID = 1 << 4
STATUS_TOF_VALID = 1 << 5
STATUS_MSP_FRESH = 1 << 6
STATUS_HOVER_CALIBRATED = 1 << 7
STATUS_ALT_FAIL_HOLD = 1 << 8
STATUS_ALT_FAIL_MANUAL_LATCH = 1 << 9
STATUS_TOF_I2C_400K_FALLBACK = 1 << 10
STATUS_ALT_GAIN_1X = 1 << 11

# AutoSetpointUdpPacket::flags
AUTO_FLAG_VALID = 0x01


class ProtocolError(ValueError):
    """A datagram is not a well-formed packet. `code` is a stable short reason."""

    def __init__(self, code, detail=''):
        super().__init__(code+(': '+detail if detail else ''))
        self.code = code


def xor_crc8(data):
    c = 0
    for b in data:
        c ^= b
    return c


def crc16_ccitt(data):
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


# (C++ member name, struct code, element count) in declaration order.
TELEMETRY_FIELDS = (
    ('magic', 'H', 1), ('seq', 'I', 1), ('esp_ts_us', 'I', 1), ('echo_client_ts_us', 'I', 1),
    ('crsf_period_us', 'H', 1), ('msp_crc_errors', 'H', 1),
    ('active_mode', 'B', 1), ('prev_mode', 'B', 1), ('mode_reason', 'B', 1),
    ('status_flags', 'H', 1), ('hover_cal_pwm', 'H', 1), ('hover_est_pwm', 'H', 1),
    ('hover_est_samples', 'H', 1), ('target_height_mm', 'h', 1),
    ('msp_att_age_ms', 'H', 1), ('msp_imu_age_ms', 'H', 1), ('alt_age_ms', 'H', 1),
    ('flow_age_ms', 'H', 1), ('tof_age_ms', 'H', 1),
    ('roll_deg_x10', 'h', 1), ('pitch_deg_x10', 'h', 1), ('yaw_deg', 'h', 1),
    ('acc_raw', 'h', 3), ('gyro_raw', 'h', 3),
    ('crsf_ch', 'H', 4), ('msp_rc', 'H', 5), ('motor_out', 'H', 4), ('rpm', 'I', 4),
    ('dshot_err_x100', 'H', 4),
    ('vbat_cv', 'H', 1), ('amps_ca', 'h', 1), ('mah', 'H', 1),
    ('alt_slant_mm', 'H', 1), ('alt_height_mm', 'h', 1), ('alt_vz_mms', 'h', 1),
    ('alt_sample_id', 'H', 1),
    ('flow_dx', 'h', 1), ('flow_dy', 'h', 1), ('flow_vx_mms', 'h', 1), ('flow_vy_mms', 'h', 1),
    ('flow_squal', 'B', 1),
    ('tof_sample_id', 'H', 1), ('tof_dist_mm', 'H', 64),
    ('crc16', 'H', 1),
)
AUTO_SETPOINT_FIELDS = (('magic', 'H', 1), ('sensor_seq_echo', 'I', 1), ('ttl_ms', 'H', 1),
                        ('trpy_pwm', 'H', 4), ('flags', 'B', 1), ('crc8', 'B', 1))
FLIGHT_RC_FIELDS = (('magic', 'H', 1), ('seq', 'H', 1), ('client_ts_us', 'I', 1), ('ch', 'H', 8),
                    ('req_mode', 'B', 1), ('flags', 'B', 1), ('hover_cal_pwm', 'H', 1),
                    ('target_alt_mm', 'h', 1), ('crc8', 'B', 1))


def _struct(fields):
    return struct.Struct('<'+''.join((str(n) if n > 1 else '')+c for _, c, n in fields))


TELEMETRY_STRUCT = _struct(TELEMETRY_FIELDS)
AUTO_SETPOINT_STRUCT = _struct(AUTO_SETPOINT_FIELDS)
FLIGHT_RC_STRUCT = _struct(FLIGHT_RC_FIELDS)
assert TELEMETRY_STRUCT.size == TELEMETRY_SIZE
assert AUTO_SETPOINT_STRUCT.size == AUTO_SETPOINT_SIZE and FLIGHT_RC_STRUCT.size == FLIGHT_RC_SIZE


def field_offsets(fields):
    """Name -> byte offset under #pragma pack(1): the running sum of field widths."""
    offsets, position = {}, 0
    for name, code, count in fields:
        offsets[name] = position
        position += struct.calcsize('<'+code)*count
    return offsets


def _record(name, fields):
    return make_dataclass(name, [(n, tuple if k > 1 else int) for n, _, k in fields], frozen=True)


def _pack(struct_, fields, values):
    flat = []
    for name, _, count in fields:
        v = values[name]
        if count > 1:
            if len(v) != count: raise ValueError(f'{name}: expected {count} elements')
            flat.extend(v)
        else:
            flat.append(v)
    return struct_.pack(*flat)


def _unpack(struct_, fields, data):
    flat, position, out = struct_.unpack(data), 0, {}
    for name, _, count in fields:
        if count > 1:
            out[name] = tuple(flat[position:position+count]); position += count
        else:
            out[name] = flat[position]; position += 1
    return out


TelemetryPacket = _record('TelemetryPacket', TELEMETRY_FIELDS)
AutoSetpointPacket = _record('AutoSetpointPacket', AUTO_SETPOINT_FIELDS)
FlightRcPacket = _record('FlightRcPacket', FLIGHT_RC_FIELDS)


def _values(values):
    return dict(values) if isinstance(values, dict) else dict(vars(values))


def encode_telemetry(values):
    """Serialise field values (mapping or TelemetryPacket); magic and crc16 are always recomputed."""
    d = dict(_values(values), magic=MAGIC_TELEMETRY, crc16=0)
    body = _pack(TELEMETRY_STRUCT, TELEMETRY_FIELDS, d)
    return body[:-2]+struct.pack('<H', crc16_ccitt(body[:-2]))


def decode_telemetry(data):
    if not isinstance(data, (bytes, bytearray, memoryview)): raise ProtocolError('type')
    data = bytes(data)
    if len(data) != TELEMETRY_SIZE: raise ProtocolError('size', f'{len(data)} != {TELEMETRY_SIZE}')
    if struct.unpack_from('<H', data)[0] != MAGIC_TELEMETRY: raise ProtocolError('magic')
    if crc16_ccitt(data[:-2]) != struct.unpack_from('<H', data, TELEMETRY_SIZE-2)[0]:
        raise ProtocolError('crc')
    return TelemetryPacket(**_unpack(TELEMETRY_STRUCT, TELEMETRY_FIELDS, data))


def encode_auto_setpoint(sensor_seq_echo, ttl_ms, trpy_pwm, *, valid=True):
    """Build 0xCF53. TRPY order = network policy order [Throttle (ignored by firmware), Roll, Pitch, Yaw]."""
    if type(sensor_seq_echo) is not int or not 0 <= sensor_seq_echo < 2**32: raise ValueError('sensor_seq_echo')
    if type(ttl_ms) is not int or not 0 <= ttl_ms <= MAX_TTL_MS: raise ValueError('ttl_ms must be 0..40')
    trpy = tuple(int(round(v)) for v in trpy_pwm)
    if len(trpy) != 4 or not all(1000 <= v <= 2000 for v in trpy): raise ValueError('trpy_pwm must be 4 values 1000..2000')
    d = dict(magic=MAGIC_AUTO_SETPOINT, sensor_seq_echo=sensor_seq_echo, ttl_ms=ttl_ms, trpy_pwm=trpy,
             flags=AUTO_FLAG_VALID if valid else 0, crc8=0)
    body = _pack(AUTO_SETPOINT_STRUCT, AUTO_SETPOINT_FIELDS, d)
    return body[:-1]+bytes([xor_crc8(body[:-1])])


def decode_auto_setpoint(data):
    data = bytes(data)
    if len(data) != AUTO_SETPOINT_SIZE: raise ProtocolError('size', f'{len(data)} != {AUTO_SETPOINT_SIZE}')
    if struct.unpack_from('<H', data)[0] != MAGIC_AUTO_SETPOINT: raise ProtocolError('magic')
    if xor_crc8(data[:-1]) != data[-1]: raise ProtocolError('crc')
    return AutoSetpointPacket(**_unpack(AUTO_SETPOINT_STRUCT, AUTO_SETPOINT_FIELDS, data))


def encode_flight_rc(seq, client_ts_us, ch, req_mode, flags, hover_cal_pwm, target_alt_mm):
    d = dict(magic=MAGIC_FLIGHT_RC, seq=seq & 0xFFFF, client_ts_us=client_ts_us & 0xFFFFFFFF, ch=tuple(ch),
             req_mode=req_mode, flags=flags, hover_cal_pwm=hover_cal_pwm, target_alt_mm=target_alt_mm, crc8=0)
    body = _pack(FLIGHT_RC_STRUCT, FLIGHT_RC_FIELDS, d)
    return body[:-1]+bytes([xor_crc8(body[:-1])])


def decode_flight_rc(data):
    data = bytes(data)
    if len(data) != FLIGHT_RC_SIZE: raise ProtocolError('size', f'{len(data)} != {FLIGHT_RC_SIZE}')
    if struct.unpack_from('<H', data)[0] != MAGIC_FLIGHT_RC: raise ProtocolError('magic')
    if xor_crc8(data[:-1]) != data[-1]: raise ProtocolError('crc')
    return FlightRcPacket(**_unpack(FLIGHT_RC_STRUCT, FLIGHT_RC_FIELDS, data))
