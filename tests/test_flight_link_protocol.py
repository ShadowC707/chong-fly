"""B: esp32_flight wire codec, byte-for-byte against the real C++ header."""
import json
import struct
import sys

import pytest

from edge.flight_link import golden, protocol as P

FIXTURE = json.loads(golden.FIXTURE.read_text(encoding='utf-8'))
CASES = [(c['packet'], c['name']) for c in FIXTURE['cases']]
KIND_FIELDS = dict(telemetry=P.TELEMETRY_FIELDS, auto_setpoint=P.AUTO_SETPOINT_FIELDS, flight_rc=P.FLIGHT_RC_FIELDS)


def _case(kind, name):
    return next(c for c in FIXTURE['cases'] if c['packet'] == kind and c['name'] == name)


def _plain(values):
    return json.loads(json.dumps(values))


def test_fixture_comes_from_the_header_sizes_and_offsets():
    assert FIXTURE['sizeof'] == dict(telemetry=264, auto_setpoint=18, flight_rc=31)
    for kind, fields in KIND_FIELDS.items():
        # offsetof() printed by the compiled header equals the pack(1) running sum of field widths.
        assert FIXTURE['offsets'][kind] == P.field_offsets(fields)
    assert FIXTURE['offsets']['telemetry']['tof_dist_mm'] == 134 and FIXTURE['offsets']['telemetry']['crc16'] == 262
    assert FIXTURE['offsets']['auto_setpoint']['crc8'] == 17


@pytest.mark.parametrize('kind,name', CASES)
def test_python_encoder_matches_cpp_bytes(kind, name):
    case = _case(kind, name)
    assert P.__dict__  # module imported
    assert golden.python_bytes(kind, case['values']).hex() == case['hex']


@pytest.mark.parametrize('kind,name', CASES)
def test_python_decoder_recovers_cpp_values(kind, name):
    case = _case(kind, name)
    data = bytes.fromhex(case['hex'])
    decoded = {
        'telemetry': P.decode_telemetry, 'auto_setpoint': P.decode_auto_setpoint, 'flight_rc': P.decode_flight_rc,
    }[kind](data)
    values = _plain(case['values'])
    for field, expected in values.items():
        got = getattr(decoded, field)
        assert (list(got) if isinstance(got, tuple) else got) == expected, field


def test_decoder_agrees_with_the_existing_bench_logger_decoder():
    sys.path.insert(0, str(golden.ROOT/'tools/bench'))
    try:
        import flight_logger
    finally:
        sys.path.pop(0)
    data = bytes.fromhex(_case('telemetry', 'typical')['hex'])
    flat = flight_logger.FLIGHT_TELEM_STRUCT.unpack(data)
    ours = P.TELEMETRY_STRUCT.unpack(data)
    assert flat == ours
    assert flight_logger.crc16_ccitt(data[:-2]) == P.crc16_ccitt(data[:-2])


def test_crc16_ccitt_false_check_value():
    assert P.crc16_ccitt(b'123456789') == 0x29B1  # CRC-16/CCITT-FALSE catalogue check


def test_live_cpp_compile_matches_stored_fixture():
    run = golden.compile_and_run()
    if run is None: pytest.skip('no C++ compiler on this machine; stored fixture was generated earlier')
    assert golden.build_fixture(run) | {'compiler': FIXTURE['compiler']} == FIXTURE


def test_round_trips():
    values = _plain(golden.GOLDEN_VALUES['telemetry']['typical'])
    values = {k: tuple(v) if isinstance(v, list) else v for k, v in values.items()}
    assert P.encode_telemetry(P.decode_telemetry(P.encode_telemetry(values))) == P.encode_telemetry(values)
    data = P.encode_auto_setpoint(77, 40, (1213.4, 1500, 1500.6, 1499))
    packet = P.decode_auto_setpoint(data)
    assert (packet.sensor_seq_echo, packet.ttl_ms, packet.trpy_pwm, packet.flags) == (77, 40, (1213, 1500, 1501, 1499), 1)
    assert P.decode_auto_setpoint(P.encode_auto_setpoint(1, 0, (1000,)*4, valid=False)).flags == 0


@pytest.mark.parametrize('mutate', ['size_short', 'size_long', 'empty', 'magic', 'crc', 'type'])
def test_telemetry_rejects_bad_datagrams(mutate):
    good = bytes.fromhex(_case('telemetry', 'typical')['hex'])
    data = dict(size_short=good[:-1], size_long=good+b'\0', empty=b'',
                magic=struct.pack('<H', 0xCF53)+good[2:], crc=good[:-1]+bytes([good[-1] ^ 1]), type=None)[mutate]
    expected = dict(size_short='size', size_long='size', empty='size', magic='magic', crc='crc', type='type')[mutate]
    with pytest.raises(P.ProtocolError) as e:
        P.decode_telemetry(data)
    assert e.value.code == expected


def test_every_single_bit_flip_is_rejected():
    for kind, decode in (('telemetry', P.decode_telemetry), ('auto_setpoint', P.decode_auto_setpoint),
                         ('flight_rc', P.decode_flight_rc)):
        good = bytes.fromhex(_case(kind, 'typical')['hex'])
        decode(good)
        for i in range(len(good)*8):
            bad = bytearray(good); bad[i//8] ^= 1 << (i % 8)
            with pytest.raises(P.ProtocolError):
                decode(bytes(bad))


@pytest.mark.parametrize('decode,size', [(P.decode_auto_setpoint, 18), (P.decode_flight_rc, 31)])
def test_short_packets_reject_sizes(decode, size):
    with pytest.raises(P.ProtocolError) as e:
        decode(bytes(size-1))
    assert e.value.code == 'size'
    with pytest.raises(P.ProtocolError) as e:
        decode(bytes(size+1))
    assert e.value.code == 'size'


def test_auto_setpoint_builder_refuses_what_the_firmware_would_misread():
    with pytest.raises(ValueError): P.encode_auto_setpoint(1, 41, (1500,)*4)      # ttl above 40 ms
    with pytest.raises(ValueError): P.encode_auto_setpoint(1, 40, (1500, 999, 1500, 1500))
    with pytest.raises(ValueError): P.encode_auto_setpoint(-1, 40, (1500,)*4)
    with pytest.raises(ValueError): P.encode_auto_setpoint(2**32, 40, (1500,)*4)
    with pytest.raises(ValueError): P.encode_auto_setpoint(1, 40, (1500,)*3)
