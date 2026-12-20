"""Golden vectors for the 0xCF52/0xCF53/0xCF54 codec, produced by the REAL firmware header.

`python -m edge.flight_link.golden --write` generates a host C++ program that
includes edge/embedded/esp32_flight/include/flight_protocol.hpp unchanged, fills
the packed structs with the values below, lets the header's own crc16_ccitt /
xor_crc8 compute the checksums, and prints sizeof / offsetof / raw bytes. The
result is stored in tests/fixtures/flight_link/protocol_golden.json, which the
test compares with this module's codec. If a C++ compiler is available the test
also regenerates the vectors and checks that the stored file is current.

Compilers tried: g++, clang++, c++ on PATH, then MSVC `cl` through vswhere +
vcvars64.bat (Windows). Nothing is installed or downloaded.
"""
import argparse
import json
from pathlib import Path
import os
import re
import shutil
import subprocess
import tempfile

from . import protocol as P

ROOT = Path(__file__).resolve().parents[2]
HEADER_DIR = ROOT/'edge/embedded/esp32_flight/include'
FIXTURE = ROOT/'tests/fixtures/flight_link/protocol_golden.json'

CPP_TYPE = dict(telemetry='FlightTelemUdpPacket', auto_setpoint='AutoSetpointUdpPacket', flight_rc='FlightRcUdpPacket')
FIELDS = dict(telemetry=P.TELEMETRY_FIELDS, auto_setpoint=P.AUTO_SETPOINT_FIELDS, flight_rc=P.FLIGHT_RC_FIELDS)
CHECKSUM_FIELDS = dict(telemetry=('magic', 'crc16'), auto_setpoint=('magic', 'crc8'), flight_rc=('magic', 'crc8'))


def _telemetry_typical():
    v = dict(seq=123456, esp_ts_us=3_000_001, echo_client_ts_us=2_999_500, crsf_period_us=20003, msp_crc_errors=2,
             active_mode=5, prev_mode=2, mode_reason=12, status_flags=0x0ABF, hover_cal_pwm=1300,
             hover_est_pwm=1288, hover_est_samples=417, target_height_mm=500,
             msp_att_age_ms=7, msp_imu_age_ms=9, alt_age_ms=11, flow_age_ms=13, tof_age_ms=37,
             roll_deg_x10=-123, pitch_deg_x10=87, yaw_deg=-5, acc_raw=(-12, 34, 4096), gyro_raw=(-327, 654, -1),
             crsf_ch=(1500, 1512, 1311, 1499), msp_rc=(1500, 1512, 1499, 1311, 1900),
             motor_out=(1181, 1190, 1179, 1188), rpm=(21000, 21100, 20900, 21200),
             dshot_err_x100=(0, 5, 10, 150), vbat_cv=1205, amps_ca=-310, mah=412,
             alt_slant_mm=982, alt_height_mm=1000, alt_vz_mms=-14, alt_sample_id=65534,
             flow_dx=-3, flow_dy=7, flow_vx_mms=-21, flow_vy_mms=44, flow_squal=117,
             uptime_ms=123_456_789, boot_count=7, reset_reason=1, wifi_rssi_dbm=-52,
             link_loss_total=3, link_loss_while_armed=1, rc_gap_ms=21, max_rc_gap_1s_ms=47,
             max_rc_gap_ms=192, 
             tof_sample_id=65535, tof_dist_mm=tuple(60+53*i for i in range(64)))
    return v


def _telemetry_extreme():
    v = dict(seq=2**32-1, esp_ts_us=2**32-1, echo_client_ts_us=2**32-1, crsf_period_us=65535, msp_crc_errors=65535,
             active_mode=255, prev_mode=255, mode_reason=255, status_flags=65535, hover_cal_pwm=65535,
             hover_est_pwm=65535, hover_est_samples=65535, target_height_mm=-32768,
             msp_att_age_ms=65535, msp_imu_age_ms=65535, alt_age_ms=65535, flow_age_ms=65535, tof_age_ms=65535,
             roll_deg_x10=-32768, pitch_deg_x10=32767, yaw_deg=-32768, acc_raw=(-32768, 32767, 0),
             gyro_raw=(32767, -32768, -1), crsf_ch=(65535,)*4, msp_rc=(65535,)*5, motor_out=(65535,)*4,
             rpm=(2**32-1,)*4, dshot_err_x100=(65535,)*4, vbat_cv=65535, amps_ca=-32768, mah=65535,
             alt_slant_mm=65535, alt_height_mm=-32768, alt_vz_mms=32767, alt_sample_id=65535,
             flow_dx=-32768, flow_dy=32767, flow_vx_mms=-32768, flow_vy_mms=32767, flow_squal=255,
             uptime_ms=2**32-1, boot_count=65535, reset_reason=255, wifi_rssi_dbm=-128,
             link_loss_total=65535, link_loss_while_armed=65535, rc_gap_ms=65535,
             max_rc_gap_1s_ms=65535, max_rc_gap_ms=65535, 
             tof_sample_id=0, tof_dist_mm=tuple(65535 if i % 2 else 0 for i in range(64)))
    return v


GOLDEN_VALUES = dict(
    telemetry=dict(typical=_telemetry_typical(), extreme=_telemetry_extreme()),
    auto_setpoint=dict(
        typical=dict(sensor_seq_echo=3735928559, ttl_ms=40, trpy_pwm=(1213, 1500, 1612, 1387), flags=1),
        invalid=dict(sensor_seq_echo=0, ttl_ms=0, trpy_pwm=(1000, 2000, 1000, 2000), flags=0),
        max_echo=dict(sensor_seq_echo=2**32-1, ttl_ms=20, trpy_pwm=(1500, 1500, 1500, 1500), flags=1)),
    flight_rc=dict(
        typical=dict(seq=4242, client_ts_us=987654321, ch=(1500, 1500, 1000, 1500, 1900, 1900, 1000, 1000),
                     req_mode=5, flags=0x18, hover_cal_pwm=1300, target_alt_mm=500),
        extreme=dict(seq=65535, client_ts_us=2**32-1, ch=(2000, 1000, 2000, 1000, 1000, 2000, 1500, 1500),
                     req_mode=0, flags=0x01, hover_cal_pwm=0, target_alt_mm=-1)))


def python_bytes(kind, values):
    """The same vector through this module's codec."""
    if kind == 'telemetry': return P.encode_telemetry(values)
    if kind == 'auto_setpoint':
        return P.encode_auto_setpoint(values['sensor_seq_echo'], values['ttl_ms'], values['trpy_pwm'],
                                      valid=bool(values['flags'] & 1))
    return P.encode_flight_rc(values['seq'], values['client_ts_us'], values['ch'], values['req_mode'],
                              values['flags'], values['hover_cal_pwm'], values['target_alt_mm'])


def cpp_source():
    lines = ['#include <cstddef>', '#include <cstdint>', '#include <cstdio>', '#include <cstring>',
             '#include "flight_protocol.hpp"', 'using namespace chong_fly::protocol;',
             'static void hex(const char* tag, const void* p, std::size_t n) {',
             '  const unsigned char* b = static_cast<const unsigned char*>(p);',
             '  std::printf("bytes %s ", tag);',
             '  for (std::size_t i = 0; i < n; ++i) std::printf("%02x", b[i]);',
             '  std::printf("\\n");', '}', 'int main() {']
    magics = dict(telemetry='kFlightTelemMagic', auto_setpoint='kAutoSetptMagic', flight_rc='kFlightRcMagic')
    for kind, cases in GOLDEN_VALUES.items():
        cpp = CPP_TYPE[kind]
        lines.append(f'  std::printf("sizeof {kind} %zu\\n", sizeof({cpp}));')
        for name, _, count in FIELDS[kind]:
            lines.append(f'  std::printf("offset {kind} {name} %zu\\n", offsetof({cpp}, {name}));')
        for case, values in cases.items():
            lines += ['  {', f'    {cpp} p; std::memset(&p, 0, sizeof p);', f'    p.magic = {magics[kind]};']
            for name, _, count in FIELDS[kind]:
                if name in CHECKSUM_FIELDS[kind]: continue
                if count > 1:
                    lines += [f'    p.{name}[{i}] = {int(values[name][i])};' for i in range(count)]
                else:
                    lines.append(f'    p.{name} = {int(values[name])};')
            if kind == 'telemetry':
                lines.append('    p.crc16 = crc16_ccitt(reinterpret_cast<const uint8_t*>(&p), sizeof(p) - sizeof(uint16_t));')
            else:
                lines.append('    p.crc8 = xor_crc8(reinterpret_cast<const uint8_t*>(&p), sizeof(p) - 1);')
            lines += [f'    hex("{kind} {case}", &p, sizeof p);', '  }']
    lines += ['  return 0;', '}']
    return '\n'.join(lines)+'\n'


def _msvc_environment():
    vswhere = Path(os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)'))/'Microsoft Visual Studio/Installer/vswhere.exe'
    if not vswhere.is_file(): return None
    found = subprocess.run([str(vswhere), '-latest', '-products', '*', '-requires',
                            'Microsoft.VisualStudio.Component.VC.Tools.x86.x64', '-property', 'installationPath'],
                           capture_output=True, text=True)
    path = Path(found.stdout.strip()) if found.returncode == 0 and found.stdout.strip() else None
    vcvars = None if path is None else path/'VC/Auxiliary/Build/vcvars64.bat'
    return vcvars if vcvars is not None and vcvars.is_file() else None


def find_compiler():
    """Return (description, build(source, exe) -> list of command lines) or None."""
    for name in ('g++', 'clang++', 'c++'):
        exe = shutil.which(name)
        if exe: return name, lambda src, out, e=exe: [[e, '-std=c++17', '-Wall', '-I', str(HEADER_DIR), str(src), '-o', str(out)]]
    if os.name == 'nt':
        vcvars = _msvc_environment()
        if vcvars is not None:
            def build(src, out):
                return [f'call "{vcvars}" >nul && cl /nologo /EHsc /std:c++17 /I "{HEADER_DIR}" "{src}" /Fe:"{out}" /Fo:"{Path(out).parent}\\\\"']
            return 'msvc cl', build
    return None


def compile_and_run():
    """Build and run the host program. Returns the parsed output, or None when no compiler exists."""
    found = find_compiler()
    if found is None: return None
    description, build = found
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        src, exe = directory/'golden.cpp', directory/('golden.exe' if os.name == 'nt' else 'golden')
        src.write_text(cpp_source(), encoding='utf-8')
        for command in build(src, exe):
            if isinstance(command, str):
                run = subprocess.run(command, shell=True, capture_output=True, text=True, cwd=directory)
            else:
                run = subprocess.run(command, capture_output=True, text=True, cwd=directory)
            if run.returncode != 0:
                raise RuntimeError(f'{description} failed:\n{run.stdout}\n{run.stderr}')
        out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout
    result = dict(compiler=description, sizeof={}, offsets={}, bytes={})
    for line in out.splitlines():
        parts = line.split()
        if parts[0] == 'sizeof': result['sizeof'][parts[1]] = int(parts[2])
        elif parts[0] == 'offset': result['offsets'].setdefault(parts[1], {})[parts[2]] = int(parts[3])
        elif parts[0] == 'bytes': result['bytes'].setdefault(parts[1], {})[parts[2]] = parts[3]
    return result


def build_fixture(run):
    cases = []
    for kind, named in GOLDEN_VALUES.items():
        for name, values in named.items():
            cases.append(dict(packet=kind, name=name, values=json.loads(json.dumps(values)), hex=run['bytes'][kind][name]))
    return dict(schema='flight-link-protocol-golden-v1', compiler=run['compiler'],
                header='edge/embedded/esp32_flight/include/flight_protocol.hpp',
                sizeof=run['sizeof'], offsets=run['offsets'], cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='write tests/fixtures/flight_link/protocol_golden.json')
    args = parser.parse_args()
    run = compile_and_run()
    if run is None: raise SystemExit('No C++ compiler found (g++, clang++, MSVC)')
    fixture = build_fixture(run)
    text = json.dumps(fixture, indent=1, sort_keys=True)+'\n'
    if args.write:
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(text, encoding='utf-8', newline='\n')
    print(text if not args.write else f'wrote {FIXTURE}')


if __name__ == '__main__':
    main()
