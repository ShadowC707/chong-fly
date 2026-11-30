"""G: one TRPY / AETR / RPYT conversion, checked against the firmware sources."""
from itertools import permutations
from pathlib import Path
import re

import pytest

from edge.flight_link import protocol as P
from edge.flight_link.channels import ORDERS, aetr_to_trpy, convert, rpyt_to_trpy, trpy_to_aetr, trpy_to_rpyt
from edge.flight_link.mock_esp import MockEsp

ROOT = Path(__file__).resolve().parents[1]
FIRMWARE = ROOT/'edge/embedded/esp32_flight'
LABELLED = dict(T=1213, R=1550, P=1450, Y=1520)


def test_hardware_doc_formula_crsf_from_policy_order():
    net = (1000, 1100, 1200, 1300)                       # TRPY: throttle, roll, pitch, yaw
    assert trpy_to_aetr(net) == (net[1], net[2], net[0], net[3])      # docs/HW_VS_SIM_UK.md: crsf[0]=net[1], [1]=net[2], [2]=net[0], [3]=net[3]
    assert trpy_to_rpyt(net) == (net[1], net[2], net[3], net[0])


@pytest.mark.parametrize('src,dst', [(a, b) for a in ORDERS for b in ORDERS])
def test_every_pair_keeps_each_axis_with_its_value(src, dst):
    values = tuple(LABELLED[axis] for axis in ORDERS[src])
    converted = convert(values, src, dst)
    assert dict(zip(ORDERS[dst], converted)) == LABELLED
    assert convert(converted, dst, src) == values


def test_helpers_are_the_single_function():
    t = (1, 2, 3, 4)
    assert aetr_to_trpy(trpy_to_aetr(t)) == t
    assert rpyt_to_trpy(trpy_to_rpyt(t)) == t
    assert trpy_to_aetr(t) == convert(t, 'TRPY', 'AETR') and rpyt_to_trpy(t) == convert(t, 'RPYT', 'TRPY')


def test_rejects_bad_orders_and_lengths():
    with pytest.raises(ValueError): convert((1, 2, 3, 4), 'TRPY', 'XYZW')
    with pytest.raises(ValueError): convert((1, 2, 3), 'TRPY', 'AETR')
    with pytest.raises(ValueError): convert((1, 2, 3, 4, 5), 'TRPY', 'AETR')


def test_orders_match_the_policy_contract_in_the_simulator():
    from configs.flight_config import ACTUATORS
    assert ACTUATORS.channel_keys == ('throttle', 'roll', 'pitch', 'yaw')
    assert [dict(T='throttle', R='roll', P='pitch', Y='yaw')[a] for a in ORDERS['TRPY']] == list(ACTUATORS.channel_keys)


def test_orders_match_what_the_firmware_source_does():
    modes = (FIRMWARE/'include/flight_modes.hpp').read_text(encoding='utf-8')
    # M5: TRPY lease -> AETR output; throttle is NOT taken from the lease
    assert re.search(r'out_roll\s*=\s*std::clamp<uint16_t>\(auto_in\.trpy_pwm\[1\]', modes)
    assert re.search(r'out_pitch\s*=\s*std::clamp<uint16_t>\(auto_in\.trpy_pwm\[2\]', modes)
    assert re.search(r'out_yaw\s*=\s*std::clamp<uint16_t>\(auto_in\.trpy_pwm\[3\]', modes)
    assert 'trpy_pwm[0]' not in modes
    # CRSF/AETR order of the step output and of the telemetry copy
    for index, name in ((0, 'out_roll'), (1, 'out_pitch'), (2, 'out_thr'), (3, 'out_yaw')):
        assert re.search(rf'out\.crsf_ch\[{index}\]\s*=\s*[^;]*\b{name}\b', modes), name
    protocol = (FIRMWARE/'include/flight_protocol.hpp').read_text(encoding='utf-8')
    assert re.search(r'trpy_pwm\[4\];\s*//\s*Policy order: \[Throttle\(ignored\), Roll, Pitch, Yaw\]', protocol)
    assert re.search(r'crsf_ch\[4\];\s*//[^\n]*\[Roll, Pitch, Thr, Yaw\]', protocol)
    assert re.search(r'msp_rc\[5\];\s*//[^\n]*\[Roll, Pitch, Yaw, Thr, AUX1\]', protocol)
    assert re.search(r'ch\[8\];\s*//\s*AETR1234', protocol)


def test_a_lease_comes_back_as_the_same_axes_in_telemetry_order():
    esp = MockEsp()
    esp.receive(P.encode_auto_setpoint(1, 40, (LABELLED['T'], LABELLED['R'], LABELLED['P'], LABELLED['Y'])), 0.0)
    esp.telem_seq = 1
    roll, pitch, yaw = esp.step(0.001)                 # what the FC receives on AETR channels 0, 1, 3
    crsf = (roll, pitch, 1100, yaw)
    assert dict(zip(ORDERS['AETR'], crsf)) | {'T': 0} == dict(R=LABELLED['R'], P=LABELLED['P'], T=0, Y=LABELLED['Y'])
    assert aetr_to_trpy(crsf) == (1100, LABELLED['R'], LABELLED['P'], LABELLED['Y'])
