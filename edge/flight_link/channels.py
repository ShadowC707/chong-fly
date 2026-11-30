"""Channel orders and the single TRPY/AETR/RPYT conversion function.

TRPY  network policy and 0xCF53 `trpy_pwm`:           [Throttle, Roll, Pitch, Yaw]
AETR  CRSF to the FC and 0xCF54 `ch`, telemetry `crsf_ch` (first 4 of 8):  [Roll, Pitch, Throttle, Yaw]
RPYT  Betaflight MSP_RC and telemetry `msp_rc` (first 4 of 5):             [Roll, Pitch, Yaw, Throttle]

Every reordering in this package goes through `convert`; nothing indexes a
channel array by a literal position anywhere else.
"""

ORDERS = {
    'TRPY': ('T', 'R', 'P', 'Y'),
    'AETR': ('R', 'P', 'T', 'Y'),
    'RPYT': ('R', 'P', 'Y', 'T'),
}


def convert(values, src, dst):
    """Reorder the first four channels of `values` from order `src` to order `dst`.

    Extra trailing channels (AUX1.. in CRSF/MSP_RC) are not touched by this
    function; callers pass the four stick channels only.
    """
    try:
        source, target = ORDERS[src], ORDERS[dst]
    except KeyError as exc:
        raise ValueError(f'Unknown channel order: {exc.args[0]}') from exc
    values = tuple(values)
    if len(values) != 4:
        raise ValueError('Exactly four stick channels are required')
    by_axis = dict(zip(source, values))
    return tuple(by_axis[axis] for axis in target)


def trpy_to_aetr(values): return convert(values, 'TRPY', 'AETR')
def aetr_to_trpy(values): return convert(values, 'AETR', 'TRPY')
def rpyt_to_trpy(values): return convert(values, 'RPYT', 'TRPY')
def trpy_to_rpyt(values): return convert(values, 'TRPY', 'RPYT')
