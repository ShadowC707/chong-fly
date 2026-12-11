"""Mock ESP for host tests: quantised 0xCF52 telemetry out, firmware-faithful 0xCF53 lease gate in.

`TelemetrySynth` turns a simulator `SensorSnapshot` (+ body rates, attitude) into exactly the fields the real
firmware would put on the wire: mm, 0.1 deg, raw PMW3901 counts (rounded, no remainder carry - the pessimistic
choice), raw gyro LSBs, uint16 sample counters, ms-floored ages. `MockEsp` reproduces the mode/lease logic of
flight_modes.hpp for a pilot who requests M5 (sticks centred, hover calibrated, armed):

    lease_ok = valid && 0 < ttl_ms <= 40 && age_ms <= ttl_ms && (latest_telem_seq - sensor_seq_echo) <= 2  (uint32)
    not ok  -> M2 (reason AUTO_LEASE_EXPIRED, prev M5, centred roll/pitch/yaw), re-tries M5 on the next 20 ms step

The unit conventions (counts <-> rad/s, gyro scale, signs) are the adapter's own defaults, so a round trip proves
the arithmetic and the quantisation bound, NOT the real sensor axes (those are unconfirmed, see AdapterConfig).
"""
import math

from . import protocol as P
from .sensors import AdapterConfig

STATUS_NOMINAL = (P.STATUS_ARMED | P.STATUS_LINK_OK | P.STATUS_ALT_VALID | P.STATUS_FLOW_VALID | P.STATUS_TOF_VALID
                  | P.STATUS_MSP_FRESH | P.STATUS_HOVER_CALIBRATED)


def _i16(v): return max(-32768, min(32767, int(round(v))))
def _u16(v): return max(0, min(65535, int(round(v))))


class TelemetrySynth:
    def __init__(self, adapter_config=None, *, esp_boot_s=3.2):
        self.config = adapter_config or AdapterConfig()
        self.esp_boot_s = esp_boot_s
        self._flow_id = None
        self._counts = (0, 0)
        self._flow_prev_t = None

    def esp_ts_us(self, t):
        return int(round((t+self.esp_boot_s)*1e6)) & 0xFFFFFFFF

    @staticmethod
    def _age_ms(now_s, stamp_s):
        return min(65534, max(0, int(math.floor((now_s-stamp_s)*1e3+1e-9))))

    def build(self, *, seq, now_s, frame, omega_pqr, yaw_rad, active_mode=2, prev_mode=2, mode_reason=1,
              crsf_aetr=(1500, 1500, 1213, 1500), status_flags=STATUS_NOMINAL, echo_client_ts_us=0):
        c = self.config
        k_gyro = math.radians(c.gyro_deg_s_per_lsb)
        roll, pitch = frame.attitude.value
        p_rate, q_rate, r_rate = omega_pqr
        # flow: the simulator reports derotated translation; the sensor itself would also see the rotation
        flow = frame.flow
        if flow.sample_id != self._flow_id:
            dt = c.flow_nominal_period_s if self._flow_prev_t is None else max(1e-3, flow.timestamp_s-self._flow_prev_t)
            raw_x = flow.value[0]*c.flow_max_rate_rads-c.gyro_signs[1]*q_rate
            raw_y = flow.value[1]*c.flow_max_rate_rads+c.gyro_signs[0]*p_rate
            self._counts = (_i16(raw_x*dt/c.rad_per_pixel/c.flow_signs[0]), _i16(raw_y*dt/c.rad_per_pixel/c.flow_signs[1]))
            self._flow_id, self._flow_prev_t = flow.sample_id, flow.timestamp_s
        alt = frame.altitude
        range_m, a_roll, a_pitch = alt.value
        slant_mm = _u16(range_m*1e3)
        roll_x10, pitch_x10 = _i16(math.degrees(roll)*10), _i16(math.degrees(pitch)*10)
        height_mm = _i16((slant_mm*1e-3+c.emitter_below_center_m)*math.cos(math.radians(roll_x10*0.1))
                         * math.cos(math.radians(pitch_x10*0.1))*1e3)
        tof_mm = tuple(_u16(min(1.0, max(0.0, x))*c.tof_range_m*1e3) for x in frame.tof.value)
        values = dict(
            seq=seq, esp_ts_us=self.esp_ts_us(now_s), echo_client_ts_us=echo_client_ts_us, crsf_period_us=20000,
            msp_crc_errors=0, active_mode=int(active_mode), prev_mode=int(prev_mode), mode_reason=int(mode_reason),
            status_flags=status_flags, hover_cal_pwm=1213, hover_est_pwm=0, hover_est_samples=0, target_height_mm=1000,
            msp_att_age_ms=self._age_ms(now_s, frame.attitude.timestamp_s), msp_imu_age_ms=self._age_ms(now_s, frame.attitude.timestamp_s),
            alt_age_ms=self._age_ms(now_s, alt.timestamp_s), flow_age_ms=self._age_ms(now_s, flow.timestamp_s),
            tof_age_ms=self._age_ms(now_s, frame.tof.timestamp_s),
            roll_deg_x10=roll_x10, pitch_deg_x10=pitch_x10, yaw_deg=_i16(-math.degrees(yaw_rad) % 360.0),
            acc_raw=(0, 0, 512), gyro_raw=(_i16(math.degrees(p_rate)/c.gyro_deg_s_per_lsb),
                                           _i16(math.degrees(q_rate)/c.gyro_deg_s_per_lsb),
                                           _i16(math.degrees(r_rate)/c.gyro_deg_s_per_lsb)),
            crsf_ch=tuple(_u16(v) for v in crsf_aetr), msp_rc=(1500, 1500, 1500, 1213, 1900), motor_out=(1100,)*4,
            rpm=(0,)*4, dshot_err_x100=(0,)*4, vbat_cv=1200, amps_ca=0, mah=0,
            alt_slant_mm=slant_mm, alt_height_mm=height_mm, alt_vz_mms=0, alt_sample_id=alt.sample_id & 0xFFFF,
            flow_dx=self._counts[0], flow_dy=self._counts[1], flow_vx_mms=0, flow_vy_mms=0, flow_squal=120,
            tof_sample_id=frame.tof.sample_id & 0xFFFF, tof_dist_mm=tof_mm)
        return P.encode_telemetry(values)


class MockEsp:
    """Lease gate and M2/M5 behaviour of the firmware, for a pilot who requests M5."""

    def __init__(self, pilot_req=P.FlightMode.M5_AUTO):
        self.pilot_req = pilot_req   # what the pilot's 0xCF54 packets ask for
        self.lease = None            # (echo, received_us, ttl_ms, trpy, valid)
        self.telem_seq = 0
        self.accepted = set()        # sensor_seq_echo values the gate has accepted at least once
        self.active_mode, self.prev_mode, self.reason = P.FlightMode.M2_CALM, P.FlightMode.M2_CALM, P.ModeReason.USER_REQ
        self.counters = dict(setpoints_received=0, setpoints_bad_crc=0, lease_ok_steps=0, lease_bad_steps=0,
                             bad_lease_reasons={})

    def receive(self, data, now_s):
        try:
            p = P.decode_auto_setpoint(data)
        except P.ProtocolError:
            self.counters['setpoints_bad_crc'] += 1
            return False
        self.counters['setpoints_received'] += 1
        self.lease = (p.sensor_seq_echo, int(now_s*1e6) & 0xFFFFFFFF, p.ttl_ms, p.trpy_pwm, bool(p.flags & 1))
        return True

    def _lease_check(self, now_s):
        if self.lease is None: return False, 'none'
        echo, received_us, ttl, trpy, valid = self.lease
        if not valid: return False, 'invalid_flag'
        if not (0 < ttl <= P.MAX_TTL_MS): return False, 'ttl'
        age_ms = ((int(now_s*1e6) & 0xFFFFFFFF)-received_us & 0xFFFFFFFF)//1000
        if age_ms > ttl: return False, 'expired'
        if ((self.telem_seq-echo) & 0xFFFFFFFF) > 2: return False, 'seq_lag'
        return True, ''

    def step(self, now_s):
        """One 20 ms ESP step. Returns (roll, pitch, yaw) AETR stick PWM the FC will receive; updates mode state."""
        if self.pilot_req != P.FlightMode.M5_AUTO:     # pilot flies M2/M1 with centred sticks
            self.prev_mode, self.active_mode, self.reason = self.active_mode, self.pilot_req, P.ModeReason.USER_REQ
            return (1500, 1500, 1500)
        ok, why = self._lease_check(now_s)
        if self.active_mode != P.FlightMode.M5_AUTO:
            self.prev_mode, self.active_mode, self.reason = self.active_mode, P.FlightMode.M5_AUTO, P.ModeReason.USER_REQ
        if ok:
            self.counters['lease_ok_steps'] += 1
            self.accepted.add(self.lease[0])
            trpy = self.lease[3]
            return tuple(min(2000, max(1000, v)) for v in trpy[1:4])
        self.counters['lease_bad_steps'] += 1
        self.counters['bad_lease_reasons'][why] = self.counters['bad_lease_reasons'].get(why, 0)+1
        self.prev_mode, self.active_mode, self.reason = P.FlightMode.M5_AUTO, P.FlightMode.M2_CALM, P.ModeReason.AUTO_LEASE_EXPIRED
        return (1500, 1500, 1500)

    def telemetry_modes(self):
        return self.active_mode, self.prev_mode, self.reason
