"""ESP32 micros() -> Pi monotonic clock.

One-way delay is not observable from one-way telemetry, so the mapping uses the
standard minimum-delay estimator: offset = min over a sliding window of
(arrival_pi - esp_time). The mapped time of any packet is therefore never later
than its arrival, and the estimate tracks crystal drift over `window_s`.

Known bias, not removable here: the smallest real transport delay is folded into
the offset, so every mapped time is LATER than the true Pi-clock time by that
delay (Wi-Fi SoftAP, a few ms). `assumed_min_delay_s` subtracts a configured
value; it defaults to 0 because it has not been measured on the bench.
"""
from collections import deque

ESP_WRAP_US = 1 << 32


class ClockMapper:
    def __init__(self, *, window_s=5.0, assumed_min_delay_s=0.0):
        if window_s <= 0 or assumed_min_delay_s < 0:
            raise ValueError('Invalid clock mapper bounds')
        self.window_s = float(window_s)
        self.assumed_min_delay_s = float(assumed_min_delay_s)
        self.reset()

    def reset(self):
        self._last_raw = None
        self._wraps = 0
        self._window = deque()  # (arrival_s, offset) with increasing offset: monotone-min deque
        self.offset_s = None

    def unwrap(self, esp_us):
        """32-bit micros() to a monotone 64-bit count; a small step backwards is a reordering, not a wrap."""
        if self._last_raw is not None and esp_us < self._last_raw - ESP_WRAP_US//2:
            self._wraps += 1
        return esp_us+self._wraps*ESP_WRAP_US

    def observe(self, esp_us, arrival_s):
        """Feed one packet; returns the unwrapped ESP time in microseconds."""
        unwrapped = self.unwrap(esp_us)
        self._last_raw = esp_us
        offset = arrival_s-unwrapped*1e-6
        while self._window and self._window[-1][1] >= offset:
            self._window.pop()
        self._window.append((arrival_s, offset))
        while self._window[0][0] < arrival_s-self.window_s:
            self._window.popleft()
        self.offset_s = self._window[0][1]
        return unwrapped

    def to_pi_s(self, unwrapped_esp_us):
        if self.offset_s is None:
            raise ValueError('Clock mapper has not observed a packet')
        return unwrapped_esp_us*1e-6+self.offset_s-self.assumed_min_delay_s
