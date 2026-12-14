"""Wi-Fi join / restore for the bench drivers (link_test.py, flow_bench.py). Linux with NetworkManager (`nmcli`).

Joins the drone SoftAP (nmcli profile `chong-fly-rc`) and comes back to WHATEVER connection was active on the Wi-Fi interface before the run.
No network name or uuid of anybody's home network is stored here. `iwctl` is used only if it is installed. A missing binary or a timeout never
raises: the restore runs inside `finally` blocks and must get to the next method.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import time

AP_NAME = "chong-fly-rc"     # nmcli connection profile name (SSID of the ESP SoftAP)
AP_PREFIX = "192.168.4."     # the SoftAP hands out 192.168.4.x; the ESP is 192.168.4.1


def sh(cmd, timeout=40):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError as e:
        return subprocess.CompletedProcess(cmd, 127, "", str(e))
    except subprocess.TimeoutExpired as e:
        return subprocess.CompletedProcess(cmd, 124, "", str(e))


def detect_iface(run=sh) -> str:
    """First device of type wifi (wlan0, wlp2s0, ...); 'wlan0' if nmcli tells nothing."""
    for line in run(["nmcli", "-t", "-f", "DEVICE,TYPE", "device"], 10).stdout.splitlines():
        dev, _, kind = line.partition(":")
        if kind == "wifi":
            return dev
    return "wlan0"


class Wifi:
    def __init__(self, iface: str | None = None, *, run=sh, which=shutil.which, sleep=time.sleep, clock=time.time, log=print):
        self.run, self.which, self.sleep, self.clock, self.log = run, which, sleep, clock, log
        self.iface = iface or detect_iface(run)

    def addr(self) -> str:
        return self.run(["ip", "-4", "-br", "addr", "show", self.iface], 10).stdout

    def on_ap(self) -> bool:
        return AP_PREFIX in self.addr()

    def connected_elsewhere(self) -> bool:
        """The interface has an IPv4 address that is NOT the SoftAP's."""
        a = self.addr()
        return bool(re.search(r"\b\d+\.\d+\.\d+\.\d+/", a)) and AP_PREFIX not in a

    def active(self) -> tuple[str | None, str | None]:
        """(name, uuid) of the connection active on the interface, (None, None) if there is none."""
        out = self.run(["nmcli", "-t", "-f", "NAME,UUID,TYPE,DEVICE", "connection", "show", "--active"], 10).stdout
        for line in out.splitlines():
            parts = line.rsplit(":", 3)                      # the NAME may contain escaped ':'; the three last fields cannot
            if len(parts) == 4 and parts[3] == self.iface and parts[2] == "802-11-wireless":
                return parts[0], parts[1]
        return None, None

    def join(self, max_s: float = 120.0, stop=lambda: False) -> bool:
        deadline, n = self.clock() + max_s, 0
        while self.clock() < deadline and not stop():
            n += 1
            if self.on_ap():
                return True
            r = self.run(["nmcli", "-w", "20", "connection", "up", "id", AP_NAME], 40)
            if r.returncode == 0 and self.on_ap():
                self.log(f"joined AP after {n} attempt(s)")
                return True
            self.log(f"  join attempt {n} failed: {r.stderr.strip()[:70]}")
            self.sleep(3)
        return False

    def restore(self, previous: tuple[str | None, str | None], max_s: float = 75.0) -> tuple[bool, str, float]:
        """Back to `previous` = what active() returned before joining. Returns (ok, method, seconds).
        If the SoftAP itself was the previous connection, nothing is switched."""
        name, uuid = previous
        t0 = self.clock()
        if name == AP_NAME:
            return True, "was-already-on-ap", 0.0
        ssid = None
        if uuid:
            ssid = self.run(["nmcli", "-g", "802-11-wireless.ssid", "connection", "show", "uuid", uuid], 10).stdout.strip() or None
        methods = []
        if uuid:
            methods.append(("nmcli-up-uuid", ["nmcli", "-w", "15", "connection", "up", "uuid", uuid]))
        if ssid and self.which("iwctl"):                      # iwd backend: it knows the PSK when the NM profile does not
            methods.append(("iwctl-connect", ["iwctl", "station", self.iface, "connect", ssid]))
        methods.append(("nmcli-device-connect", ["nmcli", "-w", "15", "device", "connect", self.iface]))
        tried = []
        while self.clock() - t0 < max_s:
            for label, cmd in methods:
                r = self.run(cmd, 30)
                for _ in range(10):                          # DHCP takes a moment
                    if self.connected_elsewhere():
                        return True, label, round(self.clock() - t0, 1)
                    self.sleep(0.5)
                tried.append(f"{label}:rc={r.returncode}")
            self.sleep(2)
        self.log("restore methods tried:", tried[-6:])
        self.log(f"Wi-Fi NOT restored. By hand: nmcli connection up uuid {uuid}" if uuid else f"Wi-Fi NOT restored. By hand: nmcli device connect {self.iface}")
        return False, "none", round(self.clock() - t0, 1)
