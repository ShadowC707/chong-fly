"""tools/bench/wifi_ap.py: the bench drivers join the drone SoftAP and must ALWAYS come back to the connection that was active before. Fake nmcli only."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "bench"))
import wifi_ap  # noqa: E402

NETS = {"u-office": ("Office:2", "OfficeSSID", "10.0.0.5"), "u-ap": ("chong-fly-rc", "chong-fly-rc", "192.168.4.2")}


class FakeNet:
    """A laptop with one Wi-Fi interface `wlp2s0`. `up_uuid_fails`: nmcli refuses 'up uuid' (the 'Secrets were required' case)."""

    def __init__(self, current="u-office", *, up_uuid_fails=False, device_connects_to="u-ap", iwctl=False, ap_appears_after=1):
        self.current, self.up_uuid_fails, self.device_to, self.iwctl = current, up_uuid_fails, device_connects_to, iwctl
        self.ap_after, self.calls, self.now = ap_appears_after, [], 0.0

    def run(self, cmd, timeout=40):
        self.calls.append(cmd)
        out, rc = "", 0
        c = " ".join(cmd)
        if c.startswith("nmcli -t -f DEVICE,TYPE device"):
            out = "lo:loopback\nwlp2s0:wifi\nenp0:ethernet\n"
        elif c.startswith("ip -4 -br addr show"):
            out = f"wlp2s0 UP {NETS[self.current][2]}/24\n" if self.current else "wlp2s0 DOWN\n"
        elif "connection show --active" in c:
            if self.current:
                out = f"{NETS[self.current][0]}:{self.current}:802-11-wireless:wlp2s0\ndocker0:x:bridge:docker0\n"
        elif c.startswith("nmcli -g 802-11-wireless.ssid"):
            out = NETS[cmd[-1]][1] + "\n"
        elif "connection up id chong-fly-rc" in c:
            self.ap_after -= 1
            if self.ap_after <= 0:
                self.current = "u-ap"
            else:
                rc = 4
        elif "connection up uuid" in c:
            if self.up_uuid_fails:
                rc = 4
            else:
                self.current = cmd[-1]
        elif c.startswith("iwctl station"):
            self.current = next(u for u, v in NETS.items() if v[1] == cmd[-1])
        elif "device connect" in c:
            self.current = self.device_to
        return subprocess.CompletedProcess(cmd, rc, out, "Secrets were required" if rc else "")

    def wifi(self):
        def sleep(s): self.now += s
        return wifi_ap.Wifi(run=self.run, which=lambda name: "/usr/bin/iwctl" if (name == "iwctl" and self.iwctl) else None, sleep=sleep,
                            clock=lambda: self.now, log=lambda *a: None)


def test_interface_is_detected_and_the_active_connection_with_a_colon_in_its_name_is_read_whole() -> None:
    w = FakeNet().wifi()
    assert w.iface == "wlp2s0"
    assert w.active() == ("Office:2", "u-office")


def test_join_retries_until_the_ap_appears_and_restore_returns_to_the_previous_connection() -> None:
    net = FakeNet(ap_appears_after=3)
    w = net.wifi()
    before = w.active()
    assert w.join(60) is True and net.current == "u-ap"
    assert w.restore(before)[:2] == (True, "nmcli-up-uuid")
    assert net.current == "u-office"


def test_restore_falls_back_to_iwctl_with_the_previous_ssid_when_nmcli_refuses() -> None:
    net = FakeNet(up_uuid_fails=True, iwctl=True)
    w = net.wifi()
    before = w.active()
    w.join(60)
    assert w.restore(before)[:2] == (True, "iwctl-connect")
    assert net.current == "u-office" and ["iwctl", "station", "wlp2s0", "connect", "OfficeSSID"] in net.calls


def test_without_iwctl_the_last_resort_is_device_connect_and_staying_on_the_ap_is_a_failure() -> None:
    net = FakeNet(up_uuid_fails=True, device_connects_to="u-ap")                          # NetworkManager picks the AP again (autoconnect)
    w = net.wifi()
    before = w.active()
    w.join(60)
    ok, method, _ = w.restore(before, max_s=20)
    assert (ok, method) == (False, "none") and net.current == "u-ap"
    assert not any(c[0] == "iwctl" for c in net.calls)


def test_a_laptop_that_was_already_on_the_ap_is_not_switched_away() -> None:
    net = FakeNet(current="u-ap")
    w = net.wifi()
    before = w.active()
    assert w.restore(before) == (True, "was-already-on-ap", 0.0)
    assert not any("connection up" in " ".join(c) or "device connect" in " ".join(c) for c in net.calls)


def test_no_previous_connection_only_asks_networkmanager_to_connect_the_device() -> None:
    net = FakeNet(current=None, device_connects_to="u-office")
    w = net.wifi()
    before = w.active()
    assert before == (None, None)
    net.current = "u-ap"
    assert w.restore(before)[:2] == (True, "nmcli-device-connect")


def test_a_missing_binary_or_a_timeout_never_raises() -> None:
    assert wifi_ap.sh(["definitely-not-a-binary-xyz"]).returncode == 127
    assert wifi_ap.sh([sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.2).returncode == 124


@pytest.mark.parametrize("name", ["link_test.py", "flow_bench.py", "wifi_ap.py"])
def test_no_private_network_identifiers_or_home_paths_in_the_drivers(name) -> None:
    import re
    text = (Path(__file__).resolve().parents[1] / "tools" / "bench" / name).read_text()
    assert not re.search(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", text)   # no connection uuid
    assert "/home/" not in text and "192.168.0." not in text
