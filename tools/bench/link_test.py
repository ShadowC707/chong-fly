#!/usr/bin/env python3
"""
Wi-Fi/RC link test driver (Linux, NetworkManager). Run from anywhere; paths come from this file's location.
  * preflight: default route -> tether mode (internet via a non-Wi-Fi interface) or fallback (the Wi-Fi is the only uplink)
  * joins the ESP SoftAP chong-fly-rc (or stays on it), runs ONE sender (--no-gamepad --log --duration),
    ping -i 0.02 in parallel, iwctl / `iw` pollers if those tools are installed, then the plot_link.py report;
    ALWAYS comes back to the Wi-Fi connection that was active before (unless --keep-ap).
No motors: the sender is M0 (ARM impossible); the ESP drives nothing in M0.
"""
import argparse, csv, json, os, re, shutil, signal, subprocess, sys, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wifi_ap

ESP_IP = "192.168.4.1"
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = sys.executable
SENDER = f"{REPO}/edge/embedded/esp32_flight/gpw70_udp_sender.py"
PLOT = f"{REPO}/tools/bench/plot_link.py"
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

ap = argparse.ArgumentParser()
ap.add_argument("--duration", type=float, default=330.0, help="sender run length, s (30 s warm-up + 5 min)")
ap.add_argument("--warmup", type=float, default=30.0)
ap.add_argument("--outdir", default=f"{REPO}/logs")
ap.add_argument("--prefix", default="link_test")
ap.add_argument("--restore-test", action="store_true", help="only: join AP, then restore the previous Wi-Fi, report timing")
ap.add_argument("--keep-ap", action="store_true", help="do NOT switch back to the previous Wi-Fi at the end")
ap.add_argument("--join-timeout", type=float, default=120.0, help="max time to wait for ESP AP + telemetry")
ap.add_argument("--iface", default=None, help="Wi-Fi interface (default: the first device of type wifi)")
args = ap.parse_args()

ts = time.strftime("%Y%m%d_%H%M%S")
base = os.path.join(args.outdir, f"{args.prefix}_{ts}")
os.makedirs(args.outdir, exist_ok=True)
state = {"stop": False}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


sh = wifi_ap.sh
WIFI = wifi_ap.Wifi(args.iface, log=log)
IFACE = WIFI.iface


def route_dev():
    out = sh(["ip", "-4", "route", "get", "1.1.1.1"]).stdout
    m = re.search(r"dev (\S+)", out)
    return m.group(1) if m else None


def wifi_poller(path, stop_evt):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "scanning", "rssi_dbm", "tx_kbps"])
        while not stop_evt.is_set() and shutil.which("iwctl"):
            t = time.time()
            try:
                txt = ANSI.sub("", sh(["iwctl", "station", IFACE, "show"], 5).stdout)
                sc = 1 if re.search(r"Scanning\s+yes", txt) else 0
                rs = re.search(r"\bRSSI\s+(-?\d+)", txt)
                tx = re.search(r"TxBitrate\s+(\d+)", txt)
                w.writerow([f"{t:.3f}", sc, rs.group(1) if rs else "", tx.group(1) if tx else ""])
                f.flush()
            except Exception:
                pass
            stop_evt.wait(max(0.0, 0.25 - (time.time() - t)))


def iw_poller(path, stop_evt):
    """10 Hz read-only `iw dev <iface> station dump`: cumulative tx retries/failed etc. -> tells whether
    frames were retransmitted (air / ESP not ACKing) or just held in the laptop queue."""
    keys = {"tx retries": "tx_retries", "tx failed": "tx_failed", "tx packets": "tx_packets",
            "rx drop misc": "rx_drop_misc", "beacon loss": "beacon_loss", "rx packets": "rx_packets"}
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch"] + list(keys.values()) + ["signal_avg", "tx_bitrate"])
        while not stop_evt.is_set() and shutil.which("iw"):
            t = time.time()
            try:
                txt = sh(["iw", "dev", IFACE, "station", "dump"], 3).stdout
                vals = []
                for k in keys:
                    m = re.search(rf"{k}:\s+(\d+)", txt)
                    vals.append(m.group(1) if m else "")
                sa = re.search(r"signal avg:\s+(-?\d+)", txt)
                tb = re.search(r"tx bitrate:\s+([\d.]+)", txt)
                w.writerow([f"{t:.3f}"] + vals + [sa.group(1) if sa else "", tb.group(1) if tb else ""])
                f.flush()
            except Exception:
                pass
            stop_evt.wait(max(0.0, 0.1 - (time.time() - t)))


def on_term(*_):
    state["stop"] = True
    raise SystemExit("terminated")


signal.signal(signal.SIGTERM, on_term)
procs = []
res = {"base": base}
previous = (None, None)
try:
    # ---- preflight -----------------------------------------------------------------------
    dev = route_dev()
    mode = "tether" if (dev and dev != IFACE) else "fallback"
    previous = WIFI.active()
    res["internet_route_dev_before"] = dev
    res["mode"] = mode
    log(f"preflight: internet route via {dev!r} -> mode={mode} "
        f"({'the Wi-Fi may stay on the AP all test' if mode == 'tether' else 'the Wi-Fi is the only uplink: internet is cut during the test, auto-restore at the end'})")
    t_begin = time.time()

    # ---- join AP -------------------------------------------------------------------------
    if not WIFI.join(args.join_timeout, stop=lambda: state["stop"]):
        raise SystemExit("could not join the ESP SoftAP (is the ESP powered?)")
    res["internet_route_dev_on_ap"] = route_dev()
    log("route to internet while on AP:", res["internet_route_dev_on_ap"])
    if mode == "tether" and res["internet_route_dev_on_ap"] == IFACE:
        log("WARNING: default route moved to the Wi-Fi after joining the AP -> this run is NOT tether-clean")
    # wait for the ESP to answer ICMP (AP is up, ESP network stack alive)
    ok = False
    for _ in range(40):
        if sh(["ping", "-n", "-c", "1", "-W", "1", ESP_IP], 5).returncode == 0:
            ok = True
            break
        time.sleep(0.5)
    log("ESP answers ping:", ok)
    if not ok:
        raise SystemExit("ESP does not answer ping on 192.168.4.1")

    if args.restore_test:
        time.sleep(3)
        raise SystemExit("restore-test: leaving AP now (finally-block restores the previous Wi-Fi)")
    # ---- collectors + sender ---------------------------------------------------------------
    stop_evt = threading.Event()
    th = threading.Thread(target=wifi_poller, args=(base + "_wifi.csv", stop_evt), daemon=True)
    th.start()
    th2 = threading.Thread(target=iw_poller, args=(base + "_iw.csv", stop_evt), daemon=True)
    th2.start()
    ping_f = open(base + "_ping.log", "w")
    ping = subprocess.Popen(["ping", "-D", "-O", "-n", "-i", "0.02", ESP_IP], stdout=ping_f, stderr=subprocess.STDOUT)
    procs.append(ping)
    t_start = time.time()
    sender_out = open(base + "_sender_hud.txt", "w")
    sender = subprocess.Popen([PY, SENDER, "--no-gamepad", "--log", "--log-out", base + ".csv",
                               "--duration", str(args.duration)],
                              stdin=subprocess.DEVNULL, stdout=sender_out, stderr=subprocess.STDOUT,
                              cwd=os.path.dirname(SENDER))
    procs.append(sender)
    log(f"sender started (single run, {args.duration:.0f} s). Do NOT touch the laptop network meanwhile.")
    try:
        sender.wait(timeout=args.duration + 25)
    except subprocess.TimeoutExpired:
        log("sender did not exit in time -> SIGINT")
        sender.send_signal(signal.SIGINT)
        sender.wait(timeout=10)
    t_end = time.time()
    res["sender_exit"] = sender.returncode
    ping.send_signal(signal.SIGINT)
    try:
        ping.wait(timeout=5)
    except subprocess.TimeoutExpired:
        ping.kill()
    stop_evt.set()
    th.join(timeout=3)
    th2.join(timeout=3)
    ping_f.close()
    sender_out.close()

    # iwd + tailscaled journal for the test window (read-only)
    for unit, suffix in (("iwd", "_iwd_journal.txt"), ("tailscaled", "_tailscaled_journal.txt"),
                         ("NetworkManager", "_nm_journal.txt")):
        jr = sh(["journalctl", "-u", unit, "--since", f"@{int(t_start)}", "--until", f"@{int(t_end) + 1}",
                 "--no-pager", "-o", "short-unix"], 20).stdout
        with open(base + suffix, "w") as f:
            f.write(jr)
        res[f"{unit}_journal_lines"] = len([l for l in jr.splitlines() if l.strip() and not l.startswith("--")])
finally:
    for p in procs:
        if p.poll() is None:
            try:
                p.send_signal(signal.SIGINT)
                p.wait(timeout=5)
            except Exception:
                p.kill()
    if args.keep_ap:
        log("keep-ap: the Wi-Fi is left on the AP")
        res["wifi_restored"] = None
    else:
        log("restoring the previous Wi-Fi connection ...")
        ok_h, how, secs = WIFI.restore(previous)
        res["wifi_restored"] = ok_h; res["restore_method"] = how; res["restore_seconds"] = secs
        res["internet_route_dev_after"] = route_dev()
        log("Wi-Fi restored:", ok_h, "via", how, f"in {secs}s", "| route dev:", res["internet_route_dev_after"])

# ---- report (internet is back; analysis is local-only) ---------------------------------------
if os.path.exists(base + ".csv"):
    r = subprocess.run([PY, PLOT, base + ".csv", "--ping", base + "_ping.log", "--wifi-log", base + "_wifi.csv",
                        "--warmup", str(args.warmup), "--out", base + ".png", "--json", base + "_report.json"],
                       capture_output=True, text=True)
    print(r.stdout)
    print(r.stderr[-1500:])
    res["plot_exit"] = r.returncode
else:
    log("no CSV produced")
print("DRIVER_RESULT", json.dumps(res))
