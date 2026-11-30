"""Laptop-side telemetry tee: copy every datagram received on a local UDP port to the Pi.

The firmware sends each 0xCF52 frame to the RC sender's source port AND to `<sender ip>:4211` (udp_logger_port). A
process on the laptop that owns port 4211 (instead of tools/bench/flight_logger.py) can therefore hand the same
bytes to the Pi without any firmware change:

    python -m edge.flight_link.tee --listen 0.0.0.0:4211 --forward PI_IP:4211

Raw bytes are forwarded untouched; the Pi's runner validates magic, size and CRC. Needs both machines on the ESP
SoftAP (station-to-station forwarding on that AP is not verified, see docs/PI_ESP32_FLIGHT_LINK_UK.md).
"""
import argparse
import socket


def _addr(text):
    host, _, port = text.rpartition(':')
    return host, int(port)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--listen', type=_addr, default=('0.0.0.0', 4211))
    p.add_argument('--forward', type=_addr, required=True, nargs='+')
    p.add_argument('--duration', type=float, default=None)
    args = p.parse_args(argv)
    run(args.listen, args.forward, args.duration)


def run(listen, forward, duration=None, sock=None):
    import time
    rx = sock or socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    if sock is None: rx.bind(listen)
    rx.settimeout(0.2)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    started, count = time.monotonic(), 0
    try:
        while duration is None or time.monotonic()-started < duration:
            try:
                data, _ = rx.recvfrom(2048)
            except socket.timeout:
                continue
            for target in forward: tx.sendto(data, target)
            count += 1
    except KeyboardInterrupt:
        pass
    finally:
        tx.close()
        if sock is None: rx.close()
    return count


if __name__ == '__main__':
    main()
