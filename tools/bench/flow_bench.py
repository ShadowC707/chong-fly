#!/usr/bin/env python3
"""
Стендовий драйвер перевірки знаку/масштабу потоку PMW3901 (Linux, NetworkManager; шляхи беруться з розташування файла).

НІЯКИХ моторів: ESP на USB (живлення від USB, 5V-дюпон від AIO ЗНЯТО), 3S ВІДКЛЮЧЕНО. ESP у M0 (пінги disarmed), AIO без живлення. Дрон у руці.

Що робить:
  1. запам'ятовує активне Wi-Fi з'єднання, входить у SoftAP chong-fly-rc (nmcli), запускає tools/bench/flight_logger.py record --active-ping;
  2. веде тебе звуками й текстом: нерухомо -> ВПЕРЕД -> нерухомо -> НАЗАД -> нерухомо -> ВЛІВО -> нерухомо -> ВПРАВО -> нерухомо, ×REPS;
     кожен рух = ~30 см за вікно 3 с від дзвінка GO до дзвінка STOP; вікна пишуться в cues.json у годиннику логера (CLOCK_MONOTONIC, мкс mod 2^32);
  3. ЗАВЖДИ (finally/SIGTERM/SIGHUP) повертає Wi-Fi на те саме з'єднання, що було до запуску (tools/bench/wifi_ap.py);
  4. запускає tools/bench/flow_sign_check.py і друкує підсумок.

Без тетерингу інтернет (і сесія Claude) зникає на час запуску (~3 хв) — це очікувано, повернення автоматичне.
--dry-run: лише розклад, нічого не чіпає. --no-network: ноутбук УЖЕ в AP (або тетеринг), мережу не перемикаємо.
"""
import argparse, json, os, signal, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wifi_ap

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = sys.executable
LOGGER = f"{REPO}/tools/bench/flight_logger.py"
CHECK = f"{REPO}/tools/bench/flow_sign_check.py"
SND = "/usr/share/sounds/freedesktop/stereo/"
SOUNDS = {"tick": "message.oga", "go": "bell.oga", "stop": "complete.oga", "warn": "dialog-warning.oga"}
MOVES = [("forward", "ВПЕРЕД  (куди дивиться ніс)", "→"), ("back", "НАЗАД", "←"), ("left", "ВЛІВО  (ніс лишається вперед!)", "↰"),
         ("right", "ВПРАВО (ніс лишається вперед!)", "↱")]
MOVE_S, STILL_S, PREP_S, SETTLE_S = 3.0, 1.5, 3.0, 0.5   # вікно руху; вікно «нерухомо»; підготовка з відліком; пауза після STOP до вікна «нерухомо»


def build_schedule(reps: int) -> list[dict]:
    """[{label, kind: still|move, dur}] — чиста функція (перевіряється --dry-run)."""
    steps = [{"label": "still", "dur": 4.0, "title": "ТРИМАЙ НЕРУХОМО (дрейф датчика без руху)"}]
    for _ in range(reps):
        for lab, title, _arrow in MOVES:
            steps.append({"label": lab, "dur": MOVE_S, "title": title})
            steps.append({"label": "still", "dur": STILL_S, "title": "нерухомо"})
    return steps


def mono_s() -> float:
    """Годинник host_ts_s логера: (monotonic_ns // 1000) & 0xFFFFFFFF, у секундах."""
    return ((time.monotonic_ns() // 1000) & 0xFFFFFFFF) * 1e-6


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Audio:
    def __init__(self, enabled):
        self.enabled, self.p = enabled, None

    def play(self, name):
        if not self.enabled:
            return
        sys.stdout.write("\a")
        sys.stdout.flush()
        if self.p is not None and self.p.poll() is None:
            return                                           # один плеєр одночасно; \a усе одно задзвонив
        try:
            self.p = subprocess.Popen(["paplay", SND + SOUNDS[name]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            self.enabled = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2, help="скільки разів повторити цикл вперед/назад/вліво/вправо")
    ap.add_argument("--outdir", default=f"{REPO}/logs")
    ap.add_argument("--prefix", default="flow_bench")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-network", action="store_true", help="не перемикати Wi-Fi: ноутбук уже в AP / на тетерингу")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--intro-s", type=float, default=15.0, help="час, щоб узяти дрон у руки після старту логера")
    ap.add_argument("--join-timeout", type=float, default=120.0)
    ap.add_argument("--iface", default=None, help="Wi-Fi інтерфейс (за замовч. перший пристрій типу wifi)")
    ap.add_argument("--esp-ip", default="192.168.4.1", help="лише для самоперевірки з фейковим ESP (127.0.0.1)")
    args = ap.parse_args()

    steps = build_schedule(args.reps)
    total = args.intro_s + sum(PREP_S + s["dur"] + (SETTLE_S if s["label"] != "still" else 0.0) for s in steps)
    if args.dry_run:
        log(f"DRY-RUN: {len(steps)} кроків, ≈{total:.0f} с (+ мережа/логер ≈60 с)")
        for i, s in enumerate(steps):
            log(f"  {i:2d} {s['label']:<8} {s['dur']:.1f} с  {s['title']}")
        return 0

    ts = time.strftime("%Y%m%d_%H%M%S")
    base = os.path.join(args.outdir, f"{args.prefix}_{ts}")
    os.makedirs(args.outdir, exist_ok=True)
    csv_path, cues_path = base + ".csv", base + "_cues.json"
    wifi = wifi_ap.Wifi(args.iface, log=log)
    previous = wifi.active()
    log(f"{wifi.iface} зараз: {previous[0]!r}; це з'єднання буде відновлено в кінці")
    state = {"stop": False}

    def on_term(*_):
        state["stop"] = True
        raise SystemExit("terminated")
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGHUP, on_term)

    logger = None
    cues = []
    audio = Audio(not args.no_audio)
    rc = 1
    try:
        if not args.no_network:
            if not previous[1]:
                log("УВАГА: Wi-Fi не був підключений; після тесту лише `nmcli device connect`")
            if not wifi.join(args.join_timeout):
                raise SystemExit("не вдалось увійти в SoftAP chong-fly-rc (ESP живиться від USB? мине ≈9 с після ресету)")
        elif not wifi.on_ap():
            log("УВАГА: --no-network, але Wi-Fi не в 192.168.4.x; якщо ESP досяжний іншим шляхом — ок")
        logger = subprocess.Popen([PY, LOGGER, "record", "--active-ping", "--esp-ip", args.esp_ip, "--duration", f"{total + 25:.0f}", "--out", csv_path],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        log(f"логер запущено (pid {logger.pid}), CSV {csv_path}")
        t_wait = time.time() + 25
        while time.time() < t_wait and (not os.path.exists(csv_path) or sum(1 for _ in open(csv_path)) < 60):
            if logger.poll() is not None:
                raise SystemExit("логер завершився завчасно")
            time.sleep(0.5)
        else:
            if not os.path.exists(csv_path) or sum(1 for _ in open(csv_path)) < 60:
                raise SystemExit("телеметрії з ESP нема за 25 с")
        log("телеметрія йде. ВІЗЬМИ ДРОН У РУКИ: ніс уперед, горизонтально, ≈20 см над килимком (висотомір дивиться вниз). Мотори не живляться.")
        audio.play("warn")
        t_end = time.time() + args.intro_s
        while time.time() < t_end:
            print(f"\r  старт через {t_end - time.time():4.1f} с   ", end="", flush=True)
            time.sleep(0.2)
        print()
        for i, s in enumerate(steps):
            if state["stop"] or logger.poll() is not None:
                raise SystemExit("перервано (логер або сигнал)")
            if s["label"] != "still" or i == 0:
                log(f"[{i + 1}/{len(steps)}] ДАЛІ: {s['title']}")
                for k in range(int(PREP_S), 0, -1):
                    audio.play("tick")
                    print(f"\r   {k}…  ", end="", flush=True)
                    time.sleep(1.0)
                print()
            t0 = mono_s()                                     # «нерухомо» після руху стартує одразу після STOP+SETTLE, без відліку
            if s["label"] != "still":
                audio.play("go")
                log(f"   GO  — {s['title']}: ≈30 см за {s['dur']:.0f} с, плавно, без повороту носа")
            else:
                log(f"   {s['title']} ({s['dur']:.1f} с)")
            time.sleep(s["dur"])
            t1 = mono_s()
            cues.append({"label": s["label"], "t0": t0, "t1": t1})
            if s["label"] != "still":
                audio.play("stop")
                log("   STOP — завмри")
                time.sleep(SETTLE_S)
        log("рухи завершено, чекаю хвіст логера")
        time.sleep(2.0)
        rc = 0
    except SystemExit as e:
        log("ЗУПИНЕНО:", e)
    except Exception as e:                       # noqa: BLE001 — драйвер мусить дійти до finally і повернути мережу
        log("ВИНЯТОК:", repr(e))
    finally:
        if logger is not None and logger.poll() is None:
            logger.send_signal(signal.SIGINT)
            try:
                logger.wait(timeout=15)
            except subprocess.TimeoutExpired:
                logger.terminate()
        json.dump({"distance_m": 0.3, "cues": cues}, open(cues_path, "w"), indent=1)
        if not args.no_network:
            ok, how, secs = wifi.restore(previous)
            log(f"Wi-Fi відновлено: {ok} (спосіб {how}, {secs} с)")
        print()
        if rc == 0 or len(cues) >= 5:
            r = subprocess.run([PY, CHECK, "--csv", csv_path, "--cues", cues_path, "--json", base + "_result.json"], capture_output=True, text=True)
            print(r.stdout or r.stderr)
        log(f"файли: {csv_path}  {cues_path}  {base}_result.json")
    return rc


if __name__ == "__main__":
    sys.exit(main())
