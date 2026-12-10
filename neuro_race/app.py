"""Terminal workflow: calibrate, arm explicitly, then drive on fresh alpha PSD."""

import argparse
import asyncio
import os
import signal
import sys
from contextlib import AsyncExitStack, suppress
from math import isfinite
from pathlib import Path
from time import monotonic

from .alpha import AlphaGate, Frame, alpha_power, calibrate
from .hardware import CapsuleSource, ControlError, car_connection

POLL_SECONDS = 0.05
STALE_SECONDS = 2.5
HEARTBEAT_SECONDS = 0.35


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Управление машинкой с помощью альфа-ритма (8–13 Гц)")
    parser.add_argument("--simulate", action="store_true", help="синтетический сигнал, без оборудования")
    parser.add_argument("--drive", action="store_true", help="включить реальное движение после подтверждения")
    parser.add_argument("--car", help="точное уникальное BLE-имя машинки; обязательно с --drive")
    parser.add_argument("--serial", help="серийный номер Neiry HeadBand, если рядом несколько устройств")
    parser.add_argument("--speed", type=int, default=45, metavar="1–100", help="команда скорости в процентах (по умолчанию 45)")
    args = parser.parse_args(argv)
    if args.simulate and args.drive:
        parser.error("--simulate нельзя совмещать с --drive")
    if args.drive and not args.car:
        parser.error("для --drive укажите --car с точным BLE-именем")
    if not 1 <= args.speed <= 100:
        parser.error("--speed должен быть от 1 до 100")
    return args


class ConsoleCar:
    async def send(self, command):
        pass  # The dry run logs decisions, but has no Bluetooth transport.


class Simulation:
    def phase(self, phase):
        self.label = phase
        self.started = self.next_frame = monotonic()

    def poll(self):
        now = monotonic()
        if now < self.next_frame:
            return None
        self.next_frame = now + 0.10
        elapsed = now - self.started
        high = self.label == "active" or (self.label == "drive" and 0.35 <= elapsed < 1.65)
        freqs = range(5, 17)
        spectra = [[(6e-12 if high else 1e-12) if 8 <= f <= 13 else 1e-12 for f in freqs]]
        return Frame(now, alpha_power(freqs, spectra))


async def collect(source, seconds):
    end = monotonic() + seconds
    values = []
    while monotonic() < end:
        frame = source.poll()
        if frame is not None and frame.power is not None and 0 <= monotonic() - frame.at < STALE_SECONDS:
            values.append(frame.power)
        await asyncio.sleep(POLL_SECONDS)
    return values


async def calibrate_pilot(source, simulate):
    samples = []
    for phase, prompt in (
        ("rest", "СТОП: глаза открыты, смотрите в одну точку, не двигайте головой."),
        ("active", "ВПЕРЁД: закройте глаза, расслабьтесь, не напрягайте лицо и шею."),
    ):
        settle, record = (0.25, 1.1) if simulate else (3, 10)
        print(f"Калибровка — {prompt} Подготовка {settle:g} с, запись {record:g} с.", flush=True)
        if simulate:
            source.phase(phase)
        await collect(source, settle)
        print("Запись…", flush=True)
        values = await collect(source, record)
        print(f"PSD-пакетов: {len(values)}", flush=True)
        samples.append(values)
    try:
        thresholds = calibrate(*samples)
    except ValueError as error:
        raise ControlError(str(error)) from error
    print(f"Калибровка готова: СТОП ≤ {thresholds.off:.2e} В², ВПЕРЁД ≥ {thresholds.on:.2e} В².", flush=True)
    return thresholds


async def wait_for_arm(source, thresholds):
    import termios

    loop = asyncio.get_running_loop()
    ready = loop.create_future()
    fd = sys.stdin.fileno()

    def on_input():
        line = os.read(fd, 4096)
        if not line or line in (b"\n", b"\r\n"):
            loop.remove_reader(fd)
            ready.set_result(bool(line))

    termios.tcflush(fd, termios.TCIFLUSH)
    print("Машинка остановлена. Откройте глаза; Enter — разрешить движение, Ctrl+C — выйти.", flush=True)
    loop.add_reader(fd, on_input)
    try:
        while not ready.done():
            source.poll()
            await asyncio.sleep(POLL_SECONDS)
        if not ready.result():
            raise ControlError("Нет подтверждения из терминала")
    finally:
        loop.remove_reader(fd)
    await wait_for_low_alpha(source, thresholds.off)


async def wait_for_low_alpha(source, cutoff, *, clock=monotonic, pause=asyncio.sleep):
    print("Ждём свежий сигнал СТОП с открытыми глазами…", flush=True)
    confirmed = clock()
    while clock() - confirmed < 10:
        frame = source.poll()
        if (frame is not None and frame.power is not None and frame.at >= confirmed
                and 0 <= clock() - frame.at < STALE_SECONDS and frame.power <= cutoff):
            return
        await pause(POLL_SECONDS)
    raise ControlError("Не подтверждён сигнал СТОП. Движение не разрешено; повторите калибровку.")


async def drive(source, car, thresholds, speed, *, stale=STALE_SECONDS,
                clock=monotonic, pause=asyncio.sleep, duration=None):
    gate = AlphaGate(thresholds, stale=stale)
    started = last_good = clock()
    last_sent = float("-inf")
    last_command = None
    last_power_at = float("-inf")
    try:
        while duration is None or clock() - started < duration:
            frame = source.poll()
            now = clock()
            if now - last_good >= stale:
                # Do not let a packet that arrived after a gap restart this session.
                raise ControlError("Нет свежей PSD. Сеанс остановлен; проверьте HeadBand и перезапустите.")
            if frame is not None and frame.at < started:
                frame = None
            if (frame is not None and frame.at > last_good and 0 <= now - frame.at < stale
                    and frame.power is not None and isfinite(frame.power)):
                last_good = frame.at
            command = f"F,{speed}" if gate.update(frame, now) else "S"

            changed = command != last_command
            if changed or (command != "S" and now - last_sent >= HEARTBEAT_SECONDS):
                await car.send(command)
                last_command, last_sent = command, clock()
            if changed:
                print(f"Команда: {command}", flush=True)
            if duration is None and frame is not None and frame.power is not None and now - last_power_at >= 1:
                print(f"Альфа: {frame.power:.2e} В² · {command}", flush=True)
                last_power_at = now
            await pause(POLL_SECONDS)
    finally:
        if last_command != "S":
            with suppress(ControlError):
                await car.send("S")


async def run(args):
    if args.drive and not sys.stdin.isatty():
        raise ControlError("Запускайте --drive из интерактивного Terminal: нужен Enter для старта.")
    if args.drive:
        try:
            key = bytes.fromhex(Path("race.key").read_text().strip())
            if len(key) != 16:
                raise ValueError
        except (OSError, ValueError) as error:
            raise ControlError("Нужен файл race.key: создайте ключ команды по инструкции в README.") from error
    if not args.drive:
        print("Проверка без движения: команды только в терминале.", flush=True)
    async with AsyncExitStack() as stack:
        if args.simulate:
            source = Simulation()
        else:
            source = await stack.enter_async_context(CapsuleSource.open(args.serial))
        thresholds = await calibrate_pilot(source, args.simulate)
        car = ConsoleCar()
        if args.drive:
            car = await stack.enter_async_context(car_connection(args.car, key))
            await wait_for_arm(source, thresholds)
            await car.arm()
        if args.simulate:
            source.phase("drive")
        else:
            print("Высокая альфа — вперёд, низкая — стоп. Ctrl+C — завершить.", flush=True)
        await drive(source, car, thresholds, args.speed, duration=2.7 if args.simulate else None)


async def run_with_signals(args):
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    assert task is not None
    installed = False
    with suppress(NotImplementedError):
        loop.add_signal_handler(signal.SIGTERM, task.cancel)
        installed = True
    try:
        await run(args)
    finally:
        if installed:
            loop.remove_signal_handler(signal.SIGTERM)


def main(argv=None):
    try:
        asyncio.run(run_with_signals(parse_args(argv)))
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("Сеанс завершён.", flush=True)
        return 130
    except Exception as error:
        print(f"Ошибка: {error}", file=sys.stderr, flush=True)
        return 1
    return 0
