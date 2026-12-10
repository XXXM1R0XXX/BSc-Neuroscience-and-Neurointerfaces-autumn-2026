"""Capsule HeadBand input and lesson 3 Nordic UART output."""

import asyncio
import hmac
import platform
import sys
from contextlib import asynccontextmanager
from math import isfinite
from pathlib import Path
from time import monotonic

from .alpha import Frame, alpha_power

UART_SERVICE_UUID = "6E400001-B5A3-F393-E0A9-E50E24DCCA9E"
UART_RX_UUID = "6E400002-B5A3-F393-E0A9-E50E24DCCA9E"
UART_TX_UUID = "6E400003-B5A3-F393-E0A9-E50E24DCCA9E"


class ControlError(RuntimeError):
    pass


def arm_command(key, nonce):
    proof = hmac.digest(key, b"neuro-race-v1:" + nonce, "sha256")[:8]
    return b"A," + proof.hex().encode("ascii")


class PsdClock:
    """Map SDK milliseconds to monotonic time via the least-delayed packet seen."""

    def __init__(self):
        self.last = -1
        self.offset = float("inf")

    def stamp(self, milliseconds, arrival):
        if milliseconds <= self.last:
            return None
        self.last = milliseconds
        seconds = milliseconds / 1000
        self.offset = min(self.offset, arrival - seconds)
        return min(arrival, seconds + self.offset)


def read_psd(psd):
    n = psd.get_frequencies_count()
    frequencies = [psd.get_frequency(i) for i in range(n)]
    spectra = [[psd.get_psd(ch, i) for i in range(n)] for ch in range(psd.get_channels_count())]
    return alpha_power(frequencies, spectra)


def read_resistances(report):
    result = []
    for channel in range(len(report)):
        value = report.get_value(channel)
        result.append((report.get_channel_name(channel), value / 1000 if isfinite(value) and value > 0 else None))
    return tuple(result)


class CapsuleSource:
    def __init__(self):
        self.locator = self.device = self.latest = None
        self.status = self.callback_error = None
        self.started = False
        self.clock = PsdClock()
        self.contact = None
        self.serial = None

    @classmethod
    @asynccontextmanager
    async def open(cls, serial):
        source = cls()
        try:
            await source._start(serial)
            yield source
        finally:
            source._close()

    async def _start(self, serial):
        if sys.platform != "darwin" or platform.machine() != "arm64":
            raise ControlError("CapsuleSDK требует macOS и Python arm64 (Apple Silicon). Для проверки: --simulate.")

        from CapsuleSDK.Capsule import Capsule, Capsule_Log_Level
        from CapsuleSDK.Device import Device, Device_Connection_Status as Status
        from CapsuleSDK.DeviceLocator import DeviceLocator
        from CapsuleSDK.DeviceType import DeviceType

        path = Path(__file__).resolve().parents[1] / "CapsuleSDK" / "libCapsuleClient.dylib"
        capsule = Capsule(str(path))
        capsule.set_log_level(Capsule_Log_Level.Error)
        self.locator = DeviceLocator(capsule.get_lib())
        self.connected_value = Status.Device_ConnectionState_Connected
        discovered = []
        answered = False

        def on_devices(_locator, devices, _reason):
            nonlocal answered
            try:
                discovered[:] = [devices[i].get_serial() for i in range(len(devices))]
                answered = True
            except Exception as error:
                self.callback_error = error

        def on_connection(_device, status):
            value = getattr(status, "value", status)
            if self.started and value != self.connected_value:
                self.callback_error = ControlError("Neiry HeadBand отключился")
            self.status = value

        def on_psd(_device, psd):
            try:
                stamp = self.clock.stamp(psd.get_timestamp(), monotonic())
                if stamp is not None:
                    self.latest = Frame(stamp, read_psd(psd))
            except Exception as error:
                self.callback_error = error

        def on_resistances(_device, report):
            try:
                self.contact = (monotonic(), read_resistances(report))
            except Exception as error:
                print(f"Не удалось прочитать сопротивление электродов: {error}", file=sys.stderr, flush=True)

        self.locator.set_on_devices_list(on_devices)
        print("Ищем Neiry HeadBand…", flush=True)
        self.locator.request_devices(DeviceType.Band, 10)
        await self._wait(lambda: answered, 15, "Не дождались ответа от CapsuleSDK")
        if not discovered:
            raise ControlError("Neiry HeadBand не найден. Проверьте Bluetooth и питание.")
        if serial is None:
            if len(discovered) != 1:
                raise ControlError("Укажите --serial. Найдены: " + ", ".join(discovered))
            serial = discovered[0]
        if serial not in discovered:
            raise ControlError("Не найден указанный HeadBand. Найдены: " + ", ".join(discovered))
        self.device = Device(self.locator, serial, self.locator.get_lib())
        self.device.set_on_connection_status_changed(on_connection)
        self.device.set_on_psd(on_psd)
        self.device.set_on_resistances(on_resistances)
        self.device.connect(bipolarChannels=False)
        await self._wait(lambda: self.status in (self.connected_value, Status.Device_ConnectionState_UnsupportedConnection),
                         30, "Не дождались подключения Neiry HeadBand")
        if self.status != self.connected_value:
            raise ControlError("Устройство не поддерживает запрошенное подключение")
        self.device.start()
        self.started = True
        self.serial = serial
        print(f"HeadBand подключён: {serial}", flush=True)

    def _pump(self):
        self.locator.update()
        if self.callback_error is not None:
            raise ControlError(f"Ошибка Neiry HeadBand: {self.callback_error}") from self.callback_error

    async def _wait(self, done, timeout, message):
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            self._pump()
            if done():
                return
            await asyncio.sleep(0.02)
        raise ControlError(message)

    def poll(self):
        self._pump()
        frame, self.latest = self.latest, None
        return frame

    def _close(self):
        if self.device is None:
            return
        self.started, started = False, self.started
        operations = []
        if started and self.status == self.connected_value:
            operations.append(self.device.stop)
        if self.status == self.connected_value:
            operations.append(self.device.disconnect)
        operations.append(self.device.release)
        for operation in operations:
            try:
                operation()
            except Exception as error:
                print(f"Не удалось корректно завершить сеанс CapsuleSDK: {error}", file=sys.stderr, flush=True)


class BleCar:
    def __init__(self, client, key):
        self.client = client
        self.key = key
        self.nonce = None
        self.armed = False

    @property
    def connected(self):
        return self.client.is_connected

    async def verify_firmware(self):
        expected = b"R1:"
        challenge = await self._read_until(lambda data: data.startswith(expected) and len(data) == 19)
        if challenge is None:
            raise ControlError("Нужна прошивка race-alpha и файл race.key на ESP32 (см. README)")
        try:
            self.nonce = bytes.fromhex(challenge[len(expected):].decode("ascii"))
        except ValueError as error:
            raise ControlError("Некорректный ответ прошивки race-alpha") from error
        if len(self.nonce) != 8:
            raise ControlError("Некорректный ответ прошивки race-alpha")

    async def _read_until(self, accepted):
        end = monotonic() + 1.5
        while monotonic() < end:
            data = bytes(await asyncio.wait_for(self.client.read_gatt_char(UART_TX_UUID), 0.8))
            if accepted(data):
                return data
            await asyncio.sleep(0.05)
        return None

    async def arm(self):
        if self.armed and self.connected:
            return  # same authenticated connection, not a reconnect
        if self.nonce is None:
            raise ControlError("Прошивка машинки не проверена")
        await self._write(arm_command(self.key, self.nonce))
        reply = await self._read_until(lambda data: data in (b"OK R1", b"NO R1"))
        if reply is None:
            raise ControlError("ESP32 не подтвердила разрешение движения. Подключите машинку заново.")
        if reply == b"NO R1":
            raise ControlError("Ключ отклонён. Проверьте, что race.key совпадает на Mac и плате.")
        self.armed = True

    async def send(self, command):
        if command != "S" and not self.armed:
            raise ControlError("Движение не разрешено")
        await self._write(command.encode("ascii"))

    async def _write(self, payload):
        if not self.client.is_connected:
            raise ControlError("Bluetooth-соединение с машинкой потеряно")
        try:
            await asyncio.wait_for(self.client.write_gatt_char(UART_RX_UUID, payload, response=True), 0.8)
        except Exception as error:
            raise ControlError(f"Не удалось записать команду по Bluetooth: {error!s}") from error


@asynccontextmanager
async def car_connection(name, key):
    from bleak import BleakClient, BleakScanner

    print(f"Ищем машинку {name!r}…", flush=True)
    found = await BleakScanner.discover(timeout=5, return_adv=True, service_uuids=[UART_SERVICE_UUID])
    matches = [device for device, adv in found.values() if (adv.local_name or device.name) == name]
    if not matches:
        raise ControlError(f"Машинка {name!r} с сервисом Nordic UART не найдена")
    if len(matches) != 1:
        raise ControlError(f"Найдено несколько машинок {name!r}. Задайте каждой уникальное BLE-имя.")
    client = BleakClient(matches[0], timeout=10)
    car = BleCar(client, key)
    try:
        await asyncio.wait_for(client.connect(), 15)
        await car.verify_firmware()
        await car.send("S")
        print(f"Машинка подключена: {name}", flush=True)
        yield car
    finally:
        if client.is_connected:
            try:
                await car.send("S")
            except ControlError as error:
                print(f"Стоп не подтверждён: {error}. При необходимости выключите питание машинки.",
                      file=sys.stderr, flush=True)
            finally:
                try:
                    await asyncio.wait_for(client.disconnect(), 3)
                except Exception as error:
                    print(f"Не удалось завершить Bluetooth-соединение: {error}", file=sys.stderr, flush=True)
