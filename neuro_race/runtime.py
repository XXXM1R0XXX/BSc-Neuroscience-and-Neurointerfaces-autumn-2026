"""One controller on the Mac main thread; Gradio only sends commands and reads telemetry."""

import asyncio
import logging
from collections import deque
from math import isfinite
from time import monotonic

from .calibration import Calibration
from .hardware import ControlError
from .race import Direction, RaceGate, Settings

LOG = logging.getLogger(__name__)
PSD_TIMEOUT = 2.5
UI_TIMEOUT = 3.0
REFRESH_MOVE = 0.35
POLL_INTERVAL = 0.05
HISTORY_SECONDS = 30


class Runtime:
    def __init__(self, open_band, open_car, *, sim_band=None, sim_car=None, clock=monotonic):
        self.clock = clock
        self.openers = {"band": open_band, "car": open_car}
        self.sim_openers = {"band": sim_band, "car": sim_car}
        self.simulated = set()
        self.units = {}
        self.opening = {}
        self.labels = {"band": "Не подключён", "car": "Не подключена"}
        self.lock = asyncio.Lock()
        self.closed = False
        self.settings = None
        self.gate = None
        self.owner = None
        self.lease_at = float("-inf")
        self.arm_at = float("inf")
        self.needs_heartbeat = False
        self.stop_epoch = 0
        self.note = "Подключите устройства и настройте пороги."
        self.sent = Direction.STOP
        self.sent_at = float("-inf")
        self.power = None
        self.last_frame = self.last_good = float("-inf")
        self.history = deque(maxlen=750)
        self.calibration = None
        self.calibration_note = "Подключите HeadBand или эмулятор, затем начните замер."
        self.suggestion = None

    def _value(self, name):
        pair = self.units.get(name)
        return pair[0] if pair is not None else None

    def _reset_band(self):
        self.power = None
        self.last_frame = self.last_good = float("-inf")
        self.history.clear()
        self.calibration = None
        self.suggestion = None
        self.settings = None
        self.calibration_note = "Начните замер после проверки прилегания датчиков."

    async def connect_band(self, serial, simulate=False):
        return await self._connect("band", serial.strip() or None, simulate)

    async def connect_car(self, name, simulate=False):
        name = name.strip()
        if not name and not simulate:
            raise ControlError("Введите точное Bluetooth-имя машинки.")
        return await self._connect("car", name, simulate)

    async def _connect(self, kind, target, simulate):
        if self.closed or self.owner or kind in self.opening or kind in self.units:
            raise ControlError("Остановите заезд и отключите устройство перед повторным подключением.")
        opener = (self.sim_openers if simulate else self.openers)[kind]
        if opener is None:
            raise ControlError("Этот режим недоступен. Для реального оборудования запустите без --simulate.")
        self.opening[kind] = asyncio.current_task()
        self.labels[kind] = "Подключение…"
        try:
            manager = opener(target)
            device = await manager.__aenter__()
            self.units[kind] = device, manager
            if simulate:
                self.simulated.add(kind)
            if kind == "band":
                self._reset_band()
            self.labels[kind] = ("Эмулятор HeadBand" if kind == "band" else "Эмулятор машинки") if simulate else (
                f"Подключено: {device.serial if kind == 'band' else target}")
            return self.labels[kind]
        except asyncio.CancelledError:
            self.labels[kind] = "Подключение отменено"
            raise
        except Exception as error:
            self.labels[kind] = f"Не подключено: {error}"
            raise ControlError(self.labels[kind]) from error
        finally:
            self.opening.pop(kind, None)

    async def _drop(self, kind, label):
        pair = self.units.pop(kind, None)
        self.simulated.discard(kind)
        self.labels[kind] = label
        if kind == "band":
            self._reset_band()
            self.calibration_note = "Подключите HeadBand или эмулятор, затем начните замер."
        if pair is not None:
            try:
                await pair[1].__aexit__(None, None, None)
            except Exception:
                LOG.exception("Failed to close %s", kind)

    async def disconnect(self, kind):
        if kind in self.opening:
            raise ControlError("Дождитесь завершения подключения.")
        self.stop_epoch += 1
        async with self.lock:
            await self._stop("Движение запрещено: устройство отключено.")
            await self._drop(kind, "Отключено")
        device = "HeadBand" if kind == "band" else "Машинка"
        return f"{device}: отключено."

    async def configure(self, reverse_below, forward_above, speed):
        async with self.lock:
            if self.owner is not None:
                raise ControlError("Сначала нажмите «Стоп», затем меняйте пороги.")
            self.settings = Settings(reverse_below, forward_above, speed)
        return "Пороги и скорость применены. Моторы не запущены."

    async def start_calibration(self):
        async with self.lock:
            if self.owner is not None:
                raise ControlError("Остановите заезд перед калибровкой.")
            band = self._value("band")
            if band is None:
                raise ControlError("Подключите HeadBand или его эмулятор.")
            if self.calibration is not None:
                raise ControlError("Калибровка уже идёт.")
            self._require_fresh()
            durations = {"settle": 0.5, "record": 2.0} if "band" in self.simulated else {}
            self.calibration = Calibration(self.clock(), **durations)
            self.suggestion = None
            self.calibration_note = ""
        return "Калибровка запущена. Следуйте подсказкам; команд движения не будет."

    async def cancel_calibration(self):
        async with self.lock:
            if self.calibration is not None:
                self.calibration = None
                self.calibration_note = "Калибровка отменена."
        return self.calibration_note

    async def suggested_values(self):
        if self.suggestion is None:
            raise ControlError("Нет рассчитанных порогов. Сначала завершите калибровку.")
        return self.suggestion[:2]

    async def arm(self, session):
        epoch = self.stop_epoch
        asked_at = self.clock()
        async with self.lock:
            if self.closed or not session or self.owner is not None or epoch != self.stop_epoch:
                raise ControlError("Не удалось разрешить движение. Используйте одну открытую вкладку.")
            car = self._value("car")
            if self._value("band") is None or car is None or not car.connected:
                raise ControlError("Подключите HeadBand и машинку.")
            if self.calibration is not None:
                raise ControlError("Дождитесь завершения калибровки.")
            if "band" in self.simulated and "car" not in self.simulated:
                raise ControlError("Синтетический сигнал может управлять только эмулятором машинки.")
            if self.settings is None:
                raise ControlError("Сначала примените два порога и скорость.")
            self._require_fresh()
            try:
                await car.arm()
                await car.send("S")
            except (Exception, asyncio.CancelledError):
                await self._drop("car", "Отключена: разрешение не подтверждено. Подключитесь заново.")
                raise
            if epoch != self.stop_epoch or self.closed:
                raise ControlError("Разрешение движения отменено.")
            self._require_fresh()
            if self.clock() - asked_at >= UI_TIMEOUT:
                raise ControlError("Подтверждение заняло слишком много времени. Разрешите заезд заново.")
            self.owner = session
            self.lease_at, self.arm_at = asked_at, self.clock()
            self.needs_heartbeat = True
            self.gate = RaceGate(self.settings)
            self.note = "Управление по альфа-ритму. Для остановки нажмите «Стоп»."
        return "Заезд разрешён. Стоп — красная кнопка."

    def _require_fresh(self):
        if self.power is None or self.clock() - self.last_good >= PSD_TIMEOUT:
            raise ControlError("Нет свежей мощности альфа-ритма. Проверьте HeadBand.")

    async def stop(self):
        self.stop_epoch += 1
        async with self.lock:
            await self._stop("Стоп. Для возобновления разрешите заезд заново.", force=True)
        return self.note

    async def _stop(self, note, *, force=False):
        was_armed = self.owner is not None
        self.owner = self.gate = None
        self.needs_heartbeat = False
        self.note = note
        car = self._value("car")
        if car is not None and car.connected and (force or was_armed or self.sent is not Direction.STOP):
            try:
                await car.send("S")
            except Exception:
                LOG.exception("Could not send STOP")
                self.note += " Команда не подтверждена: выключите питание машинки."
                await self._drop("car", "Отключена после ошибки связи")
        self.sent = Direction.STOP

    def _record(self, frame, now):
        if frame is None or frame.at <= self.last_frame or not 0 <= now - frame.at < PSD_TIMEOUT:
            return False
        self.last_frame = frame.at
        value = frame.power * 1e12 if frame.power is not None else None
        self.power = value if value is not None and isfinite(value) and value > 0 else None
        if self.power is not None:
            self.last_good = frame.at
        self.history.append((frame.at, self.power))
        return True

    async def tick(self):
        async with self.lock:
            now = self.clock()
            car = self._value("car")
            if car is not None and not car.connected:
                await self._stop("Связь с машинкой потеряна. При необходимости выключите питание.")
                await self._drop("car", "Bluetooth-связь потеряна")
                car = None
            band = self._value("band")
            frame = None
            if band is not None:
                try:
                    if "band" in self.simulated:
                        band.set_calibration_phase(self.calibration.phase(now) if self.calibration else None)
                    frame = band.poll()
                except Exception as error:
                    await self._stop("Потерян HeadBand. Движение запрещено.")
                    await self._drop("band", f"Сбой HeadBand: {error}")
            now = self.clock()
            if self.owner is not None:
                if now - self.last_good >= PSD_TIMEOUT:
                    await self._stop("Нет свежей ЭЭГ. Движение запрещено.")
                elif now - self.lease_at >= UI_TIMEOUT:
                    await self._stop("Потеряна связь с вкладкой. Движение запрещено.")
            recorded = self._record(frame, now)
            if self.calibration is not None:
                if recorded and frame is not None:
                    self.calibration.record(frame.at, self.power)
                if self.calibration.phase(now) is None:
                    try:
                        self.suggestion = self.calibration.suggest()
                        lo, hi, open_median, closed_median = self.suggestion
                        self.calibration_note = (f"Открытые глаза: {open_median:.3g}; закрытые: {closed_median:.3g} мкВ² (медианы). "
                                                 f"Предложение: назад < {lo:.3g}, вперёд > {hi:.3g} мкВ².")
                    except ValueError as error:
                        self.calibration_note = str(error)
                    self.calibration = None
            if self.owner is None or self.needs_heartbeat or car is None or self.gate is None:
                return
            if recorded and frame is not None and frame.at > self.arm_at:
                direction = self.gate.update(self.power, now)
            else:
                direction = self.gate.direction
            now = self.clock()
            if direction != self.sent or (direction is not Direction.STOP and now - self.sent_at >= REFRESH_MOVE):
                try:
                    await car.send(direction.command(self.gate.settings.speed))
                except Exception:
                    LOG.exception("Could not send motor command")
                    await self._stop("Ошибка передачи. Движение запрещено.", force=True)
                    if self._value("car") is not None:
                        await self._drop("car", "Отключена после ошибки связи")
                else:
                    confirmed = self.clock()
                    if direction is Direction.STOP and self.sent is not Direction.STOP:
                        self.gate.acknowledge_stop(confirmed)
                    self.sent, self.sent_at = direction, confirmed

    async def snapshot(self, session):
        now = self.clock()
        if self.owner is not None and self.owner == session and now - self.lease_at < UI_TIMEOUT:
            self.lease_at = now
            self.needs_heartbeat = False
        band = self._value("band")
        contact = getattr(band, "contact", None)
        age, readings = (max(0.0, now - contact[0]), list(contact[1])) if contact else (None, [])
        power = self.power if now - self.last_good < PSD_TIMEOUT else None
        return {
            **self.labels, "note": self.note, "armed": self.owner is not None and not self.needs_heartbeat,
            "direction": self.sent, "power": power, "contact": readings, "contact_age": age,
            "settings": self.settings, "history": [(at - now, value) for at, value in self.history
                                                   if now - at <= HISTORY_SECONDS],
            "preview": self.settings.choose(power) if self.settings else None,
            "calibration": self.calibration.status(now) if self.calibration else self.calibration_note,
            "sim_band": "band" in self.simulated,
        }

    async def run(self):
        while not self.closed:
            await self.tick()
            await asyncio.sleep(POLL_INTERVAL)

    async def close(self):
        self.closed = True
        self.stop_epoch += 1
        opening = list(self.opening.values())
        for task in opening:
            task.cancel()
        if opening:
            await asyncio.gather(*opening, return_exceptions=True)
        async with self.lock:
            await self._stop("Панель закрыта.", force=True)
            await self._drop("car", "Отключена")
            await self._drop("band", "Отключён")
