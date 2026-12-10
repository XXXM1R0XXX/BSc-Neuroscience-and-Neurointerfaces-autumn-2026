"""Local Gradio control panel and simulation for the shuttle race."""

import argparse
import asyncio
import logging
import signal
from contextlib import asynccontextmanager, suppress
from html import escape
from math import isfinite
from pathlib import Path
from time import monotonic
from typing import Literal, TypedDict

import gradio as gr
import pandas as pd

from .alpha import Frame, alpha_power
from .hardware import CapsuleSource, ControlError, car_connection
from .race import Direction
from .runtime import Runtime

LOG = logging.getLogger(__name__)
LABELS = {Direction.FORWARD: "Вперёд", Direction.REVERSE: "Назад", Direction.STOP: "Стоп", None: "—"}
PLOT_COLORS = {"Альфа": "#1666db", "Порог назад": "#bc4a20", "Порог вперёд": "#077857"}


class EventOptions(TypedDict):
    queue: bool
    api_visibility: Literal["private"]
    show_progress: Literal["hidden"]


def plot_rows(history, settings):
    if not history:
        return None
    rows = [(at, power, "Альфа") for at, power in history]
    low, high = (settings.reverse_below, settings.forward_above) if settings else (None, None)
    for label, power in (("Порог назад", low), ("Порог вперёд", high)):
        rows.extend([(-30, power, label), (0, power, label)])
    return pd.DataFrame(rows, columns=["Время", "Амплитуда", "Линия"])


def render_status(data):
    if data["armed"]:
        mode = "**Заезд разрешён.** Команда машинке: " + LABELS[data["direction"]]
    else:
        mode = "**Моторы не разрешены.** По текущей альфе: " + LABELS[data["preview"]]
    mode += "\n\n" + data["note"]
    power = f'{data["power"]:.3g} мкВ²' if data["power"] is not None else "Нет свежих данных"
    contact = [[name, f"{value:.1f}" if value is not None else "—"] for name, value in data["contact"]]
    age = data["contact_age"]
    if age is None:
        quality = "Нет данных о прилегании от HeadBand."
    else:
        quality = f"Последнее измерение: {age:.0f} с назад."
        if age >= 10:
            quality += " Данные не свежие; поправьте посадку и переподключите HeadBand для новой проверки."
    settings = data["settings"]
    summary = (f"Назад < {settings.reverse_below:g} · вперёд > {settings.forward_above:g} мкВ² · ШИМ {settings.speed}%"
               if settings else "Пороги ещё не применены")
    return (data["band"], data["car"], mode, power, plot_rows(data["history"], settings), contact, quality, summary)


def contact_cards(readings, age, cutoff):
    if not readings or age is None:
        return "<p>Сопротивление ещё не получено.</p>"
    limit = cutoff if cutoff is not None and isfinite(cutoff) and cutoff > 0 else None
    badges = []
    for channel, value in readings:
        if value is None or age >= 10:
            color, status = "#64748b", "Нет значения" if value is None else "Устарело"
        elif limit is None:
            color, status = "#2563eb", "Есть измерение"
        elif value < limit:
            color, status = "#16803e", "Ниже ориентира"
        else:
            color, status = "#be4d17", "Проверьте посадку"
        resistance = "—" if value is None else f"{value:.1f} кОм"
        badges.append(f'<div style="border:1px solid {color};border-radius:8px;padding:8px 11px">'
                      f'<b><span style="color:{color}">●</span> {escape(channel)}</b>'
                      f'<br>{resistance}<br><small>{status}</small></div>')
    return '<div style="display:flex;flex-wrap:wrap;gap:8px">' + ''.join(badges) + '</div>'


def build_panel(runtime, loop, simulation, simulation_only=False):
    async def dispatch(method, *args):
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(method(*args), loop))

    async def action(method, *args):
        try:
            return await dispatch(method, *args)
        except (ControlError, ValueError) as error:
            return f"Ошибка: {error}"
        except Exception:
            LOG.exception("Panel action failed")
            return "Ошибка операции. Подробности в терминале; проверьте состояние устройств."

    async def connect_band(serial):
        return await action(runtime.connect_band, serial or "")

    async def connect_car(name):
        return await action(runtime.connect_car, name or "")

    async def emulate_band():
        return await action(runtime.connect_band, "", True)

    async def emulate_car():
        return await action(runtime.connect_car, "", True)

    async def disconnect_band():
        return await action(runtime.disconnect, "band")

    async def disconnect_car():
        return await action(runtime.disconnect, "car")

    async def configure(low, high, speed):
        return await action(runtime.configure, low, high, speed)

    async def arm(request: gr.Request):
        return await action(runtime.arm, request.session_hash if request else None)

    async def stop():
        return await action(runtime.stop)

    async def start_calibration():
        return await action(runtime.start_calibration)

    async def cancel_calibration():
        return await action(runtime.cancel_calibration)

    async def fill_thresholds():
        try:
            low, high = await dispatch(runtime.suggested_values)
            return low, high, "Рекомендации подставлены. Проверьте числа и нажмите «Применить пороги»."
        except ControlError as error:
            return gr.skip(), gr.skip(), f"Ошибка: {error}"

    async def refresh(cutoff, request: gr.Request):
        data = await dispatch(runtime.snapshot, request.session_hash if request else None)
        band, car, state, power, plot, _contact, age, applied = render_status(data)
        cards = contact_cards(data['contact'], data['contact_age'], cutoff)
        return band, car, state, power, plot, age, applied, data['calibration'], cards

    async def simulate_power(value):
        return await action(simulation.set_power, value)

    event: EventOptions = {"queue": False, "api_visibility": "private", "show_progress": "hidden"}
    with gr.Blocks(title="Нейрогонка — челнок", analytics_enabled=False) as panel:
        gr.Markdown("# Нейрогонка · челночный заезд")
        if simulation_only:
            gr.Markdown("**Только эмуляция.** Bluetooth и реальные моторы не используются.")
        else:
            gr.Markdown("Сначала проверьте управление с поднятыми колёсами. На трассе нужен наблюдатель у выключателя питания.")
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Neiry HeadBand")
                serial = gr.Textbox(label="Серийный номер (если повязок несколько)", visible=not simulation_only)
                with gr.Row():
                    band_connect = gr.Button("Подключить HeadBand", visible=not simulation_only)
                    band_emulate = gr.Button("Эмулятор HeadBand")
                    band_disconnect = gr.Button("Отключить HeadBand")
                band_status = gr.Textbox(value="Не подключён", label="Состояние HeadBand", interactive=False)
            with gr.Column():
                gr.Markdown("### Машинка · ESP32")
                car_name = gr.Textbox(value="neuro_car_red", label="Точное Bluetooth-имя", visible=not simulation_only)
                with gr.Row():
                    car_connect = gr.Button("Подключить машинку", visible=not simulation_only)
                    car_emulate = gr.Button("Эмулятор машинки")
                    car_disconnect = gr.Button("Отключить машинку")
                car_status = gr.Textbox(value="Не подключена", label="Состояние машинки", interactive=False)
                gr.Markdown("Можно оставить машинку отключённой: график, пороги и предпросмотр работают без неё.")

        with gr.Row():
            with gr.Column(scale=3):
                current = gr.Textbox(value="Нет свежих данных", label="Альфа 8–13 Гц", interactive=False)
                plot = gr.LinePlot(x="Время", y="Амплитуда", color="Линия", color_map=PLOT_COLORS,
                                   colors_in_legend=list(PLOT_COLORS),
                                   x_title="Секунд до текущего момента", y_title="Мощность, мкВ²",
                                   x_lim=[-30, 0], title="Альфа-ритм и активные пороги", height=305)
            with gr.Column(scale=2):
                gr.Markdown("### Прилегание электродов\nСравнивайте сопротивление после поправки повязки. Ориентир ниже задаётся вами; это не шкала приложения Neiry.")
                limit = gr.Number(label="Ориентир контакта, кОм (необязательно)", minimum=0)
                age = gr.Markdown("Нет данных о прилегании от HeadBand.")
                cards = gr.HTML()
                gr.Markdown("### Калибровка пилота\nПроверьте прилегание и начните замер. Сначала глаза открыты, затем закрыты. Моторы заблокированы во время замера.")
                calibration_status = gr.Markdown("Подключите HeadBand или эмулятор, затем начните замер.")
                with gr.Row():
                    calibrate = gr.Button("Начать калибровку")
                    cancel_calibration_button = gr.Button("Отменить калибровку")
                suggested = gr.Button("Подставить предложенные пороги")

        gr.Markdown("### Пороги и заезд\nНиже нижнего порога — **назад**, выше верхнего — **вперёд**, между ними и на границах — **стоп**.")
        with gr.Row():
            reverse = gr.Number(8 if simulation_only else None, label="Назад ниже, мкВ²", minimum=0)
            forward = gr.Number(20 if simulation_only else None, label="Вперёд выше, мкВ²", minimum=0)
            speed = gr.Slider(1, 100, value=45, step=1, label="Скорость, % ШИМ")
        applied = gr.Textbox(value="Пороги ещё не применены", label="Активные настройки", interactive=False)
        state = gr.Markdown("**Моторы не разрешены.**")
        with gr.Row():
            apply = gr.Button("Применить пороги")
            start = gr.Button("Разрешить заезд", variant="primary")
            halt = gr.Button("Стоп", variant="stop")
        result = gr.Textbox(label="Последнее действие", interactive=False)
        simulated_power = gr.Slider(1, 45, value=14, step=1, label="Синтетическая альфа, мкВ² (только для эмулятора HeadBand)")

        simulated_power.release(simulate_power, simulated_power, result, api_name="simulate_power", **event)
        band_connect.click(connect_band, serial, result, api_name="connect_band", **event)
        band_emulate.click(emulate_band, None, result, api_name="emulate_band", **event)
        band_disconnect.click(disconnect_band, None, result, api_name="disconnect_band", **event)
        car_connect.click(connect_car, car_name, result, api_name="connect_car", **event)
        car_emulate.click(emulate_car, None, result, api_name="emulate_car", **event)
        car_disconnect.click(disconnect_car, None, result, api_name="disconnect_car", **event)
        calibrate.click(start_calibration, None, result, api_name="calibrate", **event)
        cancel_calibration_button.click(cancel_calibration, None, result, api_name="cancel_calibration", **event)
        suggested.click(fill_thresholds, None, [reverse, forward, result], api_name="suggested_thresholds", **event)
        apply.click(configure, [reverse, forward, speed], result, api_name="configure", **event)
        start.click(arm, None, result, api_name="arm", **event)
        halt.click(stop, None, result, api_name="stop", **event)
        outputs = [band_status, car_status, state, current, plot, age, applied, calibration_status, cards]

        panel.load(refresh, limit, outputs, api_name="initial_status", **event)
        gr.Timer(0.5).tick(refresh, limit, outputs, api_name="telemetry", **event)
    return panel


class Simulator:
    def __init__(self):
        self.target = 14.0

    async def set_power(self, value):
        self.target = value
        return f"Синтетическая альфа: {value:g} мкВ²."

    @asynccontextmanager
    async def open_band(self, _serial):
        simulator = self

        class Band:
            serial = "симуляция"
            next_frame = 0.0
            contact = None
            phase = None

            def set_calibration_phase(self, phase):
                self.phase = phase

            def poll(self):
                now = monotonic()
                if now < self.next_frame:
                    return None
                self.next_frame = now + 0.15
                self.contact = (now, (("Демо T3", 17.0), ("Демо O1", 22.0), ("Демо O2", 19.0), ("Демо T4", 25.0)))
                target = simulator.target if self.phase is None else (5.0, 30.0)[self.phase]
                density = target * 1e-12 / 5
                power = alpha_power([7, 8, 10, 13, 14], [[0, density, density, density, 0]])
                return Frame(now, power)

        yield Band()

    @asynccontextmanager
    async def open_car(self, _name):
        class Car:
            connected = True

            async def arm(self):
                pass

            async def send(self, command):
                LOG.debug("Simulation command: %s", command)

        yield Car()


def open_real_car(name):
    try:
        key = bytes.fromhex(Path("race.key").read_text().strip())
        if len(key) != 16:
            raise ValueError
    except (OSError, ValueError) as error:
        raise ControlError("Нужен файл race.key: см. инструкцию README.") from error
    return car_connection(name, key)


async def serve(port, simulated, open_browser):
    loop = asyncio.get_running_loop()
    simulation = Simulator()
    runtime = Runtime(None if simulated else CapsuleSource.open, None if simulated else open_real_car,
                      sim_band=simulation.open_band, sim_car=simulation.open_car)
    panel = build_panel(runtime, loop, simulation, simulated)
    task = asyncio.current_task()
    assert task is not None
    signal_installed = False
    with suppress(NotImplementedError):
        loop.add_signal_handler(signal.SIGTERM, task.cancel)
        signal_installed = True
    try:
        panel.launch(server_name="127.0.0.1", server_port=port, share=False, prevent_thread_lock=True, inbrowser=open_browser,
                     footer_links=[], run_history=False, enable_monitoring=False)
        await runtime.run()
    finally:
        try:
            await runtime.close()
        finally:
            panel.close()
            if signal_installed:
                loop.remove_signal_handler(signal.SIGTERM)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Локальная панель Gradio для нейрогонки")
    parser.add_argument("--simulate", action="store_true", help="синтетический HeadBand и машинка без Bluetooth")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true", help="не открывать вкладку автоматически")
    args = parser.parse_args(argv)
    if not 1024 <= args.port <= 65535:
        parser.error("--port должен быть от 1024 до 65535")
    try:
        asyncio.run(serve(args.port, args.simulate, not args.no_browser))
    except (KeyboardInterrupt, asyncio.CancelledError):
        return 0
    return 0
