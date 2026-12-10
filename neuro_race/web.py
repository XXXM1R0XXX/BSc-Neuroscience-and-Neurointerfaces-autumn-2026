"""Local Gradio control panel and simulation for the shuttle race."""

import argparse
import asyncio
import logging
import signal
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from time import monotonic

import gradio as gr
import pandas as pd

from .alpha import Frame, alpha_power
from .hardware import CapsuleSource, ControlError, car_connection
from .race import Direction
from .runtime import Runtime

LOG = logging.getLogger(__name__)
LABELS = {Direction.FORWARD: "Вперёд", Direction.REVERSE: "Назад", Direction.STOP: "Стоп", None: "—"}
PLOT_COLORS = {"Альфа": "#1666db", "Порог назад": "#bc4a20", "Порог вперёд": "#077857"}


def plot_rows(history, settings):
    if not history:
        return None
    rows = [(at, power, "Альфа") for at, power in history]
    if settings is not None:
        for label, power in (("Порог назад", settings.reverse_below), ("Порог вперёд", settings.forward_above)):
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


def build_panel(runtime, loop, simulation=None):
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

    async def refresh(request: gr.Request):
        return render_status(await dispatch(runtime.snapshot, request.session_hash if request else None))

    async def simulate_power(value):
        assert simulation is not None
        return await action(simulation.set_power, value)

    simulated = simulation is not None
    event = {"queue": False, "api_visibility": "private", "show_progress": "hidden"}
    with gr.Blocks(title="Нейрогонка — челнок", analytics_enabled=False) as panel:
        gr.Markdown("# Нейрогонка · челночный заезд")
        if simulated:
            gr.Markdown("**Симуляция.** Bluetooth и реальные моторы не используются.")
        else:
            gr.Markdown("Сначала проверьте управление с поднятыми колёсами. На трассе нужен наблюдатель у выключателя питания.")
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Neiry HeadBand")
                serial = gr.Textbox(label="Серийный номер (если повязок несколько)")
                with gr.Row():
                    band_connect = gr.Button("Подключить HeadBand")
                    band_disconnect = gr.Button("Отключить HeadBand")
                band_status = gr.Textbox(value="Не подключён", label="Состояние HeadBand", interactive=False)
            with gr.Column():
                gr.Markdown("### Машинка · ESP32")
                car_name = gr.Textbox(value="neuro_car_red", label="Точное Bluetooth-имя")
                with gr.Row():
                    car_connect = gr.Button("Подключить машинку")
                    car_disconnect = gr.Button("Отключить машинку")
                car_status = gr.Textbox(value="Не подключена", label="Состояние машинки", interactive=False)

        gr.Markdown("### Пороги и заезд\nНиже нижнего порога — **назад**, выше верхнего — **вперёд**, между ними и на границах — **стоп**.")
        with gr.Row():
            reverse = gr.Number(8 if simulated else None, label="Назад ниже, мкВ²", minimum=0)
            forward = gr.Number(20 if simulated else None, label="Вперёд выше, мкВ²", minimum=0)
            speed = gr.Slider(1, 100, value=45, step=1, label="Скорость, % ШИМ")
        applied = gr.Textbox(value="Пороги ещё не применены", label="Активные настройки", interactive=False)
        state = gr.Markdown("**Моторы не разрешены.**")
        with gr.Row():
            apply = gr.Button("Применить пороги")
            start = gr.Button("Разрешить заезд", variant="primary")
            halt = gr.Button("Стоп", variant="stop")
        result = gr.Textbox(label="Последнее действие", interactive=False)
        if simulated:
            simulated_power = gr.Slider(1, 45, value=14, step=1, label="Синтетическая альфа, мкВ²")
            simulated_power.release(simulate_power, simulated_power, result, api_name="simulate_power", **event)
        with gr.Row():
            with gr.Column(scale=3):
                current = gr.Textbox(value="Нет свежих данных", label="Альфа 8–13 Гц", interactive=False)
                plot = gr.LinePlot(x="Время", y="Амплитуда", color="Линия", color_map=PLOT_COLORS,
                                   x_title="Секунд до текущего момента", y_title="Мощность, мкВ²",
                                   x_lim=[-30, 0], title="Альфа-ритм и активные пороги", height=305)
            with gr.Column(scale=2):
                gr.Markdown("### Прилегание электродов\nСопротивление ниже при лучшем контакте. «—» — нет пригодного значения.")
                age = gr.Markdown("Нет данных о прилегании от HeadBand.")
                resistances = gr.Dataframe(headers=["Электрод", "Сопротивление, кОм"], datatype="str",
                                           interactive=False, buttons=[])

        band_connect.click(connect_band, serial, result, api_name="connect_band", **event)
        band_disconnect.click(disconnect_band, None, result, api_name="disconnect_band", **event)
        car_connect.click(connect_car, car_name, result, api_name="connect_car", **event)
        car_disconnect.click(disconnect_car, None, result, api_name="disconnect_car", **event)
        apply.click(configure, [reverse, forward, speed], result, api_name="configure", **event)
        start.click(arm, None, result, api_name="arm", **event)
        halt.click(stop, None, result, api_name="stop", **event)
        outputs = [band_status, car_status, state, current, plot, resistances, age, applied]
        panel.load(refresh, None, outputs, api_name="initial_status", **event)
        gr.Timer(0.5).tick(refresh, None, outputs, api_name="telemetry", **event)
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

            def poll(self):
                now = monotonic()
                if now < self.next_frame:
                    return None
                self.next_frame = now + 0.15
                self.contact = (now, (("Демо L", 17.0), ("Демо R", 22.0)))
                density = simulator.target * 1e-12 / 5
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


async def serve(port, simulated):
    loop = asyncio.get_running_loop()
    simulation = Simulator() if simulated else None
    runtime = (Runtime(simulation.open_band, simulation.open_car) if simulation else
               Runtime(CapsuleSource.open, open_real_car))
    panel = build_panel(runtime, loop, simulation)
    task = asyncio.current_task()
    assert task is not None
    signal_installed = False
    with suppress(NotImplementedError):
        loop.add_signal_handler(signal.SIGTERM, task.cancel)
        signal_installed = True
    try:
        panel.launch(server_name="127.0.0.1", server_port=port, share=False, prevent_thread_lock=True,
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
    args = parser.parse_args(argv)
    if not 1024 <= args.port <= 65535:
        parser.error("--port должен быть от 1024 до 65535")
    try:
        asyncio.run(serve(args.port, args.simulate))
    except (KeyboardInterrupt, asyncio.CancelledError):
        return 0
    return 0
