import asyncio
import io
import os
import runpy
import sys
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from neuro_race.hardware import arm_command

FIRMWARE = Path(__file__).resolve().parents[1] / 'lesson_3/main_car.py'


class FirmwareTests(unittest.TestCase):
    def run_session(self, events):
        clock = 0
        actions = []
        connection = types.SimpleNamespace(up=True, device='test')
        connection.is_connected = lambda: connection.up

        class Motor:
            def __init__(self, left, _right):
                self.left = left == 4

            def stop(self):
                if self.left:
                    actions.append((clock, 'stop'))

            def forward(self, _duty):
                if self.left:
                    actions.append((clock, 'forward'))

        class Characteristic:
            def __init__(self, *_args, **_kwargs):
                pass

            def write(self, _data):
                pass

            async def written(self, timeout_ms=None):
                nonlocal clock
                self_timeout = timeout_ms or 0
                try:
                    event = next(incoming)
                except StopIteration:
                    raise AssertionError('Receive loop failed to use a bounded timeout') from None
                if event == 'timeout':
                    clock += self_timeout
                    if not self_timeout:
                        raise AssertionError('Read can block indefinitely')
                    raise TimeoutError
                if event == 'disconnect':
                    clock += self_timeout
                    connection.up = False
                    raise TimeoutError
                if event == 'arm':
                    event = arm_command(b'\x11' * 16, b'\x02' * 8)
                return connection, event

        incoming = iter(events)
        modules = {
            'aioble': types.SimpleNamespace(Service=lambda _: None, Characteristic=Characteristic,
                                            register_services=lambda _: None),
            'bluetooth': types.SimpleNamespace(UUID=lambda uuid: uuid),
            'MX1508': types.SimpleNamespace(MX1508=Motor),
            'time': types.SimpleNamespace(ticks_ms=lambda: clock, ticks_diff=lambda a, b: a - b,
                                          time=lambda: clock / 1000),
        }
        with patch.dict(sys.modules, modules), patch.object(asyncio, 'run', lambda c: c.close()):
            fw = runpy.run_path(str(FIRMWARE))
        actions.clear()
        with redirect_stdout(io.StringIO()), patch.object(os, 'urandom', return_value=b'\x02' * 8), \
             patch.dict(fw['handle_connection'].__globals__, {'ARM_KEY': b'\x11' * 16}):
            asyncio.run(fw['handle_connection'](connection))
        return actions

    def test_disconnect_stops_even_without_another_command(self):
        self.assertEqual(self.run_session(['arm', b'F,45', 'disconnect']),
                         [(0, 'stop'), (0, 'forward'), (100, 'stop')])

    def test_lost_heartbeats_stop_before_disconnect(self):
        actions = self.run_session(['arm', b'F,45'] + ['timeout'] * 17 + ['disconnect'])
        self.assertIn((1500, 'stop'), actions)
        self.assertEqual(actions[-1], (1800, 'stop'))

    def test_motion_requires_valid_session_proof(self):
        actions = self.run_session([b'F,45', b'A,1111111111111111', b'F,45', 'disconnect'])
        self.assertNotIn((0, 'forward'), actions)
