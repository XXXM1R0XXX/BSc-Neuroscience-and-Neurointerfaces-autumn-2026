import asyncio
import io
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from time import monotonic
from unittest.mock import patch

from neuro_race.alpha import Frame, Thresholds
from neuro_race.app import ControlError, drive, parse_args, wait_for_arm, wait_for_low_alpha


class DriveTests(unittest.IsolatedAsyncioTestCase):
    @unittest.skipUnless(os.name == 'posix', 'PTY available on Unix')
    async def test_confirmation_drops_queued_enter(self):
        import pty

        class Source:
            def poll(self):
                return Frame(monotonic(), 1)

        master, slave = pty.openpty()
        try:
            with os.fdopen(slave) as stdin, patch('sys.stdin', stdin), redirect_stdout(io.StringIO()):
                os.write(master, b'\n')
                arm = asyncio.create_task(wait_for_arm(Source(), Thresholds(1.5, 2.5)))
                try:
                    await asyncio.sleep(0.12)
                    self.assertFalse(arm.done())
                    os.write(master, b'\n')
                    await asyncio.wait_for(arm, 1)
                finally:
                    if not arm.done():
                        arm.cancel()
                        await asyncio.gather(arm, return_exceptions=True)
        finally:
            os.close(master)

    async def test_arming_requires_fresh_below_threshold_packet(self):
        now = 5.0
        ticks = iter([Frame(4.9, 1), Frame(5.05, 3), Frame(5.1, 1)])

        class Source:
            def poll(self):
                return next(ticks)

        async def pause(seconds):
            nonlocal now
            now = round(now + seconds, 2)

        with redirect_stdout(io.StringIO()):
            await wait_for_low_alpha(Source(), 1.5, clock=lambda: now, pause=pause)
        self.assertEqual(now, 5.1)

    async def test_late_fresh_packet_cannot_revive_expired_session(self):
        now = 0.0
        ticks = iter([Frame(0.0, 3), Frame(0.05, 3), Frame(3.0, 3)])
        commands = []

        class Source:
            def poll(self):
                nonlocal now
                frame = next(ticks)
                now = frame.at
                return frame

        class Car:
            async def send(self, command):
                commands.append(command)

        async def pause(_seconds):
            pass

        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ControlError, 'PSD'):
            await drive(Source(), Car(), Thresholds(1.5, 2.5), 45, clock=lambda: now, pause=pause)
        self.assertEqual(commands, ['S', 'F,45', 'S'])

    async def test_forward_refresh_stop_and_dropout(self):
        now = 0.0
        frames = {0: 3, 10: 3, 65: 1}
        commands = []

        class Source:
            def poll(self):
                tick = round(now * 100)
                if tick in frames:
                    return Frame(now, frames.pop(tick))
                return None

        class Car:
            async def send(self, command):
                commands.append((round(now, 2), command))

        async def pause(seconds):
            nonlocal now
            now = round(now + seconds, 2)

        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ControlError, 'PSD'):
            await drive(Source(), Car(), Thresholds(1.5, 2.5), 45, stale=0.8,
                        clock=lambda: now, pause=pause)
        self.assertEqual(commands[:2], [(0, 'S'), (0.1, 'F,45')])
        self.assertGreaterEqual(sum(c == 'F,45' for _, c in commands), 2)
        self.assertEqual(commands[-1], (0.65, 'S'))

    async def test_eeg_error_attempts_stop_after_forward(self):
        ticks = iter([Frame(0.0, 3), Frame(0.05, 3)])
        commands = []
        now = 0.0

        class Source:
            def poll(self):
                try:
                    return next(ticks)
                except StopIteration:
                    raise ControlError('lost HeadBand') from None

        class Car:
            async def send(self, command):
                commands.append(command)

        async def pause(seconds):
            nonlocal now
            now += seconds

        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ControlError, 'lost HeadBand'):
            await drive(Source(), Car(), Thresholds(1.5, 2.5), 45,
                        clock=lambda: now, pause=pause)
        self.assertEqual(commands, ['S', 'F,45', 'S'])


class CliTests(unittest.TestCase):
    def test_requires_an_explicit_car_when_driving(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(['--drive'])

    def test_rejects_simulation_with_motors_and_out_of_range_speed(self):
        for args in (['--simulate', '--drive', '--car', 'x'], ['--speed', '101']):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(args)

    def test_simulation_runs_from_cli_without_hardware(self):
        result = subprocess.run([sys.executable, '-m', 'neuro_race', '--simulate'],
                                capture_output=True, text=True, timeout=15, check=True)
        self.assertIn('Калибровка', result.stdout)
        self.assertIn('F,45', result.stdout)
        self.assertTrue(result.stdout.rstrip().endswith('S'))
