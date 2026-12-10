import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from neuro_race.hardware import ControlError, PsdClock, arm_command, car_connection, read_psd


class HardwareTests(unittest.IsolatedAsyncioTestCase):
    async def test_sends_stop_before_and_after_driving_even_on_exception(self):
        device = SimpleNamespace(address='1', name='red')
        advert = SimpleNamespace(local_name='red')
        client = SimpleNamespace(is_connected=True, connect=AsyncMock(), disconnect=AsyncMock(),
                                 write_gatt_char=AsyncMock(),
                                 read_gatt_char=AsyncMock(side_effect=[b'R1:0202020202020202', b'OK R1']))
        with patch('bleak.BleakScanner.discover', new=AsyncMock(return_value={'1': (device, advert)})), \
             patch('bleak.BleakClient', return_value=client), redirect_stdout(io.StringIO()), \
             self.assertRaisesRegex(ControlError, 'pilot'):
            async with car_connection('red', b'\x11' * 16) as car:
                await car.arm()
                await car.send('F,45')
                raise ControlError('pilot')
        self.assertEqual([x.args[1] for x in client.write_gatt_char.await_args_list],
                         [b'S', arm_command(b'\x11' * 16, b'\x02' * 8), b'F,45', b'S'])
        self.assertTrue(all(x.kwargs['response'] for x in client.write_gatt_char.await_args_list))
        client.disconnect.assert_awaited_once()

    async def test_refuses_two_cars_with_the_same_name(self):
        adverts = {str(i): (SimpleNamespace(name='red'), SimpleNamespace(local_name='red'))
                   for i in range(2)}
        with patch('bleak.BleakScanner.discover', new=AsyncMock(return_value=adverts)), \
             patch('bleak.BleakClient') as client, redirect_stdout(io.StringIO()), \
             self.assertRaisesRegex(ControlError, 'несколько'):
            async with car_connection('red', b'\x11' * 16):
                self.fail('Duplicate names must never connect')
        client.assert_not_called()

    async def test_does_not_arm_legacy_firmware(self):
        device = SimpleNamespace(name='red', local_name='red')
        client = SimpleNamespace(is_connected=True, connect=AsyncMock(), disconnect=AsyncMock(),
                                 write_gatt_char=AsyncMock(), read_gatt_char=AsyncMock(return_value=b'ACK\n'))
        with patch('bleak.BleakScanner.discover', new=AsyncMock(return_value={'1': (device, device)})), \
             patch('bleak.BleakClient', return_value=client), redirect_stdout(io.StringIO()), \
             self.assertRaisesRegex(ControlError, 'прошивк'):
            async with car_connection('red', b'\x11' * 16):
                self.fail('Legacy firmware must not reach arming')
        self.assertEqual([x.args[1] for x in client.write_gatt_char.await_args_list], [b'S'])

    def test_psd_clock_keeps_queued_packets_old_and_discards_duplicates(self):
        clock = PsdClock()
        self.assertAlmostEqual(clock.stamp(10_000, 20.0), 20.0)
        self.assertIsNone(clock.stamp(10_000, 21.0))
        self.assertAlmostEqual(clock.stamp(10_500, 24.0), 20.5)

    def test_reads_capsule_psd_in_channel_order(self):
        psd = SimpleNamespace(get_frequencies_count=lambda: 3, get_channels_count=lambda: 2,
                              get_frequency=[8, 10, 13].__getitem__,
                              get_psd=lambda i, j: [[2, 2, 2], [4, 4, 4]][i][j])
        self.assertEqual(read_psd(psd), 15)
