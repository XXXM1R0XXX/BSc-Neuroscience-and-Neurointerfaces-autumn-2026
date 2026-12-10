import unittest

import numpy as np

from neuro_race.alpha import AlphaGate, Frame, alpha_power, calibrate


class AlphaTests(unittest.TestCase):
    def test_integrates_alpha_and_averages_channels(self):
        freqs = np.arange(1, 21)
        spectra = np.full((2, len(freqs)), 99.0)
        spectra[:, (freqs >= 8) & (freqs <= 13)] = [[2], [4]]
        self.assertAlmostEqual(alpha_power(freqs, spectra), 15)

    def test_invalid_spectra_are_not_a_command(self):
        for freqs, values in [([8, 8, 13], [[1, 2, 1]]), ([8, 13], [[1, np.nan]]),
                              ([8, 13], [[1, -1]]), ([8, 13], []), ([9, 12], [[1, 1]])]:
            with self.subTest(freqs=freqs, values=values):
                self.assertIsNone(alpha_power(freqs, values))

    def test_still_and_active_calibration_must_separate(self):
        with self.assertRaisesRegex(ValueError, 'различ'):
            calibrate([1] * 6, [1.01] * 6)
        with self.assertRaisesRegex(ValueError, 'мало'):
            calibrate([1] * 2, [3] * 6)
        thresholds = calibrate([1, 1, 1.1, 1, 1, 10], [.5, 3, 3, 3, 3, 3])
        self.assertTrue(1.1 < thresholds.off < thresholds.on < 3)

    def test_requires_two_new_high_packets_and_keeps_state_in_deadband(self):
        gate = AlphaGate(calibrate([1] * 6, [3] * 6), stale=2)
        self.assertFalse(gate.update(Frame(0.1, 3), 0.1))
        self.assertFalse(gate.update(None, 0.2))
        self.assertTrue(gate.update(Frame(0.4, 3), 0.4))
        self.assertTrue(gate.update(Frame(0.6, 2), 0.6))
        self.assertFalse(gate.update(Frame(0.8, 1), 0.8))

    def test_stale_data_stops_and_does_not_count_prior_high_packet(self):
        gate = AlphaGate(calibrate([1] * 6, [3] * 6), stale=2)
        gate.update(Frame(0.1, 3), 0.1)
        self.assertTrue(gate.update(Frame(0.3, 3), 0.3))
        self.assertFalse(gate.update(None, 2.4))
        self.assertFalse(gate.update(Frame(2.5, 3), 2.5))
        self.assertTrue(gate.update(Frame(2.7, 3), 2.7))
        self.assertFalse(gate.update(Frame(2.8, None), 2.8))

    def test_old_or_repeated_packet_cannot_enable_drive(self):
        gate = AlphaGate(calibrate([1] * 6, [3] * 6), stale=2)
        self.assertFalse(gate.update(Frame(0, 3), 3))
        self.assertFalse(gate.update(Frame(3.1, 3), 3.1))
        self.assertFalse(gate.update(Frame(3.1, 3), 3.2))
        self.assertTrue(gate.update(Frame(3.4, 3), 3.4))
        self.assertFalse(gate.update(Frame(3.5, float('nan')), 3.5))
