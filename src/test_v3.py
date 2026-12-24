import unittest
import numpy as np
from v3 import RATE, DELAY, HOP, simulate, predict, update_frequency


class V3Tests(unittest.TestCase):
    def test_silence(self):
        start = 7*RATE
        self.assertFalse(simulate(np.zeros(start+HOP),start).any())

    def test_cutoff_and_delay(self):
        start = 7*RATE
        signal = np.sin(2*np.pi*127.4*np.arange(start+HOP)/RATE)
        before = simulate(signal,start)
        self.assertLess(np.std(signal[start:]-before[2]),.02)
        signal[start-DELAY:] = np.random.default_rng(42).normal(size=DELAY+HOP)
        np.testing.assert_array_equal(before,simulate(signal,start))

    def test_harmonic_extension(self):
        start = 7*RATE
        phase = 2*np.pi*75*np.arange(start+HOP)/RATE
        signal = np.sin(phase)+.35*np.cos(5*phase)
        output = simulate(signal,start)
        self.assertLess(np.linalg.norm(output[1]-signal[start:]),
                        np.linalg.norm(output[0]-signal[start:]))

    def test_context_required(self):
        with self.assertRaises(ValueError):
            predict(np.zeros(RATE),0)

    def test_kalman_update(self):
        mean, variance = update_frequency((75,.01),75.1)
        self.assertTrue(75 < mean < 75.1)
        self.assertTrue(0 < variance < .01)
