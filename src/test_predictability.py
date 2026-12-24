import unittest
import numpy as np
from predictability import RATE, HISTORY, features, fit_predict, energy, predict_tones


class BenchmarkTests(unittest.TestCase):
    def test_feature_cutoff(self):
        for delay in [0, 150, 300]:
            past = features(np.arange(2000), np.array([1000]), delay)
            self.assertEqual(past.shape, (1, HISTORY))
            self.assertEqual(past[0,-1], 999-delay)

    def test_ridge_does_not_read_test_future(self):
        signal = np.random.default_rng(42).normal(size=6000)
        first, penalty = fit_predict(signal, 150, 3, 5)
        signal[4850:] += 100
        second, other = fit_predict(signal, 150, 3, 5)
        self.assertEqual(penalty, other)
        np.testing.assert_allclose(first[0,:20], second[0,:20])

    def test_tone_cutoff(self):
        signal = np.zeros(3*RATE)
        signal[2*RATE-7200:] = 1
        self.assertFalse(predict_tones(signal,150)[0,:960].any())

    def test_energy_conservation(self):
        samples = np.random.default_rng(21).normal(size=(3,RATE))
        np.testing.assert_allclose(energy(samples).sum(axis=1),(samples**2).sum(axis=1))
