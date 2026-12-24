import unittest
import numpy as np
from oracle import energies
from v2 import forecast, RATE, DELAY, HOP


class PredictionTests(unittest.TestCase):
    def test_projection(self):
        time = np.arange(RATE)/RATE
        samples = sum(np.cos(2*np.pi*frequency*time) for frequency in [50,70,90,110,130,600])
        np.testing.assert_allclose(energies(samples)/(RATE/2), [6,4,5,5,5,5,5], atol=1e-8)

    def test_fractional_tone(self):
        time = np.arange(-RATE, DELAY+HOP)/RATE
        samples = np.cos(2*np.pi*127.4*time+.7)
        prediction, count = forecast(samples[:RATE])
        self.assertEqual(count,1)
        self.assertLess(np.std(prediction[0]-samples[-HOP:]),.01)

    def test_silence(self):
        prediction, count = forecast(np.zeros(RATE))
        self.assertEqual(count,0)
        self.assertFalse(prediction.any())
