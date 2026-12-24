import tempfile
from pathlib import Path
import unittest
import wave
import numpy as np
from cabin import predict, read_wav, reduction


class Tests(unittest.TestCase):
    def test_tone(self):
        samples = np.sin(2*np.pi*120.3*np.arange(24000)/8000)
        self.assertGreater(min(reduction(predict(samples,8000,[0,150]),8000)),30)

    def test_silence(self):
        self.assertFalse(predict(np.zeros(16000),8000,[150]).any())

    def test_wav(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder)/'stereo.wav')
            with wave.open(path,'wb') as stream:
                stream.setparams((2,2,48000,0,'NONE','NONE'))
                stream.writeframes(np.array([16384,0,-8192,0],dtype='<i2').tobytes())
            samples, rate = read_wav(path)
            self.assertEqual(rate,48000)
            np.testing.assert_equal(samples,[.5,-.25])

    def test_drift(self):
        time = np.arange(24000)/8000
        samples = np.sin(2*np.pi*(120*time+.5*time*time))
        result = reduction(predict(samples,8000,[0,150]),8000)
        self.assertLess(result[1],result[0])
