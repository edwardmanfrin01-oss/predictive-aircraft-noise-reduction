"""Best possible projection onto a fixed number of Fourier bins per second."""
from pathlib import Path
import csv
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
COUNTS = (4, 8, 16, 32, 64, 261)


def energies(samples):
    spectrum = np.fft.rfft(samples)
    power = 2 * abs(spectrum[40:301])**2 / len(samples)
    return np.r_[np.sum(samples**2), np.cumsum(np.sort(power)[::-1])[np.array(COUNTS)-1]]


def attenuation(total, removed):
    return -10*np.log10(np.maximum(1-removed/total, 1e-14))


def analyze():
    for path in sorted((ROOT/'recordings').glob('*-hq.mp3')):
        with sf.SoundFile(path) as stream:
            rate = stream.samplerate
            blocks = [energies(block[:,0]) for block in stream.blocks(blocksize=rate, always_2d=True)
                      if len(block)==rate]
        with path.with_suffix('.oracle.csv').open('w', newline='') as output:
            writer = csv.writer(output)
            writer.writerow(['start_s','energy']+[f'removable_energy_{count}' for count in COUNTS])
            writer.writerows([second,*row] for second,row in enumerate(blocks))
        total, *removed = np.sum(blocks,axis=0)
        print(path.stem,len(blocks),attenuation(total,np.array(removed)),removed[-1]/total)


if __name__ == '__main__':
    analyze()
