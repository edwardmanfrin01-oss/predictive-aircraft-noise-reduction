"""Causal multi-tone prediction at 150 ms, evaluated against full-rate audio."""
import csv
import numpy as np
import soundfile as sf
from oracle import ROOT

LIMITS = (4, 8, 16, 32)
RATE = 48000
HOP = 960
DELAY = 7200


def forecast(history, delay_samples=DELAY):
    # Average groups of 12 past samples. Correct the time origin and gain.
    past = history.reshape(-1, 12).mean(axis=1)
    window = np.hanning(4000)
    spectrum = np.fft.rfft(window*(past-past.mean()), 16000)[:1202]
    strength = abs(spectrum)
    peaks = np.flatnonzero((strength[1:-1] > strength[:-2]) &
                           (strength[1:-1] >= strength[2:])) + 1
    threshold = max(6*np.median(strength[160:1201]), .05*strength.max())
    selected = []
    for peak in peaks[np.argsort(-strength[peaks])]:
        if peak >= 160 and strength[peak] > threshold and all(
                abs(peak-other) >= 12 for other in selected):
            selected.append(peak)
            if len(selected) == max(LIMITS):
                break
    if not selected:
        return np.zeros((len(LIMITS), HOP)), 0
    indices = np.array(selected)
    left, center, right = strength[indices-1], strength[indices], strength[indices+1]
    frequency = (indices + .5*(left-right)/(left-2*center+right))/4
    # The symmetric window centers the phase measurement about 0.5 s ago.
    amplitude = 2*spectrum[indices]/window.sum()
    amplitude *= np.exp(2j*np.pi*indices/4*1999.5/4000)
    amplitude *= np.sinc(frequency/RATE)/np.sinc(frequency/4000)
    future = (delay_samples + np.arange(HOP) + (RATE+1)/2)/RATE
    tones = (amplitude[:,None]*np.exp(2j*np.pi*frequency[:,None]*future)).real
    cumulative = np.cumsum(tones, axis=0)
    return cumulative[np.minimum(LIMITS,len(indices))-1], len(indices)


def evaluate(path):
    rows = []
    with sf.SoundFile(path) as stream:
        assert stream.samplerate == RATE
        # Align evaluation with the oracle on whole seconds from second 2.
        samples = stream.read(2*RATE, always_2d=True)[:,0]
        for second in range(2,len(stream)//RATE):
            samples = np.r_[samples[-2*RATE:],stream.read(RATE,always_2d=True)[:,0]]
            residual = np.zeros(len(LIMITS))
            counts = []
            for start in range(2*RATE,3*RATE,HOP):
                end = start-DELAY
                prediction, count = forecast(samples[end-RATE:end])
                counts.append(count)
                residual += np.sum((samples[start:start+HOP]-prediction)**2,axis=1)
            rows.append([second,np.mean(counts),np.sum(samples[-RATE:]**2),*residual])
    with path.with_suffix('.v2.csv').open('w',newline='') as output:
        writer = csv.writer(output)
        writer.writerow(['start_s','mean_tones','energy']+[f'residual_{limit}' for limit in LIMITS])
        writer.writerows(rows)
    data = np.array(rows)
    totals = data.sum(axis=0)
    print(path.stem, data[:,1].mean(),10*np.log10(totals[2]/totals[3:]),flush=True)


if __name__ == '__main__':
    for recording in sorted((ROOT/'recordings').glob('*-hq.mp3')):
        evaluate(recording)

