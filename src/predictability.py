"""Chronological, direct multi-horizon prediction benchmark."""
import csv
import argparse
from v2 import forecast, HOP
import numpy as np
import soundfile as sf
from oracle import ROOT

DELAYS = (0, 10, 25, 50, 100, 150, 200, 300)
HISTORY = 500
BLOCK = 20
RATE = 48000
PENALTIES = (0.01, 0.1, 1, 10, 100, 1000)
BANDS = ((0, 40), (40, 60), (60, 90), (90, 120), (120, 150),
         (150, 200), (200, 250), (250, 301), (301, 24001))


def features(signal, starts, delay):
    indices = starts[:, None] - delay - HISTORY + np.arange(HISTORY)
    if indices.min() < 0:
        raise ValueError("Insufficient history")
    return signal[indices]


def fit_predict(signal, delay, train_end, test_start):
    starts = np.arange(1000, len(signal), BLOCK)
    targets = signal[starts[:, None] + np.arange(BLOCK)]
    history = features(signal, starts, delay)
    train = starts < train_end*1000
    validation = (~train) & (starts < test_start*1000)
    test = starts >= test_start*1000
    design = history[train]
    gram = design.T @ design
    scale = np.trace(gram)/HISTORY
    cross = design.T @ targets[train]
    candidates = []
    for penalty in PENALTIES:
        weights = np.linalg.solve(gram + np.eye(HISTORY)*scale*penalty, cross)
        error = targets[validation] - history[validation] @ weights
        candidates.append((np.mean(error**2), penalty, weights))
    _, penalty, weights = min(candidates, key=lambda row: row[0])
    return (history[test] @ weights).reshape(-1, 1000), penalty


def energy(samples):
    power = np.abs(np.fft.rfft(samples, axis=1))**2 * (2/RATE)
    power[:, [0,-1]] *= .5
    return power


def gain(original, residual):
    return 10*np.log10(original.sum()/residual.sum())


def predict_tones(history, delay):
    offset = delay*48
    output = np.empty(len(history)-2*RATE)
    for start in range(0,len(output),HOP):
        end = start+2*RATE-offset
        output[start:start+HOP] = forecast(history[end-RATE:end],offset)[0][0]
    return output.reshape(-1,RATE)


def benchmark(path, summary, bands, bins, tones):
    with sf.SoundFile(path) as stream:
        if stream.samplerate != RATE:
            raise ValueError("Expected 48 kHz audio")
        seconds = len(stream)//RATE
        train_end, test_start = seconds//2, seconds*7//10
        signal = np.empty((seconds,1000))
        history = np.empty((seconds-test_start+2,RATE))
        actual = history[2:]
        for second in range(seconds):
            samples = stream.read(RATE, always_2d=True)[:,0]
            signal[second] = samples.reshape(1000,48).mean(axis=1)
            if second >= test_start-2:
                history[second-test_start+2] = samples
    reference = energy(actual)
    source = path.stem
    for delay in DELAYS:
        if tones:
            penalty = ''
            prediction = predict_tones(history.ravel(),delay)
        else:
            prediction, penalty = fit_predict(signal.ravel(),delay,train_end,test_start)
            prediction = prediction.repeat(48,axis=1)
        residual = energy(actual - prediction)
        total = gain(reference,residual)
        comparison = ''
        if delay == 150:
            baseline = np.loadtxt(path.with_suffix('.v2.csv'),delimiter=',',skiprows=1)
            baseline = baseline[baseline[:,0]>=test_start]
            np.testing.assert_allclose(baseline[:,2],reference.sum(axis=1))
            comparison = gain(baseline[:,2],baseline[:,3])
            if tones:
                np.testing.assert_allclose(total,comparison)
        summary.writerow([source,train_end,test_start,seconds,delay,penalty,total,
                          gain(reference[:,40:301],residual[:,40:301]),comparison,
                          np.mean(residual.sum(axis=1)>reference.sum(axis=1))])
        for low, high in BANDS:
            original = reference[:,low:high]
            remaining = residual[:,low:high]
            bands.writerow([source,delay,low,high-1,original.sum()/reference.sum(),
                            gain(original,remaining),(original.sum()-remaining.sum())/reference.sum()])
        for frequency in range(40,301):
            original = reference[:,frequency]
            remaining = residual[:,frequency]
            bins.writerow([source,delay,frequency,gain(original,remaining),
                           (original.sum()-remaining.sum())/reference.sum()])
        print(source,delay,round(total,3),comparison,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tones',action='store_true',help='Run the four-tone V2 baseline')
    tones = parser.parse_args().tones
    prefix = 'v2_' if tones else ''
    directory = ROOT/'results'
    directory.mkdir(exist_ok=True)
    with (directory/(prefix+'latency.csv')).open('w',newline='') as totals,          (directory/(prefix+'bands.csv')).open('w',newline='') as grouped,          (directory/(prefix+'frequency.csv')).open('w',newline='') as detailed:
        summary, bands, bins = map(csv.writer,(totals,grouped,detailed))
        summary.writerow(['source','train_end_s','test_start_s','end_s','delay_ms','penalty',
                          'total_db','band_db','v2_db','fraction_seconds_worse'])
        bands.writerow(['source','delay_ms','first_hz','last_hz','energy_share','gain_db','removed_share'])
        bins.writerow(['source','delay_ms','frequency_hz','gain_db','removed_share'])
        for path in sorted((ROOT/'recordings').glob('*-hq.mp3')):
            benchmark(path,summary,bands,bins,tones)


if __name__ == '__main__':
    main()
