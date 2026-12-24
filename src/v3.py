"""V3 offline ablation study. Each forecast uses data ending 150 ms before playback."""
import csv
from collections import deque
import numpy as np
import soundfile as sf
from oracle import ROOT

RATE = 4000
HOP = 80
DELAY = 600
DEFAULT_STAGE = "multiscale"
STAGES = ['gate', 'harmonics', 'multiscale', 'kalman', 'residual']
TIME = (DELAY + np.arange(HOP) + .5)/RATE
WINDOWS = {size: np.hanning(size) for size in (RATE, RATE*2)}


def peaks(samples):
    window = WINDOWS[len(samples)]
    spectrum = np.fft.rfft(window*(samples-samples.mean()), 16000)[:2002]
    strength = abs(spectrum)
    floor = np.median(strength[160:1201])
    indices = np.flatnonzero((strength[1:-1] > strength[:-2]) &
                             (strength[1:-1] >= strength[2:])) + 1
    indices = indices[(indices >= 160) & (strength[indices] > 4*floor)]
    result = []
    for index in indices[np.argsort(-strength[indices])[:16]]:
        left, center, right = strength[index-1:index+2]
        frequency = (index+.5*(left-right)/(left-2*center+right))/4
        if any(abs(frequency-item[0]) < 3 for item in result):
            continue
        amplitude = 2*spectrum[index]/window.sum()
        amplitude *= np.exp(2j*np.pi*index/4*(len(samples)-1)/(2*RATE))
        result.append((frequency, amplitude, center/max(floor,1e-20)))
    return result


def update_frequency(state, measurement):
    # Scalar random-walk Kalman filter for each persistent peak.
    mean, variance = state
    variance += .00025
    gain = variance/(variance+.004)
    return mean+gain*(measurement-mean), (1-gain)*variance


def simulate(signal, start):
    if start < 7*RATE or (len(signal)-start) % HOP or start >= len(signal):
        raise ValueError("Provide seven seconds of context and complete target blocks")
    output = np.zeros((len(STAGES),len(signal)-start))
    pending = deque()
    scores = np.zeros((102,2))
    lag_scores = np.zeros((2,2))
    tracks = {}
    errors = np.zeros_like(signal)
    for target in range(start-4*RATE,len(signal),HOP):
        cutoff = target-DELAY
        while pending and pending[0][0]+HOP <= cutoff:
            past, components, estimate, lagged = pending.popleft()
            actual = signal[past:past+HOP]
            scores *= .98
            for key, tone in components:
                scores[key] += [tone@actual, tone@tone]
            error = actual-estimate
            errors[past:past+HOP] = error
            lag_scores *= .995
            lag_scores[:,0] += lagged@error
            lag_scores[:,1] += (lagged**2).sum(axis=1)
        short = peaks(signal[cutoff-RATE:cutoff])
        long = peaks(signal[cutoff-2*RATE:cutoff])
        base = short[0][0] if short else 0
        predictions = np.zeros((4,HOP))
        components = []
        for frequency, amplitude, ratio in short:
            harmonic = any(abs(frequency-base*multiple)<1 for multiple in range(2,7))
            if frequency > 300 and not harmonic:
                continue
            key = round(frequency/5)
            matched = next((item for item in long if abs(item[0]-frequency)<.35),None)
            if ratio < 6 and not (harmonic or matched):
                continue
            tone = (amplitude*np.exp(2j*np.pi*frequency*(TIME+.5))).real
            components.append((key,tone))
            cross, power = scores[key]
            weight = np.clip(cross/(power+1e-20),0,1)
            if weight < .35:
                continue
            if frequency <= 300 and ratio >= 6:
                predictions[0] += weight*tone
            if harmonic or ratio >= 6:
                predictions[1] += weight*tone
            if matched is None and ratio < 9:
                continue
            predictions[2] += weight*tone
            previous, last = tracks.get(key, ((frequency,.01),target))
            if target-last > RATE//4 or abs(previous[0]-frequency)>.4:
                previous = (frequency,.01)
            state = update_frequency(previous,frequency)
            tracks[key] = state,target
            predictions[3] += weight*(amplitude*np.exp(2j*np.pi*state[0]*(TIME+.5))).real
        # Both candidate residual blocks are fully observed at forecast time.
        lagged = np.stack([errors[target-lag:target-lag+HOP] for lag in (800,1600)])
        coefficients = lag_scores[:,0]/(lag_scores[:,1]+1e-20)
        coefficients = np.where(abs(coefficients)>.08,np.clip(coefficients,-.3,.3),0)
        pending.append((target,components,predictions[3],lagged))
        if target >= start:
            offset = target-start
            output[:4,offset:offset+HOP] = predictions
            output[4,offset:offset+HOP] = predictions[3]+coefficients@lagged
    return output


def predict(signal, start, stage=DEFAULT_STAGE):
    """Return one offline estimate at 4 kHz after seven seconds of context."""
    return simulate(signal,start)[STAGES.index(stage)]


def evaluate(path, writer, detail, split):
    with sf.SoundFile(path) as stream:
        if stream.samplerate != 48000:
            raise ValueError('Expected 48 kHz')
        end = len(stream)//48000
        start = end*7//10
        if split == 'full':
            start = 7
        elif split == 'validation':
            start, end = end//2, start
        stream.seek((start-7)*48000)
        data = stream.read((end-start+7)*48000,always_2d=True)[:,0]
    estimates = simulate(data.reshape(-1,12).mean(axis=1),7*RATE)
    actual = data[7*48000:].reshape(-1,48000)
    original = (actual**2).sum(axis=1)
    baseline = np.loadtxt(path.with_suffix('.v2.csv'),delimiter=',',skiprows=1)
    baseline = baseline[(baseline[:,0]>=start) & (baseline[:,0]<end)]
    np.testing.assert_allclose(original,baseline[:,2])
    results = {'v2':baseline[:,3]}
    for stage, estimate in zip(STAGES,estimates):
        # Interpolate within each forecast block only, never across cutoffs.
        grid = (np.arange(960)-5.5)/12
        blocks = np.array([np.interp(grid,np.arange(HOP),row) for row in estimate.reshape(-1,HOP)])
        results[stage] = ((actual-blocks.reshape(actual.shape))**2).sum(axis=1)
    for stage, residual in results.items():
        gain = 10*np.log10(original.sum()/residual.sum())
        worse = int(np.sum(residual>original))
        writer.writerow([path.stem,stage,start,end,gain,worse,len(original)])
        print(path.stem,stage,round(gain,4),worse,flush=True)
    for index in range(len(original)):
        detail.writerow([path.stem,start+index,original[index],*[row[index] for row in results.values()]])


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',choices=['test','validation','full'],default='test')
    split = parser.parse_args().split
    prefix = 'v3' if split == 'test' else f'v3_{split}'
    directory = ROOT/'results'
    directory.mkdir(exist_ok=True)
    with (directory/f'{prefix}.csv').open('w',newline='') as summary, (directory/f'{prefix}_seconds.csv').open('w',newline='') as seconds:
        writer, detail = csv.writer(summary),csv.writer(seconds)
        writer.writerow(['source','stage','start_s','end_s','gain_db','worse_seconds','seconds'])
        detail.writerow(['source','second','original','v2',*STAGES])
        for path in sorted((ROOT/'recordings').glob('*-hq.mp3')):
            evaluate(path,writer,detail,split)
