"""Offline noise prediction. No audio output."""
import argparse
import wave
import numpy as np


def read_wav(path):
    with wave.open(path, 'rb') as stream:
        if stream.getsampwidth() != 2:
            raise ValueError("Expected 16-bit PCM WAV")
        rate = stream.getframerate()
        samples = np.frombuffer(stream.readframes(rate * 60), dtype='<i2')
        return samples.reshape(-1, stream.getnchannels())[:, 0] / 32768., rate


def demo():
    rate = 8000
    time = np.arange(rate * 10) / rate
    rng = np.random.default_rng(42)
    noise = np.convolve(rng.normal(size=len(time)), np.ones(16)/4, 'same')
    return np.sin(2*np.pi*120.3*time) + .5*np.cos(2*np.pi*182*time) + .65*noise, rate


def predict(samples, rate, delays):
    # Fit only the preceding second. Forecast a separate 20 ms block per delay.
    hop = round(.020 * rate)
    fft_size = 4 * rate
    window = np.hanning(rate)
    time = np.arange(-rate, 0) / rate
    offsets = np.rint(np.asarray(delays)*rate/1000).astype(int)
    future = (offsets[:, None] + np.arange(hop))/rate
    blocks = []
    for end in range(rate, len(samples)-max(offsets)-hop+1, hop):
        past = samples[end-rate:end]
        spectrum = np.abs(np.fft.rfft(window*(past-past.mean()), fft_size))[:1202]
        peaks = np.flatnonzero((spectrum[1:-1] > spectrum[:-2]) &
                               (spectrum[1:-1] >= spectrum[2:])) + 1
        floor = np.median(spectrum[160:1201])
        estimates = np.zeros_like(future)
        selected = []
        for peak in peaks[np.argsort(-spectrum[peaks])]:
            if peak < 160 or spectrum[peak] <= max(6*floor, .05*spectrum.max()):
                continue
            if any(abs(peak-index)<12 for index in selected):
                continue
            selected.append(peak)
            left,center,right = spectrum[peak-1:peak+2]
            omega = 2*np.pi*(peak + .5*(left-right)/(left-2*center+right))/4
            phasor = 2*np.sum(window*past*np.exp(-1j*omega*time))/window.sum()
            estimates += (phasor*np.exp(1j*omega*future)).real
            if len(selected)==4:
                break
        actual = samples[end+offsets[:, None]+np.arange(hop)]
        blocks.append((actual, actual-estimates))
    if not blocks:
        raise ValueError("Audio too short for this delay")
    return np.concatenate(blocks, axis=2)


def reduction(pair, rate, band=False):
    if band:
        freq = np.fft.rfftfreq(pair.shape[-1], 1/rate)
        pair = np.fft.rfft(pair)[..., (freq>=40)&(freq<=300)]
    original_power,residual_power = np.mean(abs(pair)**2, axis=-1)
    return 10*np.log10((original_power+1e-24)/(residual_power+1e-24))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wav', nargs='?', help='16-bit PCM WAV, first channel, first 60 seconds')
    args = parser.parse_args()
    samples, rate = read_wav(args.wav) if args.wav else demo()
    if rate < 1000 or not np.any(samples):
        parser.error('Expected a nonzero signal sampled at 1000 Hz or higher')
    delays = [0, 10, 50, 100, 150, 200]
    print(args.wav or 'Synthetic demo with two tones and random noise')
    pair = predict(samples, rate, delays)
    print('Simulated reduction in dB (+ better, - worse)')
    print('Delay       40-300 Hz    Total')
    for delay, low, full in zip(delays, reduction(pair,rate,True), reduction(pair,rate)):
        print(f'{delay:4} ms {low:12.2f} {full:10.2f}')


