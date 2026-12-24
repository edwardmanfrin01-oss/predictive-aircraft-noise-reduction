# Flight noise prediction

**Status: Feasibility study complete. Development ended after V3.**

Could a phone microphone and ordinary Bluetooth earbuds reduce aircraft cabin
noise without dedicated noise-cancelling hardware? We tested the first part of
that idea in software. Given a recording of cabin noise, could we predict the
waveform 150 ms ahead accurately enough to cancel a useful share of it?

## Findings and decision

V3 tracked several persistent tones, but the improvement across the full
spectrum was modest. The table covers all complete seconds after seven seconds
of initialization. A worsening second is one in which subtraction increased
the total signal energy.

| Recording | Scored time | V2 reduction | V3 reduction | Worsening seconds, V2 to V3 |
|---|---:|---:|---:|---:|
| Embraer 175 | 157 s | 1.507 dB | 1.502 dB | 0 to 0 |
| Boeing 737 | 653 s | 1.286 dB | 1.542 dB | 42 to 2 |

The clearest improvement was on the 737, where V3 reduced how often the
prediction made the signal louder. Neither flight reached the 2 dB interim
target or the broader 3 dB goal. These were engineering milestones, not
thresholds for audibility. About 1.5 dB is an observed result for these
recordings and algorithms. It does not establish a theoretical ceiling.

**Why we stopped.** Even this favorable simulation missed the interim target.
Prediction and subtraction used the same microphone signal and a perfectly
known delay. A phone and earbuds would also have to account for different
sound at each ear, movement, headphone response and variable Bluetooth
latency. We measured neither physical cancellation nor listening comfort.
Both recordings informed development, so performance on other flights is
unknown.

The goal was to decide whether to build a practical listening aid for flights.
The measured benefit did not justify the work needed to calibrate and test a
real playback system. We ended the study before hardware trials or mobile
development. The code and [per-second results](results/v3_full_seconds.csv)
remain available to reproduce the experiments.

## Development and license

This project was developed with support from OpenAI Codex for implementation,
benchmarking, testing and documentation. The code is available under the
[MIT License](LICENSE). The recordings have separate licenses listed below.

## Reproduction

Tested on Windows with Python 3.13, NumPy 2.2.5 and SoundFile 0.13.1.
Use English throughout the project and keep all Python files in src/.

    python -m pip install numpy==2.2.5 soundfile==0.13.1
    python -m unittest discover -s src
    python src/oracle.py
    python src/v2.py
    python src/summary.py
    python src/predictability.py
    python src/predictability.py --tones

Run from the repository root. Both predictability runs check the saved V2
reference at 150 ms, so generate the per-second V2 CSVs first. Results are
overwritten on rerun. The legacy demo and excerpt benchmark are available
through python src/cabin.py and python src/flights.py respectively. The
latter uses the first 86 seconds of channel one saved as float WAV.

### Input recordings

Put the two Freesound CC0 MP3 previews in recordings/ under the exact names
below. No normalization is applied. Use channel one at 48 kHz, whole seconds
only. A different encoding may change the result.

| Aircraft and attribution | Preview | SHA-256 |
|---|---|---|
| [Embraer 175, flood-mix](https://freesound.org/people/flood-mix/sounds/504725/) | [504725_7723777-hq.mp3](https://cdn.freesound.org/previews/504/504725_7723777-hq.mp3) | 9dd2d39bac4ef594b5d19d9a375f859e9248bfceb5caecf582f819e7cf149410 |
| [Boeing 737, Sadiquecat](https://freesound.org/people/Sadiquecat/sounds/660409/) | [660409_5287430-hq.mp3](https://cdn.freesound.org/previews/660/660409_5287430-hq.mp3) | 5ff17373d48b06d9b9d4bb38f6211bbe5f5e29a46b1cf70230ae8ab71060a482 |

The source recordings are CC0 and are excluded from this repository.

## Experiment history

1. **V1.** Synthetic tones and three 20-second excerpts per flight. The original
   excerpt scores average dB values. They should not be compared directly with
   pooled energy ratios from later runs.
2. **Oracle and V2.** [Full benchmark](summary.csv) after two seconds of warm-up.
   The oracle sees each entire second and removes the strongest K orthogonal
   Fourier bins from 40 through 300 Hz, including their conjugates. This is optimal
   only for that dictionary. Off-grid tones span several bins. Removing all 261
   bins includes random noise and gives 7.58 dB (E175) and 7.62 dB (737).
   V2 averages groups of 12 samples, detects peaks in one second of past audio,
   interpolates frequencies and extrapolates phase. At 150 ms it achieves 1.51
   and 1.29 dB respectively. Raising the cap from 4 to 32 tones did not help.
3. **Pre-V3 predictability study.** Compare a fixed linear model with the
   four-tone V2 on the same chronological test segments across eight delays.

## Predictability protocol

| Recording | Training (s) | Validation (s) | Test (s) |
|---|---|---|---|
| E175 | 1–82 | 82–114 | 114–164 |
| 737 | 1–330 | 330–462 | 462–660 |

Intervals exclude the right endpoint. The first second supplies context.
These are within-flight splits. Both recordings were already used in V2
development. This is not a blind test on unseen flights.

Each 20 ms target block uses observations strictly before its start minus
the specified delay. Even zero delay requires predicting the next block.
V2 updates on each block without fitting on the training set. Ridge regression
maps the last 500 one-millisecond averages directly to 20 future averages.
It repeats each output for 48 samples to score at 48 kHz. This simple rate
conversion can introduce aliasing and reconstruction error. The model fits
separately for each recording and delay. Validation MSE selects the diagonal
penalty from 0.01 to 1000 in powers of ten, scaled by the mean Gram diagonal.
Weights remain fixed during testing. Observed past test samples are available
as input. The models differ in history length, bandwidth and adaptation.

Score = 10 log10(sum of original squared samples / sum of residual squared
samples). Negative scores mean amplification. Spectral scores use one-second
rectangular Fourier windows **after** causal prediction. Bin energies include
both signs of frequency, with DC and Nyquist counted once. Leakage can spread
one tone across adjacent bins. No perceptual weighting is used.

- [Linear totals](results/latency.csv) and [V2 totals](results/v2_latency.csv).
  The worsening fraction counts one-second intervals with increased energy.
  The v2_db column cross-checks the original 150 ms baseline.
- [Linear bands](results/bands.csv) and [V2 bands](results/v2_bands.csv).
  Bin endpoints are inclusive. Energy share is relative to full-band input.
- [Linear bins](results/frequency.csv) and [V2 bins](results/v2_frequency.csv).
  Removed share is signed and relative to total input energy. Sum shares,
  never dB, to combine bins. Individual bins cover 40 through 300 Hz.

### Full-band test results (dB)

| Delay (ms) | E175 ridge | E175 V2 | 737 ridge | 737 V2 |
|---:|---:|---:|---:|---:|
| 0 | 1.03 | 1.36 | 1.81 | 1.28 |
| 10 | 0.88 | 1.36 | 1.51 | 1.28 |
| 25 | 0.73 | 1.35 | 1.27 | 1.28 |
| 50 | 0.56 | 1.35 | 0.44 | 1.28 |
| 100 | 0.15 | 1.34 | 0.35 | 1.28 |
| 150 | -0.39 | 1.32 | 0.04 | 1.27 |
| 200 | -0.53 | 1.31 | 0.02 | 1.25 |
| 300 | -0.07 | 1.29 | <0.001 loss | 1.22 |

At 150 ms V2 removes 26.25% and 25.30% of full-band energy respectively.
The 3 dB target requires 49.88%. V2 increases energy in 0/50 E175 seconds
and 10/198 Boeing seconds. Ridge increases it in 44/50 and 10/198 seconds.
The spectral concentration explains why large tonal gains yield small totals.

| V2 at 150 ms | Dominant bins | Input share | Within-band gain | Full-band gain if only this band vanished |
|---|---|---:|---:|---:|
| E175 | 120–149 Hz | 34.58% | 6.08 dB | 1.84 dB |
| 737 | 60–89 Hz | 27.82% | 9.13 dB | 1.42 dB |

The largest removed shares occur near 129 and 75 Hz respectively.
On the 737 the 200–249 Hz band contributes another 3.11 percentage points,
but 120–199 Hz adds back 2.40 points. The estimates are model-specific.
Neither predictor establishes a universal bound on predictability.

### Original plan before V3

Keep V2 as the baseline. Test confidence gating on secondary tones and
predict the remaining signal separately. A causal residual model must use
only errors already observed by the forecast cutoff. Compare pooled gain
and the fraction of worse seconds on additional flights before claiming
generalization. Fixed timing, a shared recording point, compressed inputs
and the absence of a playback path limit transfer to real headphones.

## V3 — confidence gating and harmonic tracking

The first milestone was 2 dB at 150 ms (36.90% of input energy removed).
Run these after generating the V2 reference above.

    python src/v3.py --split validation
    python src/v3.py
    python src/v3.py --split full

[Implementation](src/v3.py) and [tests](src/test_v3.py). The offline predict
function takes mono 4 kHz samples and a start index with seven seconds of
context. It returns an estimate of the noise, to be subtracted in simulation.
The benchmark averages 12 input samples at a time and interpolates each
20 ms prediction separately back to 48 kHz. A four-second adaptation period
precedes scoring. Each update only uses complete target blocks whose end is
at least 150 ms before the next prediction's playback time.

### Cumulative experiments

1. **Gate.** Estimate reliability in 5 Hz neighborhoods from delayed measured
   cross-products divided by predicted energy, with a 0.98 forgetting factor
   per block. Clip gains to [0,1] and mute below 0.35. This stage also changes
   the V2 peak screening and synthesis path, so its difference from V2 cannot
   be attributed to gating alone.
2. **Harmonics.** Accept measured peaks up to 500 Hz within 1 Hz of multiples
   2 through 6 of the strongest short-window peak. No missing tones are invented.
3. **Multiscale (default).** Compare one- and two-second Hann spectra every
   20 ms. Require agreement within 0.35 Hz for weaker peaks. Strong peaks
   may pass independently. This is the default across both flights.
4. **Kalman.** Smooth frequency with a scalar random-walk filter per track.
   Amplitude and phase still come from the short spectrum.
5. **Residual.** Add a gated combination of measured post-Kalman errors delayed
   by 200 and 400 ms, with coefficients estimated from past observations.
   This limited lag model does not rule out more general residual predictors.

### Matched test results at 150 ms

Values are pooled full-band dB followed by the number of one-second intervals
with increased energy. Test windows match the pre-V3 study exactly.

| Stage | E175 (50 s) | 737 (198 s) |
|---|---:|---:|
| V2 | 1.323 / 0 | 1.267 / 10 |
| Gate | 1.321 / 0 | 1.403 / 4 |
| Harmonics | 1.321 / 0 | 1.461 / 3 |
| Multiscale | 1.321 / 0 | 1.468 / 2 |
| Kalman | 1.327 / 0 | 1.468 / 3 |
| Residual | 1.327 / 0 | 1.468 / 3 |

V3 fell short of 2 dB. Multiscale improves the 737 and gives up
0.002 dB on the E175. On validation, multiscale changes E175 from 1.417 to
1.415 dB and 737 from 1.047 to 1.262 dB (7 worsening seconds reduced to 0).
The two optional stages do not consistently improve both metrics. Results
were inspected during development. Treat this as exploratory model selection,
not independent validation on new aircraft.

[Validation](results/v3_validation.csv) · [Test](results/v3.csv) ·
[Full recordings](results/v3_full.csv). Matching files ending in
_seconds.csv store per-second original and residual energies. The full run
overlaps the other splits and initializes state once per flight.

Across all whole seconds after the initial seven seconds, V2 to default V3:
E175 (157 s) 1.507 to 1.502 dB, zero worsening seconds for both.
737 (653 s) 1.286 to 1.542 dB, 42 to 2 worsening seconds.
