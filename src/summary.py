"""Compare energy ratios over identical seconds, excluding predictor warm-up."""
import csv
import numpy as np
from oracle import ROOT, COUNTS, attenuation
from v2 import LIMITS


def summarize(path):
    oracle = np.loadtxt(path.with_suffix('.oracle.csv'), delimiter=',', skiprows=1)[2:]
    causal = np.loadtxt(path.with_suffix('.v2.csv'), delimiter=',', skiprows=1)
    np.testing.assert_array_equal(oracle[:,0], causal[:,0])
    np.testing.assert_allclose(oracle[:,1], causal[:,2])
    total = causal[:,2].sum()
    removable = oracle[:,2:].sum(axis=0)
    residual = causal[:,3:].sum(axis=0)
    return [path.stem,len(causal),100*removable[-1]/total, *attenuation(total,removable),
            *(-10*np.log10(residual/total)),causal[:,1].mean()]


if __name__ == '__main__':
    with (ROOT/'summary.csv').open('w',newline='') as output:
        writer = csv.writer(output)
        writer.writerow(['source','seconds','band_pct',*[f'oracle_{n}_dB' for n in COUNTS],
                         *[f'v2_{n}_dB' for n in LIMITS],'mean_tones'])
        for recording in sorted((ROOT/'recordings').glob('*-hq.mp3')):
            writer.writerow(summarize(recording))
