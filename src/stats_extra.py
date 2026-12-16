"""Paired per-seed differences and a day-block bootstrap of the MAPE difference between configurations.
Test windows overlap (a window starts every hour), so their errors are correlated; we therefore resample whole
forecast-origin days (blocks of 24 consecutive windows) instead of individual windows."""
import os, sys, json, glob, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from data import load_split, windows, inverse, AEP_TRAIN_MIN as LO, AEP_TRAIN_MAX as HI
R = os.path.join(os.path.dirname(__file__), '..', 'results')
te = load_split('AEP')[2].values.astype(np.float32); _, yte = windows(te, 24, 24); yt = inverse(yte, LO, HI)
def seeds(c): return {int(os.path.basename(f)[4:-9]): np.load(f) for f in glob.glob(os.path.join(R, c, 'seed*_pred.npy'))}
def mape_w(p): return np.mean(np.abs(p - yt) / yt, 1) * 100          # MAPE per window
out = {}
pairs = [('AEP24_B_paper', 'AEP24_C_temp'), ('AEP24_B_paper', 'AEP24_E_paper_noSC'), ('AEP24_C_temp', 'AEP24_D_temp_noSC'), ('AEP24_C_temp', 'AEP24_C2_tempahead'), ('AEP24_B_paper', 'AEP24_C3_tempahead_noisytrain')]
rng = np.random.RandomState(0); nb = len(yt) // 24
for a, b in pairs:
    sa, sb = seeds(a), seeds(b); common = sorted(set(sa) & set(sb))
    d = [mape_w(sb[s]).mean() - mape_w(sa[s]).mean() for s in common]          # paired by seed
    # day-block bootstrap on the seed-averaged forecasts
    da = mape_w(np.mean([sa[s] for s in common], 0)); db = mape_w(np.mean([sb[s] for s in common], 0))
    diff = (db - da)[:nb * 24].reshape(nb, 24).mean(1)
    boots = [diff[rng.randint(0, nb, nb)].mean() for _ in range(2000)]
    out[f'{b}_vs_{a}'] = dict(seeds=common, paired=[float(x) for x in d], paired_mean=float(np.mean(d)), paired_std=float(np.std(d, ddof=1)) if len(d) > 1 else 0.0,
                             n_better=int(sum(x < 0 for x in d)), boot_lo=float(np.percentile(boots, 2.5)), boot_hi=float(np.percentile(boots, 97.5)))
    print(f'{b} - {a}: paired {np.mean(d):+.3f} ± {out[f"{b}_vs_{a}"]["paired_std"]:.3f} (better in {out[f"{b}_vs_{a}"]["n_better"]}/{len(d)}), 95% day-block CI [{out[f"{b}_vs_{a}"]["boot_lo"]:+.3f}, {out[f"{b}_vs_{a}"]["boot_hi"]:+.3f}]')
s = json.load(open(os.path.join(R, 'summary.json'))); s['paired'] = out
json.dump(s, open(os.path.join(R, 'summary.json'), 'w'), indent=1)
