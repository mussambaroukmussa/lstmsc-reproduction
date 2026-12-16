"""Simple reference forecasts on exactly the same AEP 24-h test windows (12,082 windows)."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from data import load_split, windows, inverse, metrics, AEP_TRAIN_MIN as lo, AEP_TRAIN_MAX as hi
from sklearn.linear_model import Ridge
tr, va, te = [d.values.astype(np.float32) for d in load_split('AEP')]
res = {}
# 1) persistence: next 24 h = last 24 h
Xte, yte = windows(te, 24, 24); yt = inverse(yte, lo, hi)
res['Persistence (last 24 h)'] = metrics(yt, inverse(Xte[:, :, 0], lo, hi))
# 2) seasonal naive (same hours one week earlier): need 168 h of history
full = np.concatenate([tr, va, te]); off = len(tr) + len(va)
idx = off + np.arange(len(yte))[:, None] + 24 + np.arange(24) - 168
res['Seasonal naive (same hour last week)'] = metrics(yt, inverse(full[idx, 0], lo, hi))
# 3) ridge regression on the flattened 24 x 21 window (linear reference)
Xtr, ytr = windows(tr, 24, 24)
r = Ridge(alpha=1.0).fit(Xtr.reshape(len(Xtr), -1), ytr)
res['Ridge regression (same inputs)'] = metrics(yt, inverse(r.predict(Xte.reshape(len(Xte), -1)), lo, hi))
for k, v in res.items(): print(f'{k:40s} RMSE {v["RMSE"]:8.2f} MAE {v["MAE"]:8.2f} MAPE {v["MAPE"]:.2f}')
json.dump(res, open(os.path.join(os.path.dirname(__file__), '..', 'results', 'baselines.json'), 'w'), indent=1)
