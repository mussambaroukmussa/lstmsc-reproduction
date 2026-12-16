"""Data loading and windowing, matching the authors' processed splits (70/20/10, time order)."""
import os, numpy as np, pandas as pd

REPO = os.environ.get('LSTMSC_DATA', os.path.join(os.path.dirname(__file__), '..', '..', 'ext', 'Papers', 'Datasets'))
AEP_TRAIN_MIN, AEP_TRAIN_MAX = 9669.0, 25695.0  # min-max of AEP_MW on the training split (verified)


def load_split(dataset):
    d = os.path.join(REPO, 'Processed-Data', dataset)
    return [pd.read_csv(os.path.join(d, f'{dataset}_{s}.csv')) for s in ('train', 'validation', 'test')]


def windows(arr, T=24, H=24):
    """X[i] = arr[i:i+T, :], y[i] = arr[i+T:i+T+H, 0]; i = 0 .. n-T-H-1 (same count as the authors' helper)."""
    n = len(arr) - T - H
    idx = np.arange(n)[:, None]
    X = arr[idx + np.arange(T)]
    y = arr[idx + T + np.arange(H), 0]
    return X.astype(np.float32), y.astype(np.float32)


def inverse(y, lo, hi):
    return y * (hi - lo) + lo


def metrics(y_true, y_pred):
    e = y_pred - y_true
    return dict(RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))),
                MAPE=float(np.mean(np.abs(e / y_true)) * 100))
