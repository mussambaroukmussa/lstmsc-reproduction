"""Run one experiment config for a list of seeds. Usage: python experiments.py CONFIG seed [seed ...]"""
import sys, os, json, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
torch.set_num_threads(1)
from data import load_split, windows, AEP_TRAIN_MIN, AEP_TRAIN_MAX
from train import run
RES = os.path.join(os.path.dirname(__file__), '..', 'results')

def aep_arrays(cols_mode):
    tr, va, te = load_split('AEP')
    if cols_mode in ('temp', 'temp_ahead', 'temp_ahead_noisy'):   # + past temperature (and next-day temperature), min-max on train
        tdf = pd.read_csv(os.path.join(RES, '..', 'data', 'aep_temperature.csv'))
        n1, n2 = len(tr), len(tr) + len(va)
        t = tdf['T_mean'].values; lo, hi = t[:n1].min(), t[:n1].max()
        cols = ['T_mean'] + (['T_ahead24'] if cols_mode in ('temp_ahead', 'temp_ahead_noisy') else [])
        for c in cols:
            v = tdf[c].values.copy()
            if c == 'T_ahead24' and cols_mode == 'temp_ahead_noisy':
                # simulate day-ahead forecast error during training/validation: one N(0, 2 degC) error per calendar day
                rng = np.random.RandomState(7); e = np.repeat(rng.normal(0, 2.0, len(v) // 24 + 2), 24)[:len(v)]
                v[:n2] = v[:n2] + e[:n2]          # test inputs stay clean here; noise is added at evaluation
            ts = (v - lo) / (hi - lo)
            tr = tr.assign(**{c: ts[:n1]}); va = va.assign(**{c: ts[n1:n2]}); te = te.assign(**{c: ts[n2:]})
    if cols_mode == 'load':
        tr, va, te = tr[['aep']], va[['aep']], te[['aep']]
    return [d.values.astype(np.float32) for d in (tr, va, te)], AEP_TRAIN_MIN, AEP_TRAIN_MAX

def isone_arrays(with_temp):
    tr, va, te = load_split('ISONE')
    if not with_temp: tr, va, te = [d.drop(columns=['temperature']) for d in (tr, va, te)]
    # ISO-NE load min/max on train (recovered from the raw file, see notes)
    lo, hi = json.load(open(os.path.join(RES, '..', 'data', 'isone_scale.json'))).values()
    return [d.values.astype(np.float32) for d in (tr, va, te)], lo, hi

CONFIGS = {
    'AEP24_B_paper':   dict(data=lambda: aep_arrays('calendar'), H=24, sc=True),
    'AEP24_A_load':    dict(data=lambda: aep_arrays('load'), H=24, sc=True),
    'AEP24_C_temp':    dict(data=lambda: aep_arrays('temp'), H=24, sc=True),
    'AEP24_C2_tempahead': dict(data=lambda: aep_arrays('temp_ahead'), H=24, sc=True),
    'AEP24_C3_tempahead_noisytrain': dict(data=lambda: aep_arrays('temp_ahead_noisy'), H=24, sc=True),
    'AEP24_E_paper_noSC': dict(data=lambda: aep_arrays('calendar'), H=24, sc=False),
    'AEP24_D_temp_noSC': dict(data=lambda: aep_arrays('temp'), H=24, sc=False),
    'AEP1_B_paper':    dict(data=lambda: aep_arrays('calendar'), H=1, sc=True),
    'ISONE24_temp':    dict(data=lambda: isone_arrays(True), H=24, sc=True),
    'ISONE24_notemp':  dict(data=lambda: isone_arrays(False), H=24, sc=True),
}

if __name__ == '__main__':
    name, seeds = sys.argv[1], [int(s) for s in sys.argv[2:]]
    c = CONFIGS[name]; (tr, va, te), lo, hi = c['data']()
    Xtr, ytr = windows(tr, 24, c['H']); Xva, yva = windows(va, 24, c['H']); Xte, yte = windows(te, 24, c['H'])
    print(name, Xtr.shape, Xva.shape, Xte.shape, lo, hi, flush=True)
    for s in seeds:
        out = os.path.join(RES, name, f'seed{s}')
        if os.path.exists(out + '.json'): print('skip', out); continue
        logf = open(out + '.log', 'w') if os.makedirs(os.path.dirname(out), exist_ok=True) is None else None
        r = run(Xtr, ytr, Xva, yva, Xte, yte, lo, hi, s, use_sc=c['sc'], horizon=c['H'], out=out,
                log=lambda msg: (print(msg, flush=True), logf.write(msg + '\n'), logf.flush()))
        print('RESULT', name, json.dumps(r), flush=True)
