"""Collect all results, compute summary tables, noise-robustness test and figures."""
import os, sys, json, glob, numpy as np, pandas as pd, torch, matplotlib
sys.path.insert(0, os.path.dirname(__file__)); torch.set_num_threads(1)
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'font.size': 7.5, 'axes.linewidth': 0.6})
from data import windows, inverse, metrics, AEP_TRAIN_MIN as LO, AEP_TRAIN_MAX as HI
import experiments as E
from model import LSTMSC
H = os.path.join(os.path.dirname(__file__), '..'); R = os.path.join(H, 'results'); F = os.path.join(H, 'figures')
NAMES = {'AEP24_A_load': 'A: load only', 'AEP24_B_paper': 'B: load + calendar (paper)', 'AEP24_C_temp': 'C: B + past temperature',
         'AEP24_C2_tempahead': 'C2: C + next-day temperature', 'AEP24_D_temp_noSC': 'D: C without SC', 'AEP24_E_paper_noSC': 'E: B without SC', 'AEP24_C3_tempahead_noisytrain': 'C3: C2 trained with noisy forecasts',
         'AEP1_B_paper': 'AEP 1-h ahead (paper inputs)', 'ISONE24_temp': 'ISO-NE 24 h, with temperature', 'ISONE24_notemp': 'ISO-NE 24 h, without temperature'}
summary = {}
for cfg in NAMES:
    rs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(R, cfg, 'seed*.json')))]
    if not rs: continue
    df = pd.DataFrame([r['result'] for r in rs])
    summary[cfg] = dict(n=len(df), seeds=df.seed.tolist(), **{f'{k}_{s}': float(getattr(df[k], s)()) for k in ('RMSE', 'MAE', 'MAPE') for s in ('mean', 'std', 'min', 'max')},
                        per_seed=df[['seed', 'RMSE', 'MAE', 'MAPE', 'epochs', 'minutes', 'best_val']].round(4).to_dict('records'), params=int(df.params.iloc[0]))
    print(f"{NAMES[cfg]:38s} n={len(df)} MAPE {df.MAPE.mean():.3f} ± {df.MAPE.std():.3f} (min {df.MAPE.min():.3f})  RMSE {df.RMSE.mean():.1f} ± {df.RMSE.std():.1f}  MAE {df.MAE.mean():.1f} ± {df.MAE.std():.1f}")

# ensemble of seeds (mean prediction) for the AEP 24-h configs
_, te_y = None, None
tr, va, te = E.aep_arrays('calendar')[0]; Xte, yte = windows(te, 24, 24); yt = inverse(yte, LO, HI)
ens = {}
for cfg in ['AEP24_A_load', 'AEP24_B_paper', 'AEP24_C_temp', 'AEP24_C2_tempahead', 'AEP24_D_temp_noSC', 'AEP24_E_paper_noSC']:
    ps = [np.load(f) for f in sorted(glob.glob(os.path.join(R, cfg, 'seed*_pred.npy')))]
    if len(ps) < 2: continue
    ens[cfg] = metrics(yt, np.mean(ps, 0)); summary[cfg]['ensemble'] = ens[cfg]
    # per-lead-hour MAPE and monthly MAPE for each seed (mean over seeds)
    summary[cfg]['lead_mape'] = np.mean([np.mean(np.abs(p - yt) / yt, 0) * 100 for p in ps], 0).round(4).tolist()
aep = pd.read_csv(os.path.join(E.REPO if hasattr(E, 'REPO') else '', 'x'), nrows=0) if False else None
raw = pd.read_csv(os.path.join(os.path.dirname(E.__file__), '..', '..', 'ext', 'Papers', 'Datasets', 'Unprocessed-Data', 'AEP', 'AEP_hourly_processd.csv'), parse_dates=['Datetime'])
off = 84907 + 24259
tgt_time = raw.Datetime.values[off + 24 + np.arange(len(yt))[:, None] + np.arange(24)]
months = pd.DatetimeIndex(tgt_time.ravel()).month.values.reshape(tgt_time.shape)
for cfg in ['AEP24_B_paper', 'AEP24_C_temp', 'AEP24_C2_tempahead']:
    ps = [np.load(f) for f in sorted(glob.glob(os.path.join(R, cfg, 'seed*_pred.npy')))]
    if not ps: continue
    ape = np.mean([np.abs(p - yt) / yt for p in ps], 0) * 100
    summary[cfg]['month_mape'] = {int(m): float(ape[months == m].mean()) for m in range(1, 13) if (months == m).any()}

# noise robustness for C2: Gaussian error on the next-day temperature input (test time only)
tdf = pd.read_csv(os.path.join(H, 'data', 'aep_temperature.csv')); tlo, thi = tdf.T_mean.values[:84907].min(), tdf.T_mean.values[:84907].max()
(trC, vaC, teC), _, _ = E.aep_arrays('temp_ahead'); XC, yC = windows(teC, 24, 24)
noise = {}; noise_daily = {}; noise3 = {}; noise3_daily = {}
idx = np.arange(len(XC))[:, None] + np.arange(24)
for cfgN, stores in [('AEP24_C2_tempahead', (noise, noise_daily)), ('AEP24_C3_tempahead_noisytrain', (noise3, noise3_daily))]:
    mods = []
    for f in sorted(glob.glob(os.path.join(R, cfgN, 'seed*_model.pt'))):
        m = LSTMSC(XC.shape[2]); m.load_state_dict(torch.load(f)); m.eval(); mods.append(m)
    for kind, store in zip(('hourly', 'daily'), stores):
        for sd in [0, 1, 2, 3]:
            vals = []
            for m in mods:
                rng = np.random.RandomState(100 + sd)
                if kind == 'hourly':   # independent error for every hour
                    e = rng.normal(0, sd / (thi - tlo), len(teC))
                else:                  # one error per calendar day, shared by all its hours
                    e = np.repeat(rng.normal(0, sd / (thi - tlo), len(teC) // 24 + 2), 24)[:len(teC)]
                Xn = XC.copy(); Xn[:, :, -1] = XC[:, :, -1] + e.astype(np.float32)[idx]
                with torch.no_grad(): p = np.concatenate([m(torch.from_numpy(Xn[i:i + 4096])).numpy() for i in range(0, len(Xn), 4096)])
                vals.append(metrics(yt, inverse(p, LO, HI))['MAPE'])
            if vals: store[sd] = dict(mean=float(np.mean(vals)), std=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, n=len(vals))
summary['noise_C3'] = noise3; summary['noise_C3_daily'] = noise3_daily; print('C3', noise3, noise3_daily)
summary['noise_C2_daily'] = noise_daily; print('daily', noise_daily)
summary['noise_C2'] = noise; print('noise', noise)
summary['baselines'] = json.load(open(os.path.join(R, 'baselines.json')))
json.dump(json.loads(json.dumps(summary).replace('NaN', '0.0')), open(os.path.join(R, 'summary.json'), 'w'), indent=1)

# ---------- figures ----------
col = {'AEP24_A_load': '#9aa5b8', 'AEP24_B_paper': '#1d2a47', 'AEP24_C_temp': '#e8875a', 'AEP24_C2_tempahead': '#b5532a', 'AEP24_D_temp_noSC': '#f2b99c', 'AEP24_E_paper_noSC': '#6f8fb5', 'AEP24_C3_tempahead_noisytrain': '#d9774a'}
# Fig 3 training curves, B seed 1
fig, ax = plt.subplots(figsize=(3.5, 2.0))
for cfg, c in [('AEP24_B_paper', '#1d2a47'), ('AEP24_C2_tempahead', '#b5532a')]:
    f = os.path.join(R, cfg, 'seed1.json')
    if os.path.exists(f):
        h = pd.DataFrame(json.load(open(f))['history']); x = np.arange(1, len(h) + 1)
        ax.plot(x, h.train, color=c, lw=0.8, ls='--', label=f'{NAMES[cfg].split(":")[0]} train'); ax.plot(x, h.val, color=c, lw=1.1, label=f'{NAMES[cfg].split(":")[0]} validation')
        s2 = (h.stage == 2).values.argmax() + 1; ax.axvline(s2 - 0.5, color=c, lw=0.5, ls=':')
ax.set_xlabel('Epoch (both stages, seed 1)'); ax.set_ylabel('MAE (scaled load)'); ax.legend(fontsize=6, ncol=2); ax.grid(alpha=0.25, lw=0.4)
fig.tight_layout(); fig.savefig(os.path.join(F, 'fig3_curves.png'), dpi=300); plt.close(fig)
# Fig 4 ablation bars
cfgs = [c for c in ['AEP24_A_load', 'AEP24_B_paper', 'AEP24_E_paper_noSC', 'AEP24_C_temp', 'AEP24_D_temp_noSC', 'AEP24_C2_tempahead', 'AEP24_C3_tempahead_noisytrain'] if c in summary]
fig, ax = plt.subplots(figsize=(3.5, 2.3))
for i, c in enumerate(cfgs):
    s = summary[c]; ax.bar(i, s['MAPE_mean'], yerr=s['MAPE_std'], color=col[c], capsize=2, width=0.65, error_kw=dict(lw=0.7))
    ax.scatter([i] * len(s['per_seed']), [r['MAPE'] for r in s['per_seed']], s=5, color='k', zorder=3)
    ax.text(i, s['MAPE_mean'] + s['MAPE_std'] + 0.05, f"{s['MAPE_mean']:.2f}", ha='center', fontsize=6.5)
ax.axhline(3.46, color='#2e9a55', lw=0.8, ls='--'); ax.text(len(cfgs) - 0.5, 3.48, 'reported 3.46%', fontsize=6, color='#2e9a55', ha='right', va='bottom')
ax.set_xticks(range(len(cfgs))); ax.set_xticklabels([c.split('_')[1] + ('\n(no SC)' if 'noSC' in c else '') for c in cfgs], fontsize=6.5); ax.set_ylabel('Test MAPE (%)')
ax.set_ylim(min(summary[c]['MAPE_mean'] for c in cfgs) * 0.8, max(summary[c]['MAPE_mean'] + summary[c]['MAPE_std'] for c in cfgs) * 1.08); ax.grid(axis='y', alpha=0.25, lw=0.4)
fig.tight_layout(); fig.savefig(os.path.join(F, 'fig4_ablation.png'), dpi=300); plt.close(fig)
# Fig 5 lead-hour + monthly
fig, axs = plt.subplots(2, 1, figsize=(3.5, 3.9))
for c in ['AEP24_B_paper', 'AEP24_C_temp', 'AEP24_C2_tempahead']:
    if c in summary and 'lead_mape' in summary[c]:
        axs[0].plot(range(1, 25), summary[c]['lead_mape'], color=col[c], lw=1, marker='o', ms=2, label=NAMES[c])
    if c in summary and 'month_mape' in summary[c]:
        mm = summary[c]['month_mape']; axs[1].plot(list(mm.keys()), list(mm.values()), color=col[c], lw=1, marker='o', ms=2, label=NAMES[c])
axs[0].set_xlabel('Lead time (h)'); axs[0].set_ylabel('MAPE (%)'); axs[0].set_title('(a) Error vs. forecast lead time', fontsize=7.5)
axs[1].set_xlabel('Month of target hour (test period)'); axs[1].set_ylabel('MAPE (%)'); axs[1].set_title('(b) Error by month', fontsize=7.5); axs[1].set_xticks(range(1, 13))
axs[0].legend(fontsize=6)
for a in axs: a.grid(alpha=0.25, lw=0.4)
fig.tight_layout(); fig.savefig(os.path.join(F, 'fig5_lead_month.png'), dpi=300); plt.close(fig)
# Fig 6 example week (day-ahead issued at 00:00 each day)
fig, ax = plt.subplots(figsize=(3.5, 2.3))
mid = np.where(pd.DatetimeIndex(tgt_time[:, 0]).hour == 0)[0]   # forecasts issued at midnight
pB = np.mean([np.load(f) for f in sorted(glob.glob(os.path.join(R, 'AEP24_B_paper', 'seed*_pred.npy')))], 0)
pC2 = np.mean([np.load(f) for f in sorted(glob.glob(os.path.join(R, 'AEP24_C2_tempahead', 'seed*_pred.npy')))], 0)
gap = np.array([np.abs(pB[d] - yt[d]).mean() - np.abs(pC2[d] - yt[d]).mean() for d in mid])
wk = np.convolve(gap, np.ones(7), 'valid'); k0 = int(np.argmax(wk)); days = list(mid[k0:k0 + 7])
summary['week_start'] = str(pd.Timestamp(tgt_time[days[0], 0]).date())
json.dump(json.loads(json.dumps(summary).replace('NaN', '0.0')), open(os.path.join(R, 'summary.json'), 'w'), indent=1)
tt = np.concatenate([tgt_time[d] for d in days]); ax.plot(tt, np.concatenate([yt[d] for d in days]) / 1000, color='k', lw=1, label='Actual')
for c in ['AEP24_B_paper', 'AEP24_C2_tempahead']:
    ps = [np.load(f) for f in sorted(glob.glob(os.path.join(R, c, 'seed*_pred.npy')))]
    if ps: ax.plot(tt, np.concatenate([np.mean(ps, 0)[d] for d in days]) / 1000, color=col[c], lw=0.9, label=NAMES[c] + ' (seed mean)')
ax.set_ylabel('Load (GW)'); ax.legend(fontsize=5.5, ncol=1, loc='upper left'); ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%d %b')); ax.tick_params(axis='x', labelsize=6); ax.grid(alpha=0.25, lw=0.4)
ax.set_title(f'Day-ahead forecasts, week from {summary["week_start"]}', fontsize=7.5)
fig.tight_layout(); fig.savefig(os.path.join(F, 'fig6_week.png'), dpi=300); plt.close(fig)
print('figures done')
