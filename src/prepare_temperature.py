"""Align NASA POWER hourly T2M (UTC, 4 cities in AEP's eastern service area) to the AEP load timestamps.
AEP timestamps are local (US Eastern, wall clock). We convert UTC -> America/New_York, average the duplicated
fall-back hour, interpolate the spring-forward gap, and take the simple mean of the four cities."""
import os, pandas as pd, numpy as np
H = os.path.join(os.path.dirname(__file__), '..')
REPO = os.path.join(H, '..', 'ext', 'Papers', 'Datasets')
t = pd.read_csv(os.path.join(H, 'data', 'nasa_power_T2M_AEP_4cities_2004_2018.csv'), parse_dates=['utc'], index_col='utc')
t.index = t.index.tz_convert('America/New_York').tz_localize(None)
t = t.groupby(level=0).mean()
t = t.reindex(pd.date_range(t.index.min(), t.index.max(), freq='h')).interpolate()
t['T_mean'] = t.mean(axis=1)
aep = pd.read_csv(os.path.join(REPO, 'Unprocessed-Data', 'AEP', 'AEP_hourly_processd.csv'), parse_dates=['Datetime'])
out = t.reindex(aep.Datetime)
out['T_ahead24'] = t['T_mean'].reindex(aep.Datetime + pd.Timedelta(hours=24)).values  # temperature 24 h later
out.index.name = 'Datetime'
assert out.isna().sum().sum() == 0, out.isna().sum()
out.round(3).to_csv(os.path.join(H, 'data', 'aep_temperature.csv'))
load = aep.AEP_MW.values
print('rows', len(out), 'corr(load,T)=%.3f' % np.corrcoef(load, out.T_mean)[0, 1])
# lag check: correlation of load with |T-18| (heating+cooling degrees) at lags -3..3 h
dd = np.abs(out.T_mean.values - 18)
for lag in range(-3, 4):
    a = load[max(0, lag):len(load) + min(0, lag)]; b = dd[max(0, -lag):len(dd) + min(0, -lag)]
    print('lag', lag, round(np.corrcoef(a, b)[0, 1], 4))
