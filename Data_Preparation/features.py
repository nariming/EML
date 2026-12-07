import numpy as np, pandas as pd
import glob
import os
from pathlib import Path

MON_PATH = 'mon_25 폴더 경로'
UNMON_PATH = 'unmon_5000 폴더 경로'
NUM_SPLIT = 5
NUM_SAMPLE = 200

SKIP = 14  # skip the first 14 packets

def make_names():
    names = ['total_pkts', 'out_pkts', 'in_pkts', 'out_ratio', 'in_ratio', 'duration',
             'first30_out', 'first30_in']
    for g in ('all', 'out', 'in'):
        for s in ('mean', 'std', 'max', 'p75', 'p50'):
            names.append(f'iat_{g}_{s}')
    names += ['n_bursts', 'burst_mean', 'burst_max', 'in_burst_mean', 'in_burst_max',
              'out_burst_mean', 'out_burst_max']
    names += [f'burst_{i}' for i in range(1, 11)]
    names += [f'out_per20_{i}' for i in range(1, 51)]
    names += [f'cumul_{i}' for i in range(1, 101)]
    return names
NAMES = make_names()  # 190 feature names

def feats(s, skip=SKIP):
    a = np.asarray(s[skip:], dtype=np.float64)
    t = np.abs(a); t = t - t[0]  # time restarts at the 15th packet
    d = np.where(a > 0, 1, -1)  # +1 outgoing, -1 incoming
    n = len(d); out = d > 0; nout = out.sum(); nin = n - nout
    f = [n, nout, nin, nout / n, nin / n, t[-1]]
    f += [out[:30].sum(), (~out[:30]).sum()]
    for x in (np.diff(t) if n > 2 else np.zeros(2),
              np.diff(t[out]) if nout > 2 else np.zeros(2),
              np.diff(t[~out]) if nin > 2 else np.zeros(2)):
        f += [x.mean(), x.std(), x.max(), np.percentile(x, 75), np.percentile(x, 50)]
    ch = np.flatnonzero(np.diff(d)) + 1  # bursts = runs in the same direction
    b = np.diff(np.r_[0, ch, n]); bs = d[np.r_[0, ch]]
    ob, ib = b[bs > 0], b[bs < 0]
    f += [len(b), b.mean(), b.max(),
          ib.mean() if len(ib) else 0, ib.max() if len(ib) else 0,
          ob.mean() if len(ob) else 0, ob.max() if len(ob) else 0]
    bb = np.zeros(10); bb[:min(10, len(b))] = b[:10]; f += list(bb)
    k = np.zeros(50)
    c = np.add.reduceat(out.astype(int), np.arange(0, n, 20))
    k[:min(50, len(c))] = c[:50]; f += list(k)
    cs = np.cumsum(d)
    f += list(np.interp(np.linspace(0, n - 1, 100), np.arange(n), cs))
    assert len(f) == len(NAMES)
    return f
print('feature count:', len(NAMES))

mon_files = glob.glob(os.path.join(MON_PATH, '*.cell'))
unmon_files = glob.glob(os.path.join(UNMON_PATH, '*.cell'))

def resize_data(data):
  result = []
  for x in data:
    result.append(x[0] * x[1])

  return np.array(result)

X = []
y = []
split = []

for file in mon_files:
    if os.path.getsize(file) == 0:
        X.append(np.zeros(len(NAMES)))
    else:
        cell = pd.read_csv(file, sep='\t', header=None, encoding='cp949').to_numpy()
        cell_0 = resize_data(cell)
        
        if len(cell_0) <= SKIP:
            X.append(np.zeros(len(NAMES)))
        else:
            X.append(feats(cell_0))

        del cell

    file_name = Path(file).stem
    y.append(int(file_name.split('-')[0]))
    
    file_data = file_name.split('_')
    if file_data[1] == "join":
        split.append(-1)
    else:
        split.append(int(file_data[2]))

df = pd.DataFrame(np.array(X, dtype=np.float32), columns=NAMES)
df['label'] = y
df['split'] = split
df.to_csv('mon_features.csv', index=False, float_format='%.4f')
print('mon_features.csv:', df.shape, '| sites:', df['label'].nunique())

unmon_files = glob.glob(os.path.join(UNMON_PATH, '*.cell'))

X = []
split = []

for file in unmon_files:
    if os.path.getsize(file) == 0:
        X.append(np.zeros(len(NAMES)))
    else:
        cell = pd.read_csv(file, sep='\t', header=None, encoding='cp949').to_numpy()
        cell_0 = resize_data(cell)
        if len(cell_0) <= SKIP:
            X.append(np.zeros(len(NAMES)))
        else:
            X.append(feats(cell_0))

        del cell

    file_name = Path(file).stem
    file_data = file_name.split('_')
    if file_data[1] == "join":
        split.append(-1)
    else:
        split.append(int(file_data[2]))

df = pd.DataFrame(np.array(X, dtype=np.float32), columns=NAMES)
df['label'] = -1
df['split'] = split
df.to_csv('unmon_features.csv', index=False, float_format='%.4f')
print('unmon_features.csv:', df.shape)
