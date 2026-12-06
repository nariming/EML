"""Feature functions from the team Extra_credit/features.py."""
import numpy as np

SKIP = 14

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
