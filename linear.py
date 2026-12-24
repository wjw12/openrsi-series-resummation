"""Best rule of the form  estimate = sum_k w_k 6^k c_k  with one weight vector w for all instances of a channel.

This class holds every truncation and every conformal map, Borel or Euler sum whose parameters are fixed in advance.
A linear program gives the smallest possible worst-case relative error over the instances.  python linear.py dev.json"""
import json
import sys

import numpy as np
from scipy.optimize import linprog

data = json.load(open(sys.argv[1]))
for group in ('rect', 'tilt', 'both'):
    rows = [x for x in data if group in (x['geom'], 'both')]
    for ch in 'dq':
        A = np.array([np.array(x['coeff'][ch]) * 6. ** np.arange(11) / x['exact']['6'][ch] for x in rows])
        s = abs(A).max(0) + 1e-300
        one = np.ones((len(A), 1))
        r = linprog(np.r_[np.zeros(11), 1.], A_ub=np.block([[A / s, -one], [-A / s, -one]]),
                    b_ub=np.r_[np.ones(len(A)), -np.ones(len(A))], bounds=[(None, None)] * 11 + [(0, None)], method='highs')
        w = r.x[:11] / s
        e = abs(A @ w - 1)
        print(f'{group:5s} {ch}: {len(A)} instances, least worst-case error {r.x[-1]:.4f} (recomputed {e.max():.4f}), median {np.median(e):.4f}')
