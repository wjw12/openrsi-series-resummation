"""Checks of the coefficients.  python check.py dev.json   (about 5 minutes)

1. Three hardest instances again on a second circle in the complex U plane (radius 0.8, 40 points instead of 0.5, 32).
2. The series summed at U = 0.2 against the exact response there.
3. Orders 0 and 1 against the closed formulas of free electrons."""
import json
import sys

import numpy as np
from scipy.special import expit

from cluster import NEG, ADD, PAIR_Q, V, Cluster, dispersion_parts

data = {(x['geom'], x['tp'], x['B'], x['n']): x for x in json.load(open(sys.argv[1]))}
for key in (('tilt', -.1, 8., .8), ('tilt', -.2, 8., .875), ('rect', -.3, 8., .95)):
    c = Cluster(*key)
    a, b = data[key]['coeff'], c.coefficients(10, .8, 40)
    scale = 6. ** np.arange(11)
    print(*key, 'second circle: largest change of c_k 6^k relative to the largest term',
          {ch: float(f'{max(abs(np.array(a[ch]) - b[ch]) * scale) / max(abs(np.array(a[ch])) * scale):.1e}') for ch in 'dqs'})
    e = c.exact(.2)
    print('   U = 0.2, series / exact - 1:', {ch: float(f'{np.array(a[ch]) @ .2 ** np.arange(11) / e[ch] - 1:.1e}') for ch in ('d', 'q', 's')})
    cx, cy, _ = dispersion_parts(key[0])
    for ch, form, Q in (('d', cx - cy, 0), ('q', cx, PAIR_Q)):
        x, y = c.eps - c.mu0, c.eps[[ADD[Q][NEG[k]] for k in range(V)]] - c.mu0
        s = x + y
        near = abs(s) < 1e-9
        bubble = np.where(near, c.B * expit(-c.B * x) * expit(c.B * x), (1 - expit(-c.B * x) - expit(-c.B * y)) / np.where(near, 1, s))
        print(f'   {ch}: c0 - bubble {a[ch][0] - form ** 2 @ bubble / V:.1e}, c1 + (vertex)^2 {a[ch][1] + (form @ bubble / V) ** 2:.1e}')
