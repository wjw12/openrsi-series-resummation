"""Grid scan for partial item 3: every Pade type p + q <= 10 after the map U = c w / ((1 - w)(1 - s w)), dev.json.

s = 0 is the Euler map, s = 1 the cut on the negative axis, s = -1 the cuts along the imaginary axis. Floating point on a
grid of 21 x 70 parameters, not a certificate.  python mapped_pade.py   (one minute)"""
import json
import warnings

import numpy as np

warnings.filterwarnings('ignore')
data = sorted(json.load(open('dev.json')), key=lambda x: x['geom'])          # 27 rect, then 27 tilt
C = np.array([[x['coeff'][ch] for x in data] for ch in 'dq'])
exact = np.array([[x['exact']['6'][ch] for x in data] for ch in 'dq'])
best = {}
for s in np.linspace(-1, 1, 21):
    g = np.array([sum(s ** j for j in range(k)) for k in range(11)])         # w / ((1-w)(1-sw))
    for c in np.geomspace(.05, 100, 70):
        b = 6 * (1 + s) + c
        w = 12 / (b + np.sqrt(b * b - 144 * s))                              # the root in (0, 1) at U = 6
        P, power = np.zeros((11, 11)), np.eye(11)[0]
        for k in range(11):
            P[k], power = power, np.convolve(power, c * g)[:11]
        a = (C @ P) * w ** np.arange(11)
        for q in range(11):
            for p in range(11 - q):
                den = np.ones(a.shape[:2] + (1,))
                if q:
                    m = np.stack([np.stack([a[..., i - j] if i >= j else 0 * a[..., 0] for j in range(1, q + 1)], -1)
                                  for i in range(p + 1, p + q + 1)], -2)
                    try:
                        den = np.concatenate([den, np.linalg.solve(m, -a[..., p + 1:p + q + 1, None])[..., 0]], -1)
                    except np.linalg.LinAlgError:
                        continue
                y = sum(den[..., j] * a[..., :p + 1 - j].sum(-1) for j in range(min(p, q) + 1)) / den.sum(-1) / exact
                ok = abs(y - 1) <= .2
                for name, z in (('d', ok[0]), ('q', ok[1]), ('both', ok.all(0))):
                    r, t = int(z[:27].sum()), int(z[27:].sum())
                    row = (min(r, t), r, t, p, q, round(float(s), 2), round(float(c), 3))
                    best[name] = max(best.get(name, row), row)
for name, (_, r, t, p, q, s, c) in best.items():
    print(f'{name:5s} best count on the worse cluster: rect {r}, tilt {t} of 27 with Pade [{p}/{q}], s = {s}, c = {c}')
