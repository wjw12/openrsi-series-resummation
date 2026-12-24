"""All 91 quadratic approximants of orders 7 to 9, dev.json: share within 20% on tilt, on rect.  python quadratic_scan.py"""
import json

import numpy as np

from rules import quadratic
from score import errors

data = json.load(open('dev.json'))
sets = [[x for x in data if x['geom'] == g] for g in ('tilt', 'rect')]
out = []
for p in range(7):
    for q in range(7):
        for r in range(1, 7):
            if 7 <= p + q + r <= 9:
                hit = [np.mean(errors(lambda c, ch, U: quadratic(c[ch], U, p, q, r), s).max(1) <= .2) for s in sets]
                out.append((*(round(float(h), 3) for h in hit), (p, q, r)))
for row in sorted(out, reverse=True)[:12]:
    print(*row)
