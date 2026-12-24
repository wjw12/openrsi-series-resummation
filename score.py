"""Score the rules of rules.py on a file of instances.  python score.py dev.json

An instance passes if both estimates at U = 6 are within 20%. Noise test: 100 draws per instance, every coefficient times
1 + 0.01 x (x standard normal)."""
import json
import sys

import numpy as np

from rules import RULES

U = 6.


def errors(rule, data, factors=None):
    out = np.full((len(data), 2), np.inf)
    for i, x in enumerate(data):
        coeff = {k: np.array(v) * (1 if factors is None else factors[k]) for k, v in x['coeff'].items()}
        for j, ch in enumerate('dq'):
            try:
                y = rule(coeff, ch, U)
            except (np.linalg.LinAlgError, ZeroDivisionError, FloatingPointError):
                continue
            if np.isfinite(y):
                out[i, j] = abs(y / x['exact']['6'][ch] - 1)
    return out


def report(name, rule, data, noise=False):
    both = errors(rule, data)
    e, (d, q) = both.max(1), np.sum(both <= .2, 0)
    line = f'{name:34s} within 20%: {np.sum(e <= .2):2d} of {len(e)} (d {d:2d}, q {q:2d})   within 3%: {np.sum(e <= .03):2d}   median error {np.median(e):8.3g}   worst {e.max():8.3g}'
    if noise:
        rng = np.random.default_rng(6)
        hits = [errors(rule, data, {k: 1 + .01 * rng.normal(size=11) for k in ('mu', 's', 'd', 'q')}).max(1) <= .2 for _ in range(100)]
        line += f'   with 1% noise: {np.mean(hits):4.0%}'
    print(line, flush=True)
    return np.mean(e <= .2)


if __name__ == '__main__':
    data = json.load(open(sys.argv[1]))
    print(len(data), 'instances; an instance counts by its worse channel')
    for name, f in RULES.items():
        report(name, lambda c, ch, U, f=f: f(c[ch], U), data, noise=True)
