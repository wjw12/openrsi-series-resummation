"""Rules that locate the branch points from the series and map them away.  python branch_map.py   (seconds)

Common denominator of degree 3 of the series of d, q, s and mu, fitted to orders 0..6 or 0..10. R is the distance of its nearest root,
roots close to the positive axis left out. The plane without the rays +-i[b, oo) and (-oo, -b], b = f R, is mapped to the
unit disk, and the series is summed there with all orders to 10. f is fitted by `train` on the training cluster. In the
second version the map acts on the series of log(response / c_0)."""
import json
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from score import errors

K, U = np.arange(11), 6.


def nearest_root(coeff, top):
    c = np.array([np.array(coeff[k]) * U ** K for k in ('d', 'q', 's', 'mu')]).T[:top + 1]
    c = c * .15 ** np.arange(top + 1)[:, None]                                # scaled variable U / 0.9
    c = c / np.sqrt((c ** 2).mean(0))
    rows = [[c[m - i, j] if m >= i else 0. for i in range(1, 4)] for j in range(4) for m in range(top - 2, top + 1)]
    rhs = [-c[m, j] for j in range(4) for m in range(top - 2, top + 1)]
    z = np.roots(np.r_[1., np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=1e-10)[0]][::-1]) * .15 * U
    z = z[~((abs(z.imag) < .05 * abs(z)) & (z.real > 0))]
    return abs(z).min() if len(z) else 2 * U


def plane(w, th):
    """Unit disk to the plane without (-oo, -c] and +-i[b, oo)."""
    return w / ((1 - w) * np.sqrt((1 - w * np.exp(1j * th)) * (1 - w * np.exp(-1j * th)) + 0j))


def tips(th):
    p = np.linspace(1e-4, th - 1e-4, 4001)
    return 1 / (2 * np.sqrt(2 + 2 * np.cos(th))), np.min(abs(plane(np.exp(1j * p), th)))


@lru_cache(None)
def mapping():
    """Angle for which the three cuts start at the same distance, that distance, and the Taylor coefficients of the map."""
    th = brentq(lambda t: tips(t)[1] / tips(t)[0] - 1, .15, 3.)
    legendre = [np.polynomial.legendre.legval(np.cos(th), np.eye(11)[j]) for j in K]
    return th, tips(th)[0], np.r_[0., np.convolve(np.ones(11), legendre)[:10]]


def mapped(c, b):
    th, tip, u = mapping()
    w = brentq(lambda w: plane(w, th).real * b / tip - U, 0, 1 - 1e-12)
    out, power = 0., np.eye(11)[0]
    for x in c:
        out += x * power @ w ** K
        power = np.convolve(power, u * b / tip)[:11]
    return out


def mapped_log(c, b):
    a = np.zeros(11)
    for m in range(1, 11):
        a[m] = (c[m] - sum(k * a[k] * c[m - k] for k in range(1, m)) / m) / c[0]
    return c[0] * np.exp(mapped(a, b))


def procedure(f, top):
    def train(data):
        def rule(s):
            return lambda coeff, ch, U: f(np.array(coeff[ch]), s * nearest_root(coeff, top))
        grid = np.geomspace(.3, 3., 24)
        e = [errors(rule(s), data).max(1) for s in grid]
        best = min(range(len(grid)), key=lambda i: (-np.sum(e[i] <= .2), np.median(e[i])))
        train.factor = grid[best]
        return rule(grid[best])
    return train


if __name__ == '__main__':
    known = json.load(open('dev.json'))
    for g in ('rect', 'tilt'):
        r = [nearest_root(x['coeff'], 10) for x in known if x['geom'] == g]
        print(f'nearest root, orders to 10, dev, {g}: {min(r):.2f} to {max(r):.2f}, median {np.median(r):.2f}')
    print('instances within 20%: both (d, q)')
    for name, f in (('map from the common denominator', mapped), ('the same for log(response/c_0)', mapped_log)):
        for top in (6, 10):
            for a, b in (('rect', 'tilt'), ('tilt', 'rect')):
                train = procedure(f, top)
                np.seterr(over='ignore')
                rule = train([dict(coeff=x['coeff'], exact=x['exact']) for x in known if x['geom'] == a])
                line = f'{name}, orders to {top}, {a} -> {b}, factor {train.factor:.2f}:'
                for file in ('dev', 'fresh', 'aniso'):
                    e = errors(rule, [x for x in json.load(open(file + '.json')) if x['geom'] == b]) <= .2
                    line += f'  {file} {e.all(1).sum()} of {len(e)} ({e[:, 0].sum()}, {e[:, 1].sum()})'
                print(line, flush=True)
            for g in ('rect', 'tilt'):
                data = [x for x in known if x['geom'] == g]
                n = max(np.sum(errors(lambda c, ch, U: f(np.array(c[ch]), s * nearest_root(c, top)), data).max(1) <= .2) for s in np.geomspace(.3, 3., 24))
                print(f'    best factor for {g} itself, dev: {n} of 27', flush=True)
