"""Single rules from three standard families, scored on dev, fresh and aniso.  python scan_rules.py   (three minutes)

Pade approximants and first-order differential approximants (P + Q f + R f' = 0, solved along a path in the upper half
plane) of f, 1/f and log f, and Pade approximants with one common denominator for several responses."""
import json
import warnings

import numpy as np

warnings.filterwarnings('ignore')
FILES = [json.load(open(f + '.json')) for f in ('dev', 'fresh', 'aniso')]
SETS = [[x for x in f if x['geom'] == g] for f in FILES for g in ('rect', 'tilt')]
K, X = np.arange(11), 3.                                                     # variable U / 2


def mul(a, b): return np.convolve(a, b)[:11]


def inverse(a):
    r = np.zeros(11)
    r[0] = 1 / a[0]
    for k in range(1, 11):
        r[k] = -(a[1:k + 1] @ r[k - 1::-1][:k]) / a[0]
    return r


def derivative(a): return np.r_[a[1:] * K[1:], 0]


def log(a): return np.r_[np.log(a[0]), mul(derivative(a), inverse(a))[:10] / K[1:]]


def pade(a, p, q):
    m = np.array([[a[i - j] if i >= j else 0. for j in range(1, q + 1)] for i in range(p + 1, p + q + 1)]).reshape(q, q)
    b = np.r_[1., np.linalg.solve(m, -a[p + 1:p + q + 1])] if q else np.ones(1)
    return np.polyval(np.convolve(a[:p + q + 1], b)[:p + 1][::-1], X) / np.polyval(b[::-1], X)


def differential(a, p, q, r, steps=200):
    n, g = p + q + r + 2, derivative(a)
    cols = [np.eye(11)[i] for i in range(p + 1)]
    cols += [np.r_[np.zeros(i), a][:11] for i in range(q + 1)] + [np.r_[np.zeros(i), g][:11] for i in range(1, r + 1)]
    s = np.linalg.lstsq(np.array(cols).T[:n], -g[:n], rcond=1e-13)[0]
    P, Q, R = s[:p + 1][::-1], s[p + 1:p + q + 2][::-1], np.r_[1, s[p + q + 2:]][::-1]
    t = np.linspace(0, 1, 2 * steps + 1)
    z, dz = X * t + .6j * np.sin(np.pi * t), X + .6j * np.pi * np.cos(np.pi * t)
    u, v = -np.polyval(P, z) / np.polyval(R, z) * dz, -np.polyval(Q, z) / np.polyval(R, z) * dz
    y, h = complex(a[0]), 1 / steps
    for i in range(0, 2 * steps, 2):                                         # Runge-Kutta
        k1 = u[i] + v[i] * y
        k2 = u[i + 1] + v[i + 1] * (y + h / 2 * k1)
        k3 = u[i + 1] + v[i + 1] * (y + h / 2 * k2)
        y += h / 6 * (k1 + 2 * k2 + 2 * k3 + u[i + 2] + v[i + 2] * (y + h * k3))
    return y.real


def common(c, ch, names, p, q):
    rows, rhs = [], []
    for k in names if ch in names else tuple('q' if k == 'd' else k for k in names):
        a = c[k] / abs(c[k]).max()
        rows += [[a[i - j] if i >= j else 0. for j in range(1, q + 1)] for i in range(p + 1, 11)]
        rhs += list(-a[p + 1:])
    b = np.r_[1., np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=1e-12)[0]]
    return np.polyval(mul(c[ch], b)[:p + 1][::-1], X) / np.polyval(b[::-1], X)


FORMS = {'f': (lambda a: a, lambda y: y), '1/f': (inverse, lambda y: 1 / y), 'log f': (log, np.exp)}
rules = {}
for name, (f, g) in FORMS.items():
    for p in range(11):
        for q in range(11 - p):
            if p + q >= 4:
                rules[f'Pade [{p}/{q}] of {name}'] = lambda c, ch, f=f, g=g, p=p, q=q: g(pade(f(c[ch]), p, q))
    for p in range(-1, 7):
        for q in range(7):
            for r in range(7):
                if 7 <= p + q + r + 2 <= 10:
                    rules[f'differential [{p},{q},{r}] of {name}'] = lambda c, ch, f=f, g=g, o=(p, q, r): g(differential(f(c[ch]), *o))
for names in (('d', 'q'), ('d', 's'), ('d', 'mu'), ('d', 'q', 's'), ('d', 's', 'mu'), ('d', 'q', 's', 'mu')):
    for p in range(2, 9):
        for q in range(2, 11):
            if len(names) * (10 - p) >= q:
                rules[f"common denominator [{p}/{q}] of {','.join(names)}"] = lambda c, ch, o=(names, p, q): common(c, ch, *o)
scores = []
for name, rule in rules.items():
    counts = np.zeros((3, 6), int)
    for j, group in enumerate(SETS):
        for x in group:
            c = {k: np.array(v) * 2. ** K for k, v in x['coeff'].items()}
            ok = []
            for ch in 'dq':
                try:
                    ok.append(abs(rule(c, ch) / x['exact']['6'][ch] - 1) <= .2)
                except np.linalg.LinAlgError:
                    ok.append(False)
            counts[:, j] += [ok[0], ok[1], all(ok)]
    scores.append((name, counts))
size = np.array([len(s) for s in SETS])
print(len(rules), 'rules; instances within 20%, best by the smallest share over the six sets')
print('sets: rect dev, tilt dev, rect fresh, tilt fresh, rect aniso, tilt aniso, sizes', size.tolist())
for i, label in ((2, 'both responses'), (0, 'd alone'), (1, 'q alone')):
    print(label)
    for name, counts in sorted(scores, key=lambda s: (-(s[1][i] / size).min(), -(s[1][i] / size).mean()))[:4]:
        print('  ', counts[i].tolist(), name)
