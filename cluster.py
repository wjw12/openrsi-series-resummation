"""Exact fixed-density interaction series of the eight-site Hubbard clusters.

H = -t sum_<ij>s (c+_is c_js + h.c.) - t' sum_<<ij>>s (c+_is c_js + h.c.) + U sum_i n_iu n_id - mu N,  t = 1.
Momentum index k = a + 4 b on V = 8 sites:
  'rect'  4x2 lattice:                       kx = a pi/2,  ky = b pi
  'tilt'  periods (2,2) and (-2,2):          kx = a pi/2,  ky = (a + 2 b) pi/2
Every directed neighbour bond is kept, so on 'rect' the two y neighbours of a site coincide and one hopping term per
bond gives -cos ky (not -2 cos ky) and +cos kx cos ky (not 2 cos kx cos ky) for t'.
A hopping ty along y other than 1 multiplies the cos ky term.
"""
from functools import lru_cache
from itertools import product
from math import factorial

import numpy as np
from scipy import sparse as sp
from scipy.linalg import eig, eigh, inv
from scipy.optimize import brentq
from scipy.special import expit

V = 8
ADD = [[((k + p) % 4) + 4 * ((k // 4) ^ (p // 4)) for k in range(V)] for p in range(V)]
NEG = [(-k) % 4 + 4 * (k // 4) for k in range(V)]
COUNT = [x.bit_count() for x in range(256)]
PAIR_Q = 4                         # momentum index of (0, pi)


def toggle(m, i):
    return m ^ (1 << i), (-1) ** COUNT[m & ((1 << i) - 1)]


@lru_cache(None)
def dispersion_parts(geom):
    a, b = np.arange(V) % 4, np.arange(V) // 4
    cos = np.array([1., 0., -1., 0.])
    tilt = geom == 'tilt'
    cx, cy = cos[a], cos[((a if tilt else 0) + 2 * b) % 4]
    return cx, cy, tilt


def tables():
    hop, cre, inversion, blocks = {}, {}, {}, {}
    for m in range(256):
        occ = [k for k in range(V) if m >> k & 1]
        p = 0
        for k in occ:
            p = ADD[p][k]
        blocks.setdefault((len(occ), p), []).append(m)
        w, f = 0, 1
        for k in reversed(occ):
            w, sign = toggle(w, NEG[k])
            f *= sign
        inversion[m] = w, f
        for q in range(V):
            cre[m, q] = None if q in occ else toggle(m, q)
            terms = hop[m, q] = []
            for k in occ:
                j = ADD[k][q]
                w, f = toggle(m, k)
                if not (w >> j & 1):
                    b, g = toggle(w, j)
                    terms.append((b, f * g))
    sectors = {}
    for (u, p), ups in blocks.items():
        for (d, q), dns in blocks.items():
            if u >= d:
                sec = sectors.setdefault((u, d, ADD[p][q]), {})
                for x, y in product(ups, dns):
                    sec[x, y] = len(sec)
    return hop, cre, inversion, sectors


HOP, CRE, INV, SECTORS = tables()


def flip(a, b):
    rows, vals = [], []
    for x, y in a:
        (w, f), (z, g) = INV[x], INV[y]
        rows.append(b[w, z])
        vals.append(f * g)
    return sp.csr_matrix((vals, (rows, np.arange(len(a)))), shape=(len(b), len(a)))


def operator(channel, a, b, form=None, spin_q=None):
    row, col, weight = [], [], []
    for (x, y), j in a.items():
        def add(w, z, f):
            row.append(b[w, z]); col.append(j); weight.append(f)
        if channel == 'U':
            for q in range(V):
                for (w, f), (z, g) in product(HOP[x, q], HOP[y, NEG[q]]):
                    add(w, z, f * g / V)
        elif channel == 'pair':              # sum_k form(k) c+_{k,up} c+_{Q-k,down}
            f_k, q = form
            for k in range(V):
                r, t = CRE[x, k], CRE[y, ADD[q][NEG[k]]]
                if r and t and f_k[k]:
                    add(r[0], t[0], r[1] * t[1] * f_k[k] * (-1) ** COUNT[x])
        elif channel == 'spin':
            for w, f in HOP[x, spin_q]:
                add(w, y, f / 2)
            for z, g in HOP[y, spin_q]:
                add(x, z, -g / 2)
        else:                                # 'raise' (S+) and 'plus' (S+ at momentum spin_q)
            for k in range(V):
                r = CRE[x, ADD[k][spin_q if channel == 'plus' else 0]]
                if r and y >> k & 1:
                    z, g = toggle(y, k)
                    add(r[0], z, r[1] * g * (-1) ** COUNT[x])
    return sp.csr_matrix((weight, (row, col)), shape=(len(b), len(a)), dtype=float)


def highest(n, plus, invert):
    """Orthonormal basis of the states with S = S^z, split by inversion where the momentum allows it."""
    h = plus.T @ plus if plus is not None else sp.csr_matrix((n, n))
    for parity in ((1, -1) if invert is not None else (0,)):
        a = h if parity == 0 else h + sp.eye(n) - parity * invert
        e, t = eigh(a.toarray(), driver='evd')
        t = t[:, e < .5]
        if t.shape[1]:
            yield parity, t


class Geometry:
    """Blocks of the hopping, diagonal-hopping and interaction terms and the response operators between them."""

    def __init__(self, geom):
        cx, cy, tilt = dispersion_parts(geom)
        self.geom = geom
        two = 2 if tilt else 1
        self.eps = np.array([-2 * cx, -two * cy, -2 * two * cx * cy])     # x hopping, y hopping, diagonal hopping
        spin_q = 2 if tilt else 6                                          # (pi, pi)
        assert np.isclose(cx[spin_q], -1) and np.isclose(cy[spin_q], -1)
        assert np.isclose(cx[PAIR_Q], 1) and np.isclose(cy[PAIR_Q], -1)
        forms = dict(d=(cx - cy, 0), q=(cx, PAIR_Q))
        self.blocks, self.links, self.alias, basis = {}, [], {}, {}
        for (u, d, k), states in sorted(SECTORS.items()):
            if k > NEG[k]:
                continue
            other = SECTORS.get((u + 1, d - 1, k))
            plus = operator('raise', states, other) if other else None
            invert = flip(states, states) if k == NEG[k] else None
            occ = np.array([[(x >> j & 1) + (y >> j & 1) for j in range(V)] for x, y in states], float)
            hu = operator('U', states, states)
            for p, t in highest(len(states), plus, invert):
                label = u, d, k, p
                basis[label], self.alias[label] = t, label
                parts = [t.T @ ((occ @ e)[:, None] * t) for e in self.eps] + [t.T @ (hu @ t)]
                self.blocks[label] = [(m + m.T) / 2 for m in parts]
                if k != NEG[k]:
                    partner = u, d, NEG[k], p
                    basis[partner] = flip(states, SECTORS[partner[:3]]) @ t
                    self.alias[partner] = label
        for key, t in basis.items():
            u, d, k, p = key
            if k > NEG[k]:
                continue                                     # its inversion partner is counted with weight 2
            l, sym = u - d, 1 if k == NEG[k] else 2
            targets = [('d', (u + 1, d + 1, k, p), l + 1), ('q', (u + 1, d + 1, ADD[k][PAIR_Q], p), l + 1),
                       ('plus', (u + 1, d - 1, ADD[k][spin_q], p), (l + 3) / 3)]
            if l:
                targets.append(('spin', (u, d, ADD[k][spin_q], p), (l + 1) * (l + 2) / (3 * l)))
            for ch, dest, mult in targets:
                if dest not in basis:
                    continue
                if ch in forms:
                    mat, kind = operator('pair', SECTORS[key[:3]], SECTORS[dest[:3]], form=forms[ch]), ch
                else:
                    mat, kind = operator(ch, SECTORS[key[:3]], SECTORS[dest[:3]], spin_q=spin_q), 's'
                self.links.append((kind, key, self.alias[dest], basis[dest].T @ (mat @ t), mult * sym))
        assert sum((u - d + 1) * t.shape[1] for (u, d, _, _), t in basis.items()) == 4 ** V


@lru_cache(None)
def geometry(geom):
    return Geometry(geom)


MOMENTS = 24
MONO = np.array([[int((j + k) % 2 == 0) / (factorial(j) * (j + k + 1)) for k in range(28)] for j in range(MOMENTS + 1)])


def moments(a, b, amp, m):
    """int_0^1 dx exp(-(1-x) b - x a) (2x-1)^j / j!, summed with amp[b, a], j = 0..m."""
    delta = (a[None, :] - b[:, None]).ravel()
    x, y = np.exp(-a), np.exp(-b)
    near = abs(delta) < 4.
    result = np.zeros(m + 1, complex)
    if (~near).any():
        far = ~near
        t = 1. / delta[far]
        s = np.broadcast_to(x[None, :], amp.shape).ravel()[far]
        r = np.broadcast_to(y[:, None], amp.shape).ravel()[far]
        weight, u = amp.ravel()[far], 0.
        for j in range(m + 1):
            u = t * ((r - (-1) ** j * s) / factorial(j) - 2 * u)
            result[j] = weight @ u
    if near.any():
        t = delta[near] * .5
        weight = (np.exp(-.5 * (a[None, :] + b[:, None])) * amp).ravel()[near]
        g = np.empty(28, complex)
        for k in range(28):
            g[k] = weight.sum()
            weight = weight * t / (k + 1)
        result += MONO[:m + 1] @ g
    return result


class Cluster:
    """One instance: geometry, t', inverse temperature B, density n per site, hopping ty along y."""

    def __init__(self, geom, tp, B, n, ty=1.):
        self.g, self.t, self.B, self.nu = geometry(geom), np.array([1., ty, tp]), B, n / 2
        self.eps = self.t @ self.g.eps
        self.mu0 = brentq(lambda x: expit(B * (x - self.eps)).mean() - self.nu, -12., 12., xtol=1e-14)
        self.logz0 = 2 * np.logaddexp(0, B * (self.mu0 - self.eps)).sum()
        self.n0 = 2 * V * self.nu                            # electron number held fixed
        self.numbers = np.arange(17) - self.n0

    def spectrum(self, U):
        out = {}
        for key, (hx, hy, hd, v) in self.g.blocks.items():
            a = hx + self.t[1] * hy + self.t[2] * hd + U * v
            if np.iscomplexobj(U):
                e, t = eig(a, check_finite=False)
                w = inv(t, check_finite=False)
                assert np.max(abs(a @ t - e * t)) < 1e-9 and np.linalg.norm(w, 1) * np.linalg.norm(t, 1) < 1e9
            else:
                e, t = eigh(a, driver='evd', check_finite=False)
                w = t.T
            out[key] = e, t, w
        return out

    def levels(self, spec, U, mu):
        # Constants divided out: free Z, the Hartree shift, exp(n0 v) with v = B (mu - mu0 - nu U).
        shift = self.logz0 + self.B * V * self.nu ** 2 * U + self.n0 * self.B * (mu - self.mu0 - self.nu * U)
        en, z = {}, np.zeros(17, complex)
        for key, (e, _, _) in spec.items():
            u, d, k, _ = key
            en[key] = t = self.B * (e - mu * (u + d)) + shift
            z[u + d] += (u - d + 1) * (1 if k == NEG[k] else 2) * np.exp(-t).sum()
        return en, z

    def values(self, U, mu, m, spec=None):
        """Rows: z; s; d moments 0..m; q moments 0..m. Columns: electron number of the lower state."""
        spec = spec or self.spectrum(U)
        en, z = self.levels(spec, U, mu)
        out = np.zeros((2 + 2 * (m + 1), 17), complex)
        out[0] = z
        for ch, left, right, src, mult in self.g.links:
            _, t, w = spec[left]
            _, s, v = spec[right]
            amp = (v @ src @ t) * (w @ src.T @ s).T
            f = self.B * mult / V * moments(en[left], en[right], amp, 0 if ch == 's' else m)
            n = left[0] + left[1]
            if ch == 's':
                out[1, n] += f[0]
            else:
                out[2 + (m + 1) * (ch == 'q'):][:m + 1, n] += f
        return out

    def exact(self, U):
        spec = self.spectrum(float(U))
        e = np.concatenate([x for x, _, _ in spec.values()])
        n = np.concatenate([np.full(len(x), key[0] + key[1]) for key, (x, _, _) in spec.items()])
        g = np.concatenate([np.full(len(x), (key[0] - key[1] + 1) * (1 if key[2] == NEG[key[2]] else 2))
                            for key, (x, _, _) in spec.items()])
        def excess(mu):
            a = -self.B * (e - mu * n)
            w = g * np.exp(a - a.max())
            return w @ n / w.sum() - self.n0
        mu = brentq(excess, -20., 20. + U, xtol=1e-14)
        z, s, d, q = self.values(U, mu, 0, spec).real
        return dict(mu=float(mu), s=float(s.sum() / z.sum()), d=float(d.sum() / z.sum()), q=float(q.sum() / z.sum()))

    def coefficients(self, order=10, r=.5, L=32):
        """Taylor coefficients in U at fixed density, from values on the circle |U| = r (order must be even)."""
        LD, m = np.longdouble, order // 2
        J, N = np.arange(order + 1, dtype=LD), np.asarray(self.numbers, dtype=LD)

        def mul(a, b): return np.convolve(a, b)[:order + 1]

        def div(a, b):
            a = a.copy()
            for j in range(len(a)):
                a[j] /= b[0]
                a[j + 1:] -= a[j] * b[1:len(a) - j]
            return a

        def fugacity(v, q):
            out = np.ones((len(q), order + 1), dtype=LD)
            for j in range(1, order + 1):
                out[:, j] = q * (out[:, j - 1::-1] @ (J[1:j + 1] * v[1:j + 1])) / j
            return out

        def compose(c, v, q): return np.sum([mul(a, b) for a, b in zip(c, fugacity(v, q))], axis=0)

        vals = []
        for j in range(L // 2):                              # conjugate points give the other half
            U = r * np.exp(1j * np.pi * (2 * j + 1) / L)
            vals.append(self.values(U, self.mu0 + self.nu * U, m))
        angle = (2 * np.arange(L // 2, dtype=LD) + 1) * np.arccos(LD(-1)) / L
        a = np.exp(-1j * angle[:, None] * J) / (L // 2) / LD(r) ** J
        raw = np.tensordot(np.asarray(vals, dtype=np.clongdouble), a, axes=(0, 0)).real
        c = raw[0] * N[:, None]
        var, v = c[:, 0] @ N, np.zeros(order + 1, dtype=LD)
        for j in range(2, order + 1):                        # tune mu order by order so that <N> stays n0
            v[j] = -compose(c, v, N)[j] / var
        z = compose(raw[0], v, N)
        out = dict(s=div(compose(raw[1], v, N), z))
        for ch, first in (('d', 2), ('q', 3 + m)):
            acc = np.zeros(order + 1, dtype=LD)
            for col in raw[first:first + m + 1][::-1]:
                acc = mul(v, acc) + compose(col, v, N + 1)
            out[ch] = div(acc, z)
        mu = v / self.B
        mu[0] += self.mu0
        mu[1] += self.nu
        out['mu'] = mu
        self.density_residual = float(np.max(abs(compose(c, v, N))))
        return {k: x.astype(float) for k, x in out.items()}
