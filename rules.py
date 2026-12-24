"""Known rules. Each takes the coefficients c[0..10] of one response (and U) and returns an estimate at U."""
import numpy as np

K = np.arange(11)


def truncated(c, U):
    return c @ U ** K


def pade(c, U, p, q):
    a = c * 2. ** K                                          # scaled variable U / 2
    i = np.arange(p + 1, p + q + 1)
    m = i[:, None] - np.arange(1, q + 1)
    b = np.r_[1., np.linalg.solve(np.where(m >= 0, a[np.maximum(m, 0)], 0.), -a[i])] if q else np.ones(1)
    num = np.convolve(a[:p + q + 1], b)[:p + 1]
    return np.polyval(num[::-1], U / 2) / np.polyval(b[::-1], U / 2)


def compose(c, u):
    """sum_k c_k u(w)^k cut after w^10; u holds the Taylor coefficients of U(w), u[0] = 0."""
    out, power = np.zeros(11), np.eye(11)[0]
    for x in c:
        out += x * power
        power = np.convolve(power, u)[:11]
    return out


def imaginary_cuts(c, U, a):
    """U = 2 a w / (1 - w^2): plane cut along the imaginary axis beyond +-i a."""
    u = np.where(K % 2 == 1, 2. * a, 0.)
    return compose(c, u) @ (U / (a + np.hypot(a, U))) ** K


def negative_cut(c, U, a):
    """U = 4 a w / (1 - w)^2: plane cut along U < -a."""
    s = np.sqrt(1 + U / a)
    return compose(c, 4. * a * K) @ ((s - 1) / (s + 1)) ** K


def euler(c, U, a):
    """U = a w / (1 - w): singularities assumed at Re U < -a / 2."""
    return compose(c, np.where(K > 0, a, 0.)) @ (U / (U + a)) ** K


def quadratic(c, U, p, q, r, steps=300):
    """P + Q f + R f^2 = O(U^(p+q+r+2)) with degrees p, q, r and R(0) = 1; the root that starts at c_0 is followed to U."""
    a = c * 2. ** K
    b, n = np.convolve(a, a)[:11], p + q + r + 2
    m, j = np.zeros((n, n)), 0
    for col, top, first in ((np.eye(11)[0], p, 0), (a, q, 0), (b, r, 1)):
        for i in range(first, top + 1):
            m[i:, j] = col[:n - i]
            j += 1
    x = np.linalg.lstsq(m, -b[:n], rcond=1e-13)[0]
    P, Q, R = x[:p + 1], x[p + 1:p + q + 2], np.r_[1., x[p + q + 2:]]
    t = np.linspace(0, U / 2, steps + 1)[1:]
    A, B, C = (np.polyval(v[::-1], t) for v in (R, Q, P))
    d = np.sqrt(B * B - 4 * A * C + 0j)
    y = complex(a[0])
    for u, v in zip(((-B + d) / (2 * A)).tolist(), ((-B - d) / (2 * A)).tolist()):
        y = u if abs(u - y) < abs(v - y) else v
    return y.real


def median_pade(c, U, low=8, spread=2):
    """Median of the Pade types with p + q >= low and |p - q| <= spread that lie between 0 and 3 c_0."""
    y = np.array([pade(c, U, p, q) for p in range(11) for q in range(11) if low <= p + q <= 10 and abs(p - q) <= spread])
    ok = y[(y > 0) & (y < 3 * c[0])]
    return np.median(ok if len(ok) else y)


def multiple(c, U, a):
    return a * c[0]


def one_pole(c, U, a):
    return c[0] / (1 + a * U)


def smallest_change(rule, grid):
    """Pick the map parameter where the estimate depends on it least, from the coefficients alone."""
    def f(c, U):
        y = np.array([rule(c, U, a) for a in grid])
        slope = abs(np.diff(y)) / np.diff(np.log(grid)) / np.maximum(abs(y[1:] + y[:-1]) / 2, 1e-300)
        j = np.argmin(slope)
        return (y[j] + y[j + 1]) / 2
    return f


GRID = np.geomspace(.3, 12., 60)
RULES = {'truncated': truncated}
for p, q in ((5, 5), (4, 5), (5, 4), (4, 4), (3, 6), (4, 6), (3, 7), (6, 4), (0, 2), (1, 2), (2, 2), (2, 3), (3, 3), (3, 4)):
    RULES[f'Pade {p}/{q}'] = lambda c, U, p=p, q=q: pade(c, U, p, q)
RULES['median of Pade types'] = median_pade
for p, q, r in ((2, 3, 4), (3, 3, 3), (2, 3, 3), (1, 2, 3)):
    RULES[f'quadratic {p},{q},{r}'] = lambda c, U, p=p, q=q, r=r: quadratic(c, U, p, q, r)
for name, f in (('imaginary cuts', imaginary_cuts), ('negative cut', negative_cut), ('Euler', euler)):
    for a in (1., 1.5, 2., 3., 5., 8.):
        RULES[f'{name} a={a:g}'] = lambda c, U, f=f, a=a: f(c, U, a)
    RULES[f'{name}, least sensitive a'] = smallest_change(f, GRID)
