"""Branch points of mu(U) at fixed density: <N> = n V and d<N>/dmu = 0 at the same complex U.
python branch.py   prints one point per cluster at t' = -.25, beta = 6, n = .875 and Pade [4/4], [5/5] there (2 minutes)."""
import numpy as np

from cluster import Cluster
from rules import pade

for geom, start in (('rect', .1 + 2j), ('tilt', -.1 + 1j)):
    c = Cluster(geom, -.25, 6., .875)
    N = c.numbers

    def f(x):
        U, v = x
        z = c.levels(c.spectrum(U), U, c.mu0 + c.nu * U)[1] * np.exp(N * v)
        return np.array([N @ z, N ** 2 @ z]) / abs(z).sum()

    def track(U):                                    # follow the root of <N> = nV from U = 0
        v = 0j
        for s in np.linspace(0, 1, 9)[1:]:
            z0 = c.levels(c.spectrum(s * U), s * U, c.mu0 + c.nu * s * U)[1]
            for _ in range(30):
                z = z0 * np.exp(N * v)
                v -= (N @ z) / (N ** 2 @ z)
        return v

    x = np.array([start * .95, track(start * .95)])
    for _ in range(12):
        y, J, h = f(x), np.zeros((2, 2), complex), 1e-5
        for j in range(2):
            J[:, j] = (f(x + h * np.eye(2)[j]) - f(x - h * np.eye(2)[j])) / (2 * h)
        step = np.linalg.solve(J, y)
        x = x - step * min(1, .3 / abs(step).max())
        if abs(step).max() < 1e-9:
            break
    a, e = c.coefficients(), c.exact(6.)
    print(f"{geom}: branch point U = {x[0]:.6f}, residual {abs(f(x)).max():.0e};  'd' at U = 6, relative error of Pade [4/4] "
          f"{pade(a['d'], 6., 4, 4) / e['d'] - 1:+.4f}, [5/5] {pade(a['d'], 6., 5, 5) / e['d'] - 1:+.4f}", flush=True)
