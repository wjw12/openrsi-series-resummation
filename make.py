"""Instances of the benchmark: exact responses and series coefficients. About a minute each on one core. Resumable;
several copies of the same command share the work.

python make.py dev.json                        the 54 development instances
python make.py FILE random SEED COUNT          COUNT random instances per cluster, t' in [-.3, -.1], B in [4, 8], n in [.8, .95]
python make.py FILE anisotropic SEED COUNT     the same with a random hopping ty in [.7, .9] along y
python make.py FILE geom tp B n [geom tp B n]...
"""
import fcntl
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

from cluster import Cluster

DEV = list(product(('rect', 'tilt'), (-.1, -.2, -.3), (4., 6., 8.), (.80, .875, .95)))


def instance(geom, tp, B, n, ty=1., r=.5, L=32):
    c = Cluster(geom, tp, B, n, ty)
    coeff = c.coefficients(10, r, L)
    return dict(geom=geom, tp=tp, B=B, n=n, ty=ty, exact={str(U): c.exact(U) for U in (4, 6)},
                coeff={k: v.tolist() for k, v in coeff.items()}, density_residual=c.density_residual)


def main():
    path = Path(sys.argv[1])
    if sys.argv[2:3] in (['random'], ['anisotropic']):
        rng = np.random.default_rng(int(sys.argv[3]))
        k = 3 if sys.argv[2] == 'random' else 4
        todo = [(g, *(float(round(x, 3)) for x in rng.uniform((-.3, 4., .8, .7)[:k], (-.1, 8., .95, .9)[:k])))
                for _ in range(int(sys.argv[4])) for g in ('rect', 'tilt')]
    else:
        todo = [(g, float(a), float(b), float(c)) for g, a, b, c in zip(*[iter(sys.argv[2:])] * 4)] or DEV
    claims = path.with_suffix('.parts')
    claims.mkdir(exist_ok=True)
    for x in todo:
        part = claims / ('_'.join(map(str, x)) + '.json')
        with open(str(part) + '.lock', 'w') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not part.exists():
                part.write_text(json.dumps(instance(*x)))
                print(*x, flush=True)
    parts = [claims / ('_'.join(map(str, x)) + '.json') for x in todo]
    if all(p.exists() for p in parts):
        path.write_text('[\n' + ',\n'.join(p.read_text() for p in parts) + '\n]\n')


if __name__ == '__main__':
    main()
