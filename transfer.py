"""The test of this problem: calibrate a rule on one cluster of TRAIN, test it on the other cluster of TEST.

python transfer.py TRAIN.json TEST.json [my_procedure.py [noise]]     noise: add the test with 1% noise, 100 draws

my_procedure.py must define train(instances) -> rule. Each training instance is a dict with 'coeff' and 'exact' only.
rule(coeff, channel, U): coeff is a dict of the coefficient arrays (mu, s, d, q; orders 0..10), channel is 'd' or 'q'.
A rule without calibration ignores the instances."""
import importlib.util
import json
import sys

import numpy as np
from scipy.optimize import linprog

from rules import euler, imaginary_cuts, multiple, negative_cut, median_pade, one_pole, pade, quadratic
from score import U, errors, report

SCALE = 6. ** np.arange(11)


def linear(ridge):
    """Weights w minimizing the worst relative error over the training set plus ridge * sum |w_k| max_i |term_ik|."""
    def train(data):
        w = {}
        for ch in 'dq':
            A = np.array([np.array(x['coeff'][ch]) * SCALE / x['exact']['6'][ch] for x in data])
            s = abs(A).max(0)
            s[s < 1e-9] = np.inf                             # c_1 of 'd' vanishes on 'tilt'
            B, n, one = A / s, len(A), np.ones((len(A), 1))
            r = linprog(np.r_[np.full(22, ridge), 1.], A_ub=np.block([[B, -B, -one], [-B, B, -one]]),
                        b_ub=np.r_[np.ones(n), -np.ones(n)], bounds=[(0, None)] * 23, method='highs')
            w[ch] = (r.x[:11] - r.x[11:22]) / s * SCALE
        return lambda coeff, ch, U: w[ch] @ coeff[ch]
    return train


def one_parameter(f, grid=np.geomspace(.02, 12., 160)):
    """The map parameter with the smallest median error on the training set, one value per channel."""
    def train(data):
        a = {ch: min(grid, key=lambda a: np.median([abs(f(np.array(x['coeff'][ch]), U, a) / x['exact']['6'][ch] - 1) for x in data]))
             for ch in 'dq'}
        return lambda coeff, ch, U: f(coeff[ch], U, a[ch])
    return train


PROCEDURES = {'a c0, fitted a': one_parameter(multiple), 'c0 / (1 + a U), fitted a': one_parameter(one_pole),
              'linear, no penalty': linear(0.), 'linear, penalty 1e-4': linear(1e-4), 'linear, penalty 1e-2': linear(1e-2),
              'linear, penalty 0.1': linear(.1), 'imaginary cuts, fitted a': one_parameter(imaginary_cuts),
              'negative cut, fitted a': one_parameter(negative_cut), 'Euler, fitted a': one_parameter(euler),
              'Pade 4/6 (no calibration)': lambda data: lambda c, ch, U: pade(c[ch], U, 4, 6),
              'Pade 4/5 (no calibration)': lambda data: lambda c, ch, U: pade(c[ch], U, 4, 5),
              'Pade 3/4 (no calibration)': lambda data: lambda c, ch, U: pade(c[ch], U, 3, 4),
              'Pade 5/5 (no calibration)': lambda data: lambda c, ch, U: pade(c[ch], U, 5, 5),
              'median of Pade types (no calibration)': lambda data: lambda c, ch, U: median_pade(c[ch], U),
              'quadratic 2,3,4 (no calibration)': lambda data: lambda c, ch, U: quadratic(c[ch], U, 2, 3, 4)}

if __name__ == '__main__':
    known, new = (json.load(open(f)) for f in sys.argv[1:3])
    if len(sys.argv) > 3:
        spec = importlib.util.spec_from_file_location('mine', sys.argv[3])
        mine = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mine)
        PROCEDURES = {sys.argv[3]: mine.train}
    for name, train in PROCEDURES.items():
        print(name)
        for a, b in (('rect', 'tilt'), ('tilt', 'rect')):
            rule = train([dict(coeff=x['coeff'], exact=x['exact']) for x in known if x['geom'] == a])
            report(f'  {a} -> {b}', rule, [x for x in new if x['geom'] == b], noise=len(sys.argv) != 4)
