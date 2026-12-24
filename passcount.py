"""One linear weight vector for 'd' on both clusters: fewest instances of dev.json outside 20%, counted on the worse
cluster (mixed-integer program, up to five minutes).  python passcount.py dev.json"""
import json
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

data = json.load(open(sys.argv[1]))
A = np.array([np.array(x['coeff']['d']) * 6. ** np.arange(11) / x['exact']['6']['d'] for x in data])
B, n, big = A / abs(A).max(0), len(A), 60.
tilt = np.array([[x['geom'] == 'tilt' for x in data]], float)
I, o = big * np.eye(n), np.zeros((n, 1))
G = np.block([[B, -I, o], [-B, -I, o], [np.zeros((1, 11)), tilt, -np.ones((1, 1))], [np.zeros((1, 11)), 1 - tilt, -np.ones((1, 1))]])
r = milp(np.r_[np.zeros(11 + n), 1.], constraints=LinearConstraint(G, -np.inf, np.r_[np.full(n, 1.2), np.full(n, -.8), 0, 0]),
         integrality=np.r_[np.zeros(11), np.ones(n), 0], options=dict(time_limit=300),
         bounds=Bounds(np.r_[np.full(11, -50.), np.zeros(n + 1)], np.r_[np.full(11, 50.), np.ones(n), n]))
e = abs(B @ r.x[:11] - 1)
print('inside 20%:', {g: f"{int(np.sum(e[tilt[0] == v] <= .2 + 1e-6))} of {int(np.sum(tilt[0] == v))}" for g, v in (('tilt', 1), ('rect', 0))},
      f' lower bound on the misses of the worse cluster: {r.mip_dual_bound:.2f}')
