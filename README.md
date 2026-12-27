# A fixed rule that continues ten orders of an interaction series to U = 6t

Materials for the Physics Commons problem of the same name.

## Problem

Interaction series of a pair response are known to order 10 and are needed at a coupling several times beyond their radius of convergence. On clusters with eight sites both the coefficients and the answer are exact. We ask for one rule that gets the answer from the coefficients on **both** eight-site clusters, when every number in it that was fitted to exact values was fitted on the other cluster. The issue text has the conditions and the pass counts.

Hubbard model, hopping 1 along $x$ and $t_y$ along $y$, diagonal hopping $t'$, inverse temperature $\beta$, density $n$ held fixed at every $U$ (grand canonical, $\mu(U)$ tuned). Two clusters: `rect`, the 4×2 lattice with one hopping term per bond, and `tilt`, the square lattice with periods (2,2) and (−2,2). Responses per site, in units of $1/t$, with $A(\tau)=e^{\tau K}Ae^{-\tau K}$, $K=H-\mu N$:

| name | response | operator |
|---|---|---|
| `d` | $\frac1V\int_0^\beta d\tau\langle D(\tau)D^\dagger\rangle$ | $D^\dagger=\sum_k(\cos k_x-\cos k_y)\,c^\dagger_{k\uparrow}c^\dagger_{-k\downarrow}$ |
| `q` | the same | $D^\dagger=\sum_k\cos k_x\,c^\dagger_{k\uparrow}c^\dagger_{Q-k\downarrow}$, $Q=(0,\pi)$ |
| `s` | $\frac1V\int_0^\beta d\tau\langle M(\tau)M\rangle$ | $M=\sum_i(-1)^{x_i+y_i}(n_{i\uparrow}-n_{i\downarrow})/2$ |

`mu` is the chemical potential. Each of the four has a Taylor series $\sum_kc_kU^k$; the files hold $c_0,\dots,c_{10}$ and the exact values at $U=4$ and $6$.

## Files

- `dev.json`: 54 instances, both clusters, $t'\in\{-0.1,-0.2,-0.3\}$, $\beta\in\{4,6,8\}$, $n\in\{0.80,0.875,0.95\}$, $t_y=1$. The only file `train` is given.
- `fresh.json`: 12 instances per cluster with random parameters from seed 1, $t_y=1$. `aniso.json`: the same with random $t_y\in[0.7,0.9]$. Reviewers use other seeds.
- `cluster.py`: exact diagonalization in blocks of fixed momentum, spin and inversion; exact values; coefficients from traces on a circle in the complex $U$ plane.
- `make.py`: makes instances, also with random parameters.
- `rules.py`: truncation, Padé, quadratic approximants, three conformal maps. `score.py`: scores them on one file.
- `transfer.py`: **the test of this problem.** Calibrates on one cluster of the first file and tests on the other cluster of the second.
- `linear.py`, `passcount.py`: the best rule that is linear in the coefficients, by worst-case error (linear program) and by the number of instances within 20% (mixed-integer program).
- `scan_rules.py`: 918 more single rules: Padé and differential approximants of $f$, $1/f$, $\log f$, common denominators. `mapped_pade.py`: grid scan of all Padé types after a two-parameter map.
- `quadratic_scan.py`, `branch.py`: all quadratic approximants of orders 7 to 9; branch points of $\mu(U)$.
- `branch_map.py`: maps whose cuts are placed at the nearest root of a common denominator of `d`, `q`, `s` and `mu`.
- `check.py`: checks of the coefficients.
- `*.txt`: outputs of these programs.
- `log.md`, `trace/excerpts.md`: what was tried.

## Replay

```sh
python -m pip install numpy scipy                        # tested: Python 3.12, NumPy 2.5, SciPy 1.18
export OPENBLAS_NUM_THREADS=1
python transfer.py dev.json dev.json                     # the baseline tables, 1 minute each
python transfer.py dev.json fresh.json
python transfer.py dev.json aniso.json
python transfer.py dev.json fresh.json my_procedure.py   # your answer (append `noise` for the noise test)
python score.py dev.json; python linear.py dev.json; python passcount.py dev.json
python quadratic_scan.py; python scan_rules.py; python mapped_pade.py; python branch.py; python branch_map.py; python check.py dev.json
python make.py new.json random 2 24                      # 48 new instances, about an hour on one core
python make.py aniso2.json anisotropic 2 24
```

## Baseline

Number of instances with **both** pair responses within 20% at $U=6$, in brackets the numbers for `d` and `q` alone. "Fitted" means fitted on `dev.json` of the other cluster.

| rule | `tilt`, dev, of 27 | `tilt`, fresh, of 12 | `tilt`, aniso, of 12 | `rect`, dev, of 27 | `rect`, fresh, of 12 | `rect`, aniso, of 12 |
|---|---:|---:|---:|---:|---:|---:|
| Padé [3/4] | 4 (4, 26) | 2 (2, 12) | 0 (1, 2) | 26 (26, 27) | 12 (12, 12) | 12 (12, 12) |
| Padé [4/6] | 5 (5, 18) | 2 (2, 6) | 0 (0, 7) | 24 (25, 26) | 11 (12, 11) | 12 (12, 12) |
| Padé [5/5] | 2 (3, 18) | 0 (1, 7) | 0 (0, 2) | 14 (14, 23) | 9 (9, 11) | 4 (4, 12) |
| median of Padé types near the diagonal, orders 8 to 10 | 9 (9, 23) | 4 (5, 9) | 1 (4, 3) | 18 (18, 27) | 10 (11, 11) | 9 (9, 12) |
| quadratic approximant [2,3,4] | 12 (12, 26) | 4 (4, 12) | 1 (1, 8) | 24 (24, 27) | 10 (11, 11) | 9 (9, 12) |
| linear rule, no penalty, fitted | 1 (1, 8) | 1 (1, 3) | 0 (0, 2) | 2 (2, 20) | 0 (0, 7) | 0 (0, 11) |
| linear rule, penalty 0.1, fitted | 3 (4, 20) | 0 (0, 10) | 0 (0, 11) | 0 (0, 11) | 0 (0, 3) | 0 (0, 11) |
| map for cuts along the imaginary axis, width fitted | 0 (0, 7) | 0 (1, 1) | 0 (0, 3) | 0 (0, 19) | 0 (0, 7) | 0 (0, 11) |
| map for a cut on the negative axis, width fitted | 0 (0, 10) | 0 (1, 3) | 0 (0, 0) | 7 (7, 18) | 2 (2, 7) | 3 (3, 11) |
| Euler map, width fitted | 0 (1, 6) | 0 (0, 2) | 0 (1, 2) | 3 (3, 24) | 1 (1, 11) | 1 (1, 12) |
| constant times $c_0$, fitted | 0 (0, 24) | 0 (0, 12) | 0 (0, 12) | 0 (0, 25) | 0 (0, 12) | 0 (0, 12) |

**The difficulty is `d` on `tilt`.** `q` is easy: one constant times $c_0$, fitted on the other cluster, brings it within 20% in 97 of the 102 instances. For `d` the same rule never works, Padé [3/4] nearly solves `rect`, and nothing we tried comes near a pass on `tilt`. The quadratic approximant was picked as the best on `tilt` of 91 types, by its scores on `dev.json` (`quadratic_scan.py`).

**Linear rules.** One weight vector for all instances: every truncation and every conformal map, Euler or Borel sum with parameters fixed in advance. Fitted to all 54 instances of `dev.json` at once, at most 24 of 27 on the worse cluster can be brought within 20% for `d` alone (`passcount.py`), and the least worst-case error is 26.2% for `d` and 8.2% for `q` (`linear.py`). On one cluster alone the worst-case errors are 2.7% and 1.0% (`rect`) and 11.3% and 3.9% (`tilt`). So such rules nearly fit both clusters when they see both, and fail on the cluster they have not seen. The programs run in floating point.

## License

The author’s original code, text, data and agent trajectories in this revision are licensed under a [custom license based on MITNC-1.1](LICENSE). It explicitly excludes **Anthropic, PBC**, Anthropic Ireland, Limited and their Controlled Group, including for training and evaluating Claude. Independent users retain the limited inference exception in Section 2(d). Third-party materials retain their own terms. Earlier grants and Physics Commons submission terms remain unchanged.
