# Log

23 and 24 December 2026, times US Eastern.

- **10:05** Question. Interaction series of the doped Hubbard model reach order 8 to 10 in published work, and at U ≥ 6t the result depends on the resummation. On eight sites the coefficients and the answer are both exact. Is there a rule that works on both eight-site clusters without being fitted to the one it is tested on?
- **10:10** `cluster.py`. Compared with our earlier separate calculation at t′ = −0.25, β = 6, n = 0.875: exact responses at U = 6 agree to 10⁻¹¹ relative or better, coefficients of `rect` to 2×10⁻¹⁰.
- **10:15** First set of 54 instances, coefficients from the circle |U| = 1.4 with 44 points.
- **10:50** `check.py` rejects that set: on `tilt` at β = 8, n = 0.80 the coefficients fail against a second circle and the free-electron bubble (4.6×10⁻⁴). Rounding: the traces on a wide circle cancel over many digits. Radii 0.3, 0.5 and 0.8 agree with each other. All instances were made again with radius 0.5 and 32 points. `check_dev.txt` holds the checks of the new set.
- **10:55** Known rules. An ordinary Padé [3/4] or [4/6] nearly solves `rect` and fails on `tilt`. Conformal maps with one width fail in both directions.
- **11:10** Linear program. One weight vector for both clusters leaves 26% worst-case error in `d`, even in sample. Conformal maps of fixed width belong to this class.
- **11:20** `branch.py`. Branch points of μ(U) at |U| = 2.03 (`rect`) and 1.04 (`tilt`).
- **11:25** Better rules for `tilt`. Medians over Padé types: up to 33%. Padé of the logarithmic derivative, integrated: up to 33%. Quadratic approximants, all 91 types of orders 7 to 9 (`quadratic_scan.py`): the best on `tilt`, [2,3,4], gives 44% there and 89% on `rect`. It was picked after seeing these numbers; on `fresh.json` it gives 33% and 83%.
- **12:10** An independent review found that eleven weights fitted to `tilt` and typed into the rule, with a switch on $c_1$ of `d` (zero on `tilt`), pass the first version of the test. Three changes: fitted numbers must come from `train`, nothing may tell the clusters apart, and a second test set has different hopping along x and y. On that set (`aniso.json`) the switched rule gets 0 of 12 on `tilt`.
- **12:15** `passcount.py`. Linear rules fitted to both clusters at once reach 24 of 27 on the worse cluster for `d`, just below a pass.
- **13:00** A second review found that `q` alone is nearly solved by Padé [3/4] at $t_y=1$. The tables now show `d` and `q` separately, and the partial item asks for `d`.
- **13:10** `scan_rules.py` and `mapped_pade.py`, after scans by the reviewer. No single rule of these families comes near a pass for `d` on `tilt`.
- **24 December, 10:28** `branch_map.py`. The cuts of a map are placed at a fitted multiple of the nearest root of a common denominator of `d`, `q`, `s` and `mu`, for the response or its logarithm. From `tilt` to `rect` the best version gets 26 of 27, from `rect` to `tilt` at most 4 of 27. With the factor fitted to `tilt` itself it gets at most 7 of 27.
- **24 December, 10:42** A third review passed the problem. It repeated the zeroth and first coefficients of all 102 instances with its own code and tried 225 more rules for `d`: at most 10 of 27 on `tilt`. Conventions were added for singular approximants and for the noise test.
- **Not tried.** Subtracting the branch points, cuts whose directions follow the singularities, self-consistent changes of the expansion variable, other starting points of the series.
