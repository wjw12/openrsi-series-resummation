# Drafting excerpts (redacted)

Reviewed excerpts of the agent run that drafted this problem (Pi coding agent, Claude Opus 5.6), 23 and 24 December 2026, times in US Eastern. Local paths and scheduler output are removed. Commands run from the materials folder.

**10:20 · First look at the known rules, 17 instances of `rect`.** A map for cuts along the imaginary axis with width 1 got all 17 within 20%. This looked like a solution until the second cluster was done:

```
imaginary cuts a=1      (rect, 17 instances)   within 20%: 100%   median error 0.107
imaginary cuts a=1      (tilt, 22 instances)   within 20%:   0%   median error 3.23
```

**10:50 · The first coefficients were wrong for the coldest `tilt` instances.** `check.py` compared circles of radius 1.4 and 1.0:

```
tilt -0.1 8.0 0.8 second circle: largest change of c_k 6^k relative to the largest term {'d': 1.2, 'q': 0.6, 's': 3.2}
   d: c0 - bubble 4.6e-04, c1 + (vertex)^2 -1.5e-04
```

Radii 0.3, 0.5 (32 and 44 points) and 0.8 agree to nine digits. The set was made again with radius 0.5:

```
tilt -0.1 8.0 0.8 second circle: largest change of c_k 6^k relative to the largest term {'d': 1.5e-09, 'q': 1.3e-09, 's': 3.9e-09}
   d: c0 - bubble 8.0e-15, c1 + (vertex)^2 4.1e-15
```

**11:12 · Calibration on the other cluster** (`transfer_dev.txt`).

```
Pade 3/4 (no calibration)
  rect -> tilt    within 20%:  15%   median error    0.405
  tilt -> rect    within 20%:  96%   median error   0.0298
```

**11:15 · Linear program** (`linear_dev.txt`).

```
both  d: 54 instances, least worst-case error 0.2617
both  q: 54 instances, least worst-case error 0.0821
```

**11:18 · Branch points** (`branch.txt`).

```
rect: branch point U = 0.136340+2.020749j, residual 1e-13
tilt: branch point U = -0.146081+1.031281j, residual 4e-13
```

**11:22 · More rules** to see whether the problem is easy. Medians of Padé types, Padé approximants of the logarithmic derivative and quadratic approximants. The best on `tilt` of 91 quadratic types reaches 44%.

**12:05 · Review.** A separate session tried to break the problem and passed the first version of the test with fitted weights and a switch between the clusters. After the change of the test, the same file:

```
rect -> tilt (aniso.json)    within 20%:  0 of 12 (  0%)   median error     0.86
tilt -> rect (aniso.json)    within 20%: 12 of 12 (100%)   median error   0.0739
```

**24 December, 10:28 · Cuts placed at the singularity found from the series** (`branch_map.txt`).

```
map from the common denominator, orders to 10, rect -> tilt, factor 0.67:  dev 2 of 27 (2, 25)  fresh 1 of 12 (1, 10)  aniso 0 of 12 (0, 2)
map from the common denominator, orders to 10, tilt -> rect, factor 0.60:  dev 26 of 27 (26, 27)  fresh 12 of 12 (12, 12)  aniso 11 of 12 (11, 12)
```

The position of the nearest singularity does not explain the failure on `tilt`: with the factor fitted to `tilt` itself at most 7 of 27 instances count.
