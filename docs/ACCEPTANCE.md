# Ensemble statistics acceptance suite

Numerical acceptance for the ensemble field viewport. The suite generates
sample groups with **known** quantiles and exceedance probabilities, then
checks that the numbers behind the colours are correct — it never accepts a
heatmap merely because it looks smooth.

## Where to run it from

### Graphical entry point (primary)

Everything below is reachable from the running viewport (`npm run dev`, then
the printed URL). The command line is only an auxiliary harness for CI.

1. Start the app and open the viewport.
2. In the left panel use **Import JSON** to load one of the generated
   acceptance ensembles from `test-results/e2e-fixtures/` (the Playwright
   global setup writes them on the first e2e run), or any file produced by the
   adversarial CLI (`*.ensemble.json`).
3. In section **2 Statistic** manually pick **Quantile** or **Threshold
   fraction**, set the threshold, and choose the side (`fraction ≥ t` /
   `fraction < t`).
4. In section **3 Coverage & support** raise **min coverage** / **min support**
   to make partial-support voxels render as the amber **undetermined** region.
5. Use the **Point inspector** (section E) to read the exact per-voxel support,
   coverage, effective n and every member value. Missing members are flagged;
   legitimate zeros are listed as ordinary values.

Probability distributions and the undetermined region are computed by the
kernel from the raw member values. When an input is invalid the interface
shows the error in a red banner and a `kernel error` status pill while keeping
the last good field on screen — the viewport never fabricates a result.

### Command line (auxiliary only)

```bash
npm test                  # vitest unit + numerical-contract tests (includes the suite)
npm run acceptance        # point-value, sharp-bound and cardinality acceptance
npm run acceptance:metrics  # quantile bias and probability calibration error
npm run acceptance:adversarial # search for a misclassifying missing-member subset
npm run e2e               # Playwright rendering + interaction tests
```

The adversarial command writes two files:

- `test-results/acceptance-adversarial.json` — the wrapped report with the
  finding and the independently derived reference statistics;
- `test-results/acceptance-adversarial.ensemble.json` — the **flat, importable**
  ensemble (root-level `shape`/`members`, explicit `null`s) that the viewport's
  Import JSON control opens directly.

## How expected values are derived (independently)

The acceptance code lives in `src/kernel/acceptance/` and imports none of the
production statistics implementation for its expected answers. Every reference
value is re-derived from the raw member stack:

- `reference.ts` — independent midpoint plotting-position quantile, empirical
  threshold fraction, per-voxel support/coverage, and the sharp Fréchet bounds
  under unknown missingness.
- `missingness.ts` — explicit missing-entry injection (random vs high-value),
  member permutation and full retransmission.
- `uncertainty.ts` — **quantile bias** and **probability calibration error**,
  each measured against a reference field built straight from raw values.
- `faults.ts` — controlled faults (missing-as-zero, reversed threshold,
  full-count normalisation, over-confident band, hidden undetermined, scalar
  bias) used to prove the metrics reject bad results.
- `harness.ts` — the verdict engine, pointwise exhaustive bound verification,
  the adversarial subset search, and the reopenable-JSON serializer.
- `scenarios.ts` — hand-known sample groups and the paired missing ensembles.

### Full members vs unknown missing mechanism

- When all members are recoverable at a voxel, the reported quantile and
  fraction must equal the independent **point values** (within a fixed
  tolerance).
- When members are missing and the mechanism is unknown, no point value is
  demanded. The reported statistics must instead fall inside **sharp lower and
  upper bounds**. The bounds are estimator-free order-statistic ranges and are
  cross-checked pointwise by enumerating every feasible completion — a smooth
  aggregate image cannot pass.

### Paired missing ensembles

`makePairedMissingness` removes the **same number** of entries two ways:
randomly (mechanism independent of value) and high-value-only (informative).
Equal counts prove that any bound or mean shift comes from the mechanism, not
the amount of missing data.

### Exhaustive boundary and adversarial search

- `verifyBoundsExhaustively` enumerates every completion at every damaged voxel
  and confirms the closed-form bounds equal the true extrema.
- `searchMisclassifyingMissingness` enumerates every missing-member subset (up
  to a cap) at a voxel, reruns the production kernel for each, and reports the
  first subset that makes the confidence-band undetermined flag disagree with
  the independent coverage rule. The current kernel passes, so the search
  returns "no misclassification"; a regression that hides uncertainty would be
  caught and serialised to an importable ensemble.

## Missing entries are not zero

A stored `0` with a present mask is ordinary data and counts toward support; a
`null`/cleared mask is absence and does not. The harness checks per-position
cardinality against both the measured masks and the pristine truth ensemble, so
the "fill missing with zero then normalise" bug fails the support check rather
than hiding inside a plausible average.

## No false alarms

The same metrics are run against the unmodified kernel on fully observed,
constant-value and randomly damaged ensembles, where quantile bias and
calibration error must stay at numerical round-off. Fault-injected fields must
fail by a wide margin. This guards the acceptance engine itself against
reporting a good implementation as broken.
