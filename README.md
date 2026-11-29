# Ensemble Field Explorer

A scientific plotting viewport for **ensemble fields**: N simulation members on a
shared Cartesian grid. It computes per-voxel local distributions, quantiles and
threshold exceedance fractions, then expresses the result through colour,
opacity and slice planes. Missing members are treated as missing support, never
as low-variance data.

![default view](docs/screenshot-default.png)

## Why it exists

A naive ensemble viewer averages per-member renders and calls the result a
"probability". This tool never does that. Every pixel traces back to a numeric
statistic computed from the raw member values:

- **Colour** encodes one statistic at a time — a quantile value, or the
  empirical fraction of members on one side of a threshold.
- **Opacity** encodes an explicitly named quantity, chosen by the user and
  stated in the legend. "High variance = more opaque" is *not* a hidden default.
- **Slices** show the same numbers on a single plane, with no-evidence voxels
  left as background and low-coverage voxels hatched.
- **Isosurfaces** are cut wherever there is no evidence; the two sides of a
  deleted band are never stitched together.

## Run it

Requirements: Node 20.19+ (developed on Node 22).

```bash
npm install
npm run dev
```

Then open the printed URL (default <http://localhost:5173/>). No build step and
no server-side component are needed; it is a static Vite app.

To build a production bundle and serve it:

```bash
npm run build
npm run preview   # serves dist/ at http://localhost:4173/
```

### Interface map

| Region | Contents |
| --- | --- |
| **Left panel** | scenario and grid, statistic mode, coverage/support thresholds, ensemble-only deletion, controlled outlier, member weights |
| **Centre** | 3D viewport (orbit / zoom / click-to-inspect) above a 2D slice canvas |
| **Right panel** | field summary, colour/opacity legend, display toggles, surface-integrity report, point inspector |

### Trying the key behaviours

1. **Distribution change with known truth.** Default scenario "Step" has true
   mean 10 on the low-x half and 20 on the high-x half. The 10–90 quantile band
   and the isosurface at 15 both track the interface at x = nx/2.
2. **Threshold fraction.** Switch *Statistic → Threshold fraction*. Colour is now
   the empirical fraction ≥ t; the isosurface level moves into [0,1].
3. **Missing is not low variance.** Under *Ensemble-only deletion*, delete a
   narrow band from one member: coverage drops to 97.5% but support stays. Then
   delete the same band from **all** members: support becomes 0, the isosurface
   is cut, and the integrity panel reports the valid region severed into two
   components.
4. **Controlled outlier.** Shift one *present* member by a fixed offset. Support
   is unchanged, the mean moves, the median barely does — the masking is not
   fooled by a single extreme member.
5. **Point inspection.** Click the volume or enter an index. Every member's value
   is listed, missing ones flagged, with a local histogram and the exact
   support/coverage/effective-n behind the colour at that voxel.

## Data format (import)

*Import JSON* accepts a file like:

```json
{
  "shape": { "nx": 4, "ny": 4, "nz": 4, "spacing": { "x": 1, "y": 1, "z": 1 } },
  "members": [
    { "id": "m1", "label": "run 1", "weight": 1, "values": [ 1.0, 2.0, null, "..." ] }
  ],
  "source": "my experiment"
}
```

- `values` is `nx*ny*nz` entries, x fastest, then y, then z.
- A `null` entry means **missing** (no measurement); it is not zero.
- Values must be finite numbers or `null`; lengths and weights are validated.
- The *Download format example* button writes a small valid file.

## Tests and validation

```bash
npm test          # 85 unit/numerical-contract tests, incl. the acceptance suite
npm run validate  # 7 checks: numbers, threshold surface, connectivity, rendered pixels
npm run e2e       # 22 Playwright tests against the running app
```

### Numerical acceptance suite

`src/kernel/acceptance/` holds an acceptance harness whose expected values are
independently re-derived from the raw member values (it never asks the
production kernel for the answers). It generates groups with known quantiles and
exceedance probabilities, pairs random with high-value-only missingness at
identical missing counts, verifies sharp bounds by pointwise exhaustive
enumeration, searches for a missing-member subset that would misclassify the
confidence band, and measures quantile bias and probability calibration error
against controlled faults. See **[docs/ACCEPTANCE.md](docs/ACCEPTANCE.md)** for
the graphical workflow — the suite is exercised from the viewport's *Import
JSON* control and the statistic/coverage panels; the CLI only assists CI:

```bash
npm run acceptance             # point-value, sharp-bound and cardinality checks
npm run acceptance:metrics     # quantile bias / probability calibration error
npm run acceptance:adversarial # writes a GUI-reopenable *.ensemble.json finding
```

`npm run validate` runs the whole chain against the synthetic step field with a
known distribution change and asserts:

- RMS error of the mean and median equals their analytic standard errors
  (ratio ≈ 1.00), not an arbitrary tolerance;
- the threshold isosurface lies at x ≈ nx/2;
- an all-member deletion splits the valid region into two connected components;
- the **rendered canvas** encodes the low and high sides distinctly (the high
  side is measurably brighter).

### Headless browser libraries

If `npm run e2e` or `npm run validate` reports missing shared libraries
(`libnspr4.so`, …), run once:

```bash
bash scripts/setup-browser-libs.sh
export LD_LIBRARY_PATH="$PWD/.browser-libs/usr/lib/$(uname -m)-linux-gnu:$PWD/.browser-libs/lib/$(uname -m)-linux-gnu:$LD_LIBRARY_PATH"
```

This downloads the needed Debian packages and extracts them locally (no root).

## Layout

```
src/kernel/   pure TypeScript, no DOM: types, stats, synthetic data, isosurface,
              colormap/opacity, probe, import, acceptance/ (see docs/ACCEPTANCE.md)
src/ui/       Three.js viewport, orchestrating kernel, controls, panels
tests/        vitest unit + numerical-contract tests
e2e/          Playwright rendering + interaction tests (+ acceptance-fixtures.ts)
scripts/      validate.ts (end-to-end numerical/pixel check), acceptance-cli.ts,
              browser setup
```

The UI is driven entirely by `EnsembleFieldKernel` (`src/ui/app.ts`). Every
control calls it; every failure is caught and reported back to the UI as an
error banner and a red status pill, while the last good field stays visible.
