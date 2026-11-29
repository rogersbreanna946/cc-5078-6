# Ensemble Field Explorer — design notes

## What this is

A scientific plotting viewport for **ensemble fields**: N simulation members on a
shared Cartesian grid. The uncertainty kernel turns the raw member stack into
per-voxel statistics (local distribution, quantiles, threshold fraction, support
and coverage). The viewport maps those numbers to colour, opacity and slices.

## Layering

```
src/kernel/    pure, headless TypeScript. No DOM, no Three.js.
src/ui/        viewport, controls, panels. Stats via the kernel only.
tests/         vitest unit + numerical-contract tests against synthetic fields.
e2e/           Playwright: real WebGL render, pixel checks, interaction checks.
```

`src/kernel/acceptance/` contains the numerical acceptance harness: an
independently derived reference layer, paired-missingness generators, sharp
bounds verified by exhaustive enumeration, an adversarial subset search and
uncertainty metrics with fault injection. Its graphical workflow and the
auxiliary CLI are documented in [ACCEPTANCE.md](ACCEPTANCE.md).

The kernel is the single source of truth. The UI never derives a probability from
a rendered image; it asks the kernel for numbers, then maps them.

## Non-negotiable contracts (from the brief)

1. **Statistics before colour.** Every colour/opacity is derived from a numeric
   statistic. Rendering is never averaged per member to pretend it is a probability.
2. **Ensemble-only deletion leaves a hole.** Deleting a narrow band from one member
   must not be papered over. The voxel with no support is `nodata`, never a
   low-variance solid surface.
3. **Missing vs. low variance.** Low n due to missing/masked members makes a wide
   interval, not a confident one. Support count is shown separately from spread.
4. **Boundary handling.** Isosurface voxels without usable support are either
   removed or explicitly marked undetermined ("undetermined" is not "solid").
   Connected-component check verifies the two sides of a deleted band are not
   bridged by a fabricated surface.
5. **Weights, missingness, coordinates are explicit.** Per-member weights and mask
   are first-class. Effective sample size is reported. Coordinates are index-space
   with configurable spacing.
6. **Empirical fraction != guaranteed confidence.** Reported separately; the UI
   states that an empirical proportion is an estimate, not a statistical guarantee.
7. **Synthetic ground truth.** Tests assert numbers, threshold surface and pixels
   against a distribution with a known change.
8. **Members stay inspectable.** Selecting a point shows each member's value and
   its missing state. "Mean only" is not acceptable.
9. **Opacity has a stated mapping.** High-variance regions are not silently drawn
   more opaque. The opacity mapping is documented in the legend and switchable.
10. **Failed work reports back.** Kernel/prep errors surface in the UI; the viewport
    is driven by the kernel and reports failure to it.
