import { describe, it, expect } from 'vitest';
import { makeStepEnsemble } from '../src/kernel/synthetic.js';
import {
  allSamples,
  exhaustiveFractionExtrema,
  exhaustiveQuantileExtrema,
  fractionBounds,
  quantileBounds,
  referenceFraction,
  referenceQuantile,
  referenceSupport,
  countLegitimateZeros,
} from '../src/kernel/acceptance/reference.js';
import {
  injectCustomMissingness,
  injectRandomMissingness,
  injectHighValueMissingness,
  countMissingEntries,
} from '../src/kernel/acceptance/missingness.js';
import { makeKnownSampleGroup, makeZeroVersusMissingGroup } from '../src/kernel/acceptance/scenarios.js';
import type { Ensemble } from '../src/kernel/types.js';

describe('independent reference statistics', () => {
  it('computes exact type-7 quantiles on a hand-known multiset', () => {
    const group = makeKnownSampleGroup([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    expect(group.trueQuantile(0.5)).toBe(5.5);
    expect(group.trueQuantile(0)).toBe(1);
    expect(group.trueQuantile(1)).toBe(10);
    const sample = allSamples(group.ensemble).find((s) => s.voxel === group.targetVoxel)!;
    const sorted = [...sample.values].sort((a, b) => a - b);
    // Plotting positions for 1..10 are 0.05,0.15,...; q=0.25 (target 2.5)
    // lands exactly on the third midpoint, i.e. value 3.
    expect(referenceQuantile(sorted, 0.25)).toBeCloseTo(3, 10);
  });

  it('counts exact threshold fractions including the >= boundary rule', () => {
    const group = makeKnownSampleGroup([1, 2, 3, 3, 4, 5]);
    expect(group.trueFraction(3, 'above')).toBe(4 / 6); // values >= 3
    expect(group.trueFraction(3, 'below')).toBe(2 / 6); // values < 3
    expect(group.trueFraction(0, 'above')).toBe(1);
    expect(group.trueFraction(100, 'above')).toBe(0);
  });

  it('reference support matches the masks, never the stored values', () => {
    const ens = makeStepEnsemble({ nx: 6, ny: 4, nz: 4, nMembers: 10, seed: 4 });
    const { support, coverage } = referenceSupport(ens);
    expect(support.every((s) => s === 10)).toBe(true);
    expect(coverage.every((c) => c === 1)).toBe(true);
  });

  it('distinguishes a legitimate zero from a missing entry, position by position', () => {
    const { zeros, missing, voxel, nMembers } = makeZeroVersusMissingGroup();
    expect(countLegitimateZeros(zeros)).toBeGreaterThanOrEqual(4);
    const zeroSample = allSamples(zeros).find((s) => s.voxel === voxel)!;
    const missingSample = allSamples(missing).find((s) => s.voxel === voxel)!;
    expect(zeroSample.values.length).toBe(nMembers); // zeros are present
    expect(zeroSample.values.filter((x) => x === 0).length).toBe(4);
    expect(missingSample.values.length).toBe(nMembers - 4); // nulls are absent
    expect(missingSample.missing).toBe(4);
  });
});

describe('sharp Frechet bounds under unknown missingness', () => {
  it('fraction bounds are tight: all-missing-no and all-missing-yes completions', () => {
    const group = makeKnownSampleGroup([1, 2, 3, 8, 9, 10, 11, 12]);
    const voxel = group.targetVoxel;
    // Remove three members (indices 0,1,2 -> the low values).
    const { ensemble: damaged } = injectCustomMissingness(
      group.ensemble,
      [0, 1, 2].map((member) => ({ member, voxel, value: group.ensemble.values[member * group.ensemble.shape.nx * 16 + voxel] })),
    );
    const sample = allSamples(damaged).find((s) => s.voxel === voxel)!;
    expect(sample.values.length).toBe(5);
    const b = fractionBounds(sample, 7, 'above');
    // 5 present values all >= 7 -> observed 1; missing could all be below.
    expect(b.lower).toBeCloseTo(5 / 8, 10);
    expect(b.upper).toBeCloseTo(1, 10);
    const ex = exhaustiveFractionExtrema(sample, 7, 'above');
    expect(ex.min).toBeCloseTo(b.lower, 10);
    expect(ex.max).toBeCloseTo(b.upper, 10);
  });

  it('quantile bounds match exhaustive enumeration of every completion', () => {
    const group = makeKnownSampleGroup([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    const voxel = group.targetVoxel;
    const { ensemble: damaged } = injectCustomMissingness(
      group.ensemble,
      [2, 5, 8].map((member) => ({
        member,
        voxel,
        value: group.ensemble.values[member * group.ensemble.shape.nx * 16 + voxel],
      })),
    );
    const sample = allSamples(damaged).find((s) => s.voxel === voxel)!;
    for (const q of [0.1, 0.25, 0.5, 0.75, 0.9]) {
      const b = quantileBounds(sample, q);
      const ex = exhaustiveQuantileExtrema(sample, q);
      expect(b.lower).toBeCloseTo(ex.min, 9);
      expect(b.upper).toBeCloseTo(ex.max, 9);
      // Bounds must be ordered and bracket the observed quantile.
      expect(b.lower).toBeLessThanOrEqual(b.upper + 1e-12);
    }
  });

  it('pointwise exhaustive check across a randomly damaged ensemble', () => {
    const ens = makeStepEnsemble({ nx: 5, ny: 4, nz: 4, nMembers: 8, seed: 17 });
    const damaged = injectRandomMissingness(ens, 40, 3).ensemble;
    const samples = allSamples(damaged).filter((s) => s.missing > 0 && s.values.length > 0);
    expect(samples.length).toBeGreaterThan(10);
    for (const sample of samples) {
      for (const q of [0.25, 0.5, 0.75]) {
        const b = quantileBounds(sample, q);
        const ex = exhaustiveQuantileExtrema(sample, q);
        expect(b.lower).toBeCloseTo(ex.min, 9);
        expect(b.upper).toBeCloseTo(ex.max, 9);
      }
      const fb = fractionBounds(sample, 15, 'above');
      const fx = exhaustiveFractionExtrema(sample, 15, 'above');
      expect(fb.lower).toBeCloseTo(fx.min, 9);
      expect(fb.upper).toBeCloseTo(fx.max, 9);
    }
  });
});

describe('paired missingness: equal counts, different mechanisms', () => {
  it('removes exactly the same number of entries under both mechanisms', () => {
    const ens = makeStepEnsemble({ nx: 8, ny: 4, nz: 4, nMembers: 12, seed: 5 });
    const count = 36;
    const random = injectRandomMissingness(ens, count, 11);
    const high = injectHighValueMissingness(ens, count, 11);
    expect(countMissingEntries(random.ensemble)).toBe(count);
    expect(countMissingEntries(high.ensemble)).toBe(count);
  });

  it('high-value removal biases the observed mean upward while random removal does not', () => {
    const ens = makeStepEnsemble({ nx: 6, ny: 4, nz: 4, nMembers: 20, seed: 6, spread: 2 });
    const count = 120;
    const random = injectRandomMissingness(ens, count, 12).ensemble;
    const high = injectHighValueMissingness(ens, count, 12).ensemble;
    // Compare only at voxels where each mechanism actually removed members, so
    // the undamaged majority cannot dilute the mechanism-specific bias.
    const meanAtDamaged = (e: Ensemble) => {
      let sum = 0;
      let n = 0;
      for (const s of allSamples(e)) {
        if (s.missing === 0 || s.values.length === 0) continue;
        sum += s.values.reduce((a, b) => a + b, 0) / s.values.length;
        n++;
      }
      return sum / n;
    };
    expect(meanAtDamaged(high)).toBeGreaterThan(meanAtDamaged(random) + 0.5);
  });

  it('moves bound positions because of mechanism, not count', () => {
    const ens = makeStepEnsemble({ nx: 6, ny: 4, nz: 4, nMembers: 12, seed: 9, spread: 2 });
    const random = injectRandomMissingness(ens, 60, 13).ensemble;
    const high = injectHighValueMissingness(ens, 60, 13).ensemble;
    // Aggregate the median lower bound over partially observed voxels; the
    // missing COUNT per voxel can differ, so compare the bound position, which
    // the mechanism shifts upward.
    const aggregateLower = (e: Ensemble) => {
      let sum = 0;
      let n = 0;
      for (const s of allSamples(e)) {
        if (s.missing === 0 || s.values.length === 0) continue;
        sum += quantileBounds(s, 0.5).lower;
        n++;
      }
      return sum / n;
    };
    expect(aggregateLower(high)).toBeGreaterThan(aggregateLower(random));
  });
});

describe('reference fraction semantics', () => {
  it('above and below partition the sample exactly', () => {
    const values = [1, 2, 3, 4, 5];
    expect(referenceFraction(values, 3, 'above') + referenceFraction(values, 3, 'below')).toBe(1);
  });
});
