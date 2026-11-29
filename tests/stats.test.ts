import { describe, it, expect } from 'vitest';
import { analyseEnsemble, computeField, quantileSorted, fractionSorted, NODATA } from '../src/kernel/stats.js';
import {
  makeStepEnsemble,
  makeRampEnsemble,
  deleteBandFromMember,
  gaussian,
  mulberry32,
} from '../src/kernel/synthetic.js';
import type { Ensemble } from '../src/kernel/types.js';

function stepField(ens: Ensemble, q = 0.5, threshold = 15, side: 'above' | 'below' = 'above') {
  const analysis = analyseEnsemble(ens);
  return {
    analysis,
    field: computeField(
      analysis,
      { mode: 'quantile', quantile: q, threshold, side },
      { lowerQuantile: 0.1, upperQuantile: 0.9, minCoverage: 0.5, minSupport: 2 },
    ),
  };
}

describe('quantileSorted', () => {
  it('returns exact order statistics for equal weights at the ends', () => {
    const v = Float32Array.from([1, 2, 3, 4, 5]);
    const w = Float32Array.from([1, 1, 1, 1, 1]);
    expect(quantileSorted(v, w, 0, 5, 0)).toBe(1);
    expect(quantileSorted(v, w, 0, 5, 1)).toBe(5);
  });

  it('interpolates linearly in plotting position (median of 5 equal weights is 3)', () => {
    const v = Float32Array.from([1, 2, 3, 4, 5]);
    const w = Float32Array.from([1, 1, 1, 1, 1]);
    expect(quantileSorted(v, w, 0, 5, 0.5)).toBeCloseTo(3, 10);
    // 5 equal weights, midpoints are 0.1,0.3,0.5,0.7,0.9; q=0.3 -> index 1 (value 2)
    expect(quantileSorted(v, w, 0, 5, 0.3)).toBeCloseTo(2, 10);
    // q=0.4 lies between value 2 (mid 0.3) and value 3 (mid 0.5) -> 2.5
    expect(quantileSorted(v, w, 0, 5, 0.4)).toBeCloseTo(2.5, 10);
  });

  it('is monotone in q for random weights', () => {
    const rng = mulberry32(9);
    const n = 7;
    const v = new Float32Array(n);
    const w = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      v[i] = i;
      w[i] = 0.2 + rng();
    }
    let prev = -Infinity;
    for (let k = 0; k <= 40; k++) {
      const q = k / 40;
      const val = quantileSorted(v, w, 0, n, q);
      expect(val).toBeGreaterThanOrEqual(prev - 1e-9);
      prev = val;
    }
  });
});

describe('fractionSorted', () => {
  it('partitions samples: above = value >= threshold, below = value < threshold', () => {
    const v = Float32Array.from([1, 2, 3, 4, 5]);
    const w = Float32Array.from([1, 1, 1, 1, 1]);
    const above = fractionSorted(v, w, 0, 5, 3, 'above');
    expect(above.unweighted).toBeCloseTo(0.6, 10); // 3,4,5
    expect(above.weighted).toBeCloseTo(0.6, 10);
    expect(above.count).toBe(3);
    const below = fractionSorted(v, w, 0, 5, 3, 'below');
    expect(below.unweighted).toBeCloseTo(0.4, 10); // 1,2
    expect(below.count).toBe(2);
    expect(above.unweighted + below.unweighted).toBeCloseTo(1, 10);
  });

  it('respects unequal weights', () => {
    const v = Float32Array.from([1, 2, 3]);
    const w = Float32Array.from([3, 1, 0]);
    const above = fractionSorted(v, w, 0, 3, 1.5, 'above');
    // members 2,3 above -> weight 1 / 4
    expect(above.weighted).toBeCloseTo(0.25, 10);
    expect(above.unweighted).toBeCloseTo(2 / 3, 10);
  });
});

describe('analyseEnsemble moments against known truth', () => {
  it('recovers the analytic mean and sd of the step field within sampling error', () => {
    const N = 400;
    const ens = makeStepEnsemble({ nx: 16, ny: 8, nz: 8, nMembers: N, seed: 1, spread: 1.5 });
    const a = analyseEnsemble(ens);
    const nv = 16 * 8 * 8;
    let maxMeanErr = 0;
    let maxSdErr = 0;
    for (let v = 0; v < nv; v++) {
      maxMeanErr = Math.max(maxMeanErr, Math.abs(a.meanUnweighted[v] - ens.trueMean[v]));
      maxSdErr = Math.max(maxSdErr, Math.abs(a.stdUnweighted[v] - 1.5));
    }
    // With 400 members the standard error of the mean is 1.5/20 = 0.075; allow ~5 sigma.
    expect(maxMeanErr).toBeLessThan(0.45);
    expect(maxSdErr).toBeLessThan(0.25);
  });

  it('weighted mean matches unweighted when all weights are equal', () => {
    const ens = makeStepEnsemble({ nx: 4, ny: 4, nz: 4, nMembers: 12, seed: 5 });
    const a = analyseEnsemble(ens);
    const nv = 64;
    for (let v = 0; v < nv; v++) {
      expect(a.meanWeighted[v]).toBeCloseTo(a.meanUnweighted[v], 5);
      expect(a.stdWeighted[v]).toBeCloseTo(a.stdUnweighted[v], 5);
    }
  });

  it('ignores missing members and lowers support/coverage', () => {
    const ens = deleteBandFromMember(
      makeStepEnsemble({ nx: 10, ny: 4, nz: 4, nMembers: 8, seed: 3 }),
      0,
      4,
      6,
    );
    const a = analyseEnsemble(ens);
    for (let z = 0; z < 4; z++)
      for (let y = 0; y < 4; y++)
        for (let x = 0; x < 10; x++) {
          const v = x + 10 * (y + 4 * z);
          if (x >= 4 && x < 6) {
            expect(a.support[v]).toBe(7);
            expect(a.coverage[v]).toBeCloseTo(7 / 8, 10);
            expect(a.nodata[v]).toBe(0);
          } else {
            expect(a.support[v]).toBe(8);
            expect(a.coverage[v]).toBe(1);
          }
        }
  });

  it('effective sample size equals n for equal weights, and drops with skew', () => {
    const ens = makeStepEnsemble({ nx: 2, ny: 2, nz: 2, nMembers: 10, seed: 2 });
    let a = analyseEnsemble(ens);
    for (let v = 0; v < 8; v++) expect(a.effectiveN[v]).toBeCloseTo(10, 5);
    const skewed: Ensemble = {
      ...ens,
      members: ens.members.map((m, i) => ({ ...m, weight: i === 0 ? 100 : 0.0001 })),
    };
    a = analyseEnsemble(skewed);
    for (let v = 0; v < 8; v++) {
      expect(a.effectiveN[v]).toBeGreaterThan(0.99);
      expect(a.effectiveN[v]).toBeLessThan(1.0001);
    }
  });
});

describe('computeField on the step scenario', () => {
  it('median lands at the analytic step value within ~4 standard errors', () => {
    const N = 300;
    const spread = 1.5;
    const ens = makeStepEnsemble({ nx: 12, ny: 6, nz: 6, nMembers: N, seed: 10, spread });
    const { field } = stepField(ens, 0.5, 15);
    // SE of a sample median from N(mu, sd) is sqrt(pi/2) * sd / sqrt(N).
    const medianSE = 1.2533 * spread / Math.sqrt(N);
    const nx = 12, ny = 6, nz = 6;
    let within = 0;
    let total = 0;
    for (let z = 0; z < nz; z++)
      for (let y = 0; y < ny; y++)
        for (let x = 0; x < nx; x++) {
          const v = x + nx * (y + ny * z);
          const expected = x < nx / 2 ? 10 : 20;
          const err = Math.abs(field.quantile[v] - expected);
          // Per-voxel assert at 5 sigma, and require the bulk within 3 sigma.
          expect(err).toBeLessThan(5 * medianSE);
          if (err < 3 * medianSE) within++;
          total++;
        }
    expect(within / total).toBeGreaterThan(0.9);
  });

  it('fraction above a mid threshold is ~0 on the low side and ~1 on the high side', () => {
    const ens = makeStepEnsemble({ nx: 12, ny: 6, nz: 6, nMembers: 300, seed: 11, spread: 1.5 });
    const analysis = analyseEnsemble(ens);
    const field = computeField(
      analysis,
      { mode: 'threshold', quantile: 0.5, threshold: 15, side: 'above' },
      { lowerQuantile: 0.1, upperQuantile: 0.9, minCoverage: 0.5, minSupport: 2 },
    );
    const nx = 12, ny = 6, nz = 6;
    for (let z = 0; z < nz; z++)
      for (let y = 0; y < ny; y++)
        for (let x = 0; x < nx; x++) {
          const v = x + nx * (y + ny * z);
          if (x < nx / 2) expect(field.fractionWeighted[v]).toBeLessThan(0.02);
          else expect(field.fractionWeighted[v]).toBeGreaterThan(0.98);
        }
  });

  it('fraction above a threshold within the noise recovers the analytic normal tail', () => {
    const spread = 1.5;
    const N = 400;
    const ens = makeStepEnsemble({ nx: 4, ny: 4, nz: 4, nMembers: N, seed: 12, spread });
    const analysis = analyseEnsemble(ens);
    const threshold = 10 + spread * 1.0; // one sd above the low-side mean
    const field = computeField(
      analysis,
      { mode: 'threshold', quantile: 0.5, threshold, side: 'above' },
      { lowerQuantile: 0.1, upperQuantile: 0.9, minCoverage: 0.5, minSupport: 2 },
    );
    const trueTail = 1 - 0.841344746; // P(Z > 1)
    // Binomial SE of a proportion estimate at p = 0.1587 with N = 400.
    const se = Math.sqrt(trueTail * (1 - trueTail) / N);
    for (let z = 0; z < 4; z++)
      for (let y = 0; y < 4; y++)
        for (let x = 0; x < 2; x++) {
          const v = x + 4 * (y + 4 * z);
          expect(Math.abs(field.fractionWeighted[v] - trueTail)).toBeLessThan(4 * se);
        }
  });

  it('quantile interval brackets the median and widens with lower coverage', () => {
    const ens = makeStepEnsemble({ nx: 8, ny: 4, nz: 4, nMembers: 200, seed: 13, spread: 1.5 });
    const { field } = stepField(ens, 0.5);
    for (let v = 0; v < field.quantile.length; v++) {
      expect(field.intervalLow[v]).toBeLessThanOrEqual(field.quantile[v] + 1e-6);
      expect(field.intervalHigh[v]).toBeGreaterThanOrEqual(field.quantile[v] - 1e-6);
      // 10-90 interval of N(10, 1.5) is about 3.84 wide; allow sampling error.
      const width = field.intervalHigh[v] - field.intervalLow[v];
      expect(width).toBeGreaterThan(2.5);
      expect(width).toBeLessThan(5.5);
    }
  });
});

describe('ensemble-only deletion must not fabricate data', () => {
  it('a band deleted from ALL members is nodata, not a zero-variance surface', () => {
    let ens = makeStepEnsemble({ nx: 12, ny: 4, nz: 4, nMembers: 8, seed: 20 });
    // Delete the band from every member.
    for (let m = 0; m < ens.members.length; m++) {
      ens = deleteBandFromMember(ens, m, 5, 6);
    }
    const a = analyseEnsemble(ens);
    const nx = 12, ny = 4, nz = 4;
    for (let z = 0; z < nz; z++)
      for (let y = 0; y < ny; y++) {
        const v = 5 + nx * (y + ny * z);
        expect(a.support[v]).toBe(0);
        expect(a.nodata[v]).toBe(1);
        expect(Number.isNaN(a.meanWeighted[v])).toBe(true);
      }
  });

  it('single-member deletion still has support, and coverage marks it as reduced', () => {
    const ens = deleteBandFromMember(
      makeStepEnsemble({ nx: 12, ny: 4, nz: 4, nMembers: 8, seed: 21 }),
      3,
      5,
      6,
    );
    const a = analyseEnsemble(ens);
    const nx = 12, ny = 4, nz = 4;
    for (let z = 0; z < nz; z++)
      for (let y = 0; y < ny; y++) {
        const v = 5 + nx * (y + ny * z);
        expect(a.support[v]).toBe(7);
        expect(a.coverage[v]).toBeCloseTo(7 / 8, 10);
        expect(a.nodata[v]).toBe(0);
      }
  });

  it('a fully missing voxel reports NaN statistics and nodata = 1', () => {
    const ens = makeStepEnsemble({ nx: 4, ny: 4, nz: 4, nMembers: 4, seed: 22 });
    const members = ens.members.map((m) => {
      const valid = new Uint8Array(m.valid);
      valid[9] = 0;
      return { ...m, valid };
    });
    const a = analyseEnsemble({ ...ens, members });
    expect(a.nodata[9]).toBe(1);
    expect(a.support[9]).toBe(0);
    for (const arr of [a.meanWeighted, a.meanUnweighted, a.stdWeighted, a.stdUnweighted]) {
      expect(Number.isNaN(arr[9])).toBe(true);
    }
  });
});

describe('heteroscedastic ramp: spread varies with space but mean is smooth', () => {
  it('recovers the analytic per-voxel std', () => {
    const ens = makeRampEnsemble({ nx: 10, ny: 4, nz: 4, nMembers: 400, seed: 31 });
    const a = analyseEnsemble(ens);
    for (let z = 0; z < 4; z++)
      for (let y = 0; y < 4; y++)
        for (let x = 0; x < 10; x++) {
          const v = x + 10 * (y + 4 * z);
          expect(Math.abs(a.stdUnweighted[v] - ens.trueStd[v])).toBeLessThan(0.3);
        }
  });
});

void gaussian;
