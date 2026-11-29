import { describe, it, expect } from 'vitest';
import { analyseEnsemble, computeField } from '../src/kernel/stats.js';
import { makeStepEnsemble, addOutlierMember, deleteBandFromMember } from '../src/kernel/synthetic.js';
import { probeVoxel } from '../src/kernel/probe.js';

const OPTS = { lowerQuantile: 0.1, upperQuantile: 0.9, minCoverage: 0.5, minSupport: 2 };

/** Field at one voxel to compare scenarios. */
function probe(ens: ReturnType<typeof makeStepEnsemble>, voxel: number) {
  const a = analyseEnsemble(ens);
  const f = computeField(a, { mode: 'quantile', quantile: 0.5, threshold: 15, side: 'above' }, OPTS);
  return {
    support: a.support[voxel],
    coverage: a.coverage[voxel],
    mean: a.meanWeighted[voxel],
    median: f.quantile[voxel],
    low: f.intervalLow[voxel],
    high: f.intervalHigh[voxel],
    width: f.intervalHigh[voxel] - f.intervalLow[voxel],
  };
}

describe('controlled outlier member (present, not missing)', () => {
  const N = 40;
  const ens = makeStepEnsemble({ nx: 12, ny: 6, nz: 6, nMembers: N, seed: 50, spread: 1.0 });
  const vox = 2 + 12 * (3 + 6 * 3); // low side (true mean 10)

  it('leaves support and coverage unchanged (unlike a deletion)', () => {
    const base = probe(ens, vox);
    const out = probe(addOutlierMember(ens, 0, 40), vox);
    expect(out.support).toBe(base.support);
    expect(out.coverage).toBe(base.coverage);
    expect(out.support).toBe(N);
  });

  it('pulls the mean toward the outlier but barely moves the median', () => {
    const base = probe(ens, vox);
    const out = probe(addOutlierMember(ens, 0, 40), vox);
    // Mean shifts by roughly offset/N = 1.
    expect(out.mean - base.mean).toBeGreaterThan(0.6);
    expect(out.mean - base.mean).toBeLessThan(1.4);
    // Median is robust: tiny movement (well under the mean shift).
    expect(Math.abs(out.median - base.median)).toBeLessThan(0.3);
    expect(Math.abs(out.mean - base.mean)).toBeGreaterThan(4 * Math.abs(out.median - base.median));
  });

  it('widens the quantile interval (uncertainty grows) without changing support', () => {
    const base = probe(ens, vox);
    const out = probe(addOutlierMember(ens, 0, 40), vox);
    // A single extreme member inflates the extreme quantiles / width.
    expect(out.width).toBeGreaterThanOrEqual(base.width);
    expect(out.high).toBeGreaterThanOrEqual(base.high);
  });

  it('an outlier confined to a band only affects that band', () => {
    const banded = addOutlierMember(ens, 0, 40, { x0: 0, x1: 3 });
    // Both voxels on the low side (true mean 10) so the band is the only difference.
    const insideVox = 1 + 12 * (3 + 6 * 3); // x=1, inside [0,3)
    const outsideVox = 5 + 12 * (3 + 6 * 3); // x=5, outside [0,3)
    const a = analyseEnsemble(banded);
    const base = analyseEnsemble(ens);
    // The mean inside the band is raised by ~offset/N; outside is untouched.
    expect(a.meanWeighted[insideVox] - base.meanWeighted[insideVox]).toBeGreaterThan(0.6);
    expect(Math.abs(a.meanWeighted[outsideVox] - base.meanWeighted[outsideVox])).toBeLessThan(1e-6);
    // The raw member values show the outlier only inside the band.
    const inProbe = probeVoxel(banded, a, insideVox);
    const outProbe = probeVoxel(banded, a, outsideVox);
    expect(inProbe.max).toBeGreaterThan(outProbe.max + 30);
    expect(inProbe.max).toBeGreaterThan(40); // member 0's shifted value is ~10+40
    // Width of the 10-90 interval inside is unaffected by median robustness,
    // but the raw spread is visible in max-min.
    expect(inProbe.max - inProbe.min).toBeGreaterThan(outProbe.max - outProbe.min);
  });

  it('outlier vs missing look different: outlier keeps support, deletion drops it', () => {
    const outlier = addOutlierMember(ens, 0, 40);
    const deleted = deleteBandFromMember(ens, 0, 1, 3);
    const v = 1 + 12 * (3 + 6 * 3);
    expect(analyseEnsemble(outlier).support[v]).toBe(N);
    expect(analyseEnsemble(deleted).support[v]).toBe(N - 1);
    // The deletion also raises the count of missing at that voxel in the probe.
    const probeOut = probeVoxelSupport(outlier, v);
    const probeDel = probeVoxelSupport(deleted, v);
    expect(probeOut.missing).toBe(0);
    expect(probeDel.missing).toBe(1);
  });
});

function probeVoxelSupport(ens: ReturnType<typeof makeStepEnsemble>, voxel: number) {
  let missing = 0;
  for (const m of ens.members) if (m.valid[voxel] === 0) missing++;
  return { missing };
}

describe('member weights', () => {
  it('equal weights give effective n = member count', () => {
    const ens = makeStepEnsemble({ nx: 4, ny: 4, nz: 4, nMembers: 8, seed: 6 });
    const a = analyseEnsemble(ens);
    for (let v = 0; v < 64; v++) expect(a.effectiveN[v]).toBeCloseTo(8, 4);
  });

  it('a large weight concentrates the weighted mean on that member', () => {
    const ens = makeStepEnsemble({ nx: 2, ny: 2, nz: 2, nMembers: 6, seed: 7 });
    // Make member 0's values very high and heavy.
    const values = new Float32Array(ens.values);
    for (let v = 0; v < 8; v++) values[v] = 100; // member 0
    const heavy = {
      ...ens,
      values,
      members: ens.members.map((m, i) => ({ ...m, weight: i === 0 ? 1000 : 1 })),
    };
    const a = analyseEnsemble(heavy);
    for (let v = 0; v < 8; v++) {
      expect(a.meanWeighted[v]).toBeGreaterThan(80);
      expect(a.effectiveN[v]).toBeLessThan(1.1);
    }
    // Unweighted is unaffected by weights.
    expect(a.meanUnweighted[0]).toBeLessThan(40);
  });

  it('zero weights fall back to unweighted and do not divide by zero', () => {
    const ens = makeStepEnsemble({ nx: 2, ny: 2, nz: 2, nMembers: 5, seed: 8 });
    const zero = { ...ens, members: ens.members.map((m) => ({ ...m, weight: 0 })) };
    const a = analyseEnsemble(zero);
    for (let v = 0; v < 8; v++) {
      expect(Number.isFinite(a.meanWeighted[v])).toBe(true);
      expect(a.meanWeighted[v]).toBeCloseTo(a.meanUnweighted[v], 4);
      expect(Number.isFinite(a.stdWeighted[v])).toBe(true);
    }
  });
});
