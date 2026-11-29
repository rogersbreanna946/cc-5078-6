import { describe, it, expect } from 'vitest';
import { probeVoxel, pointToVoxel, voxelCentre, undeterminedSummary } from '../src/kernel/probe.js';
import { analyseEnsemble, computeField } from '../src/kernel/stats.js';
import { makeStepEnsemble, deleteBandFromMember } from '../src/kernel/synthetic.js';

describe('voxel probe discloses per-member data', () => {
  it('lists every member value, flags missing ones, and matches the field statistics', () => {
    const base = makeStepEnsemble({ nx: 4, ny: 4, nz: 4, nMembers: 5, seed: 2 });
    const ens = deleteBandFromMember(base, 2, 1, 3);
    const analysis = analyseEnsemble(ens);
    // Voxel at (1,1,1) is inside the deleted band for member index 2.
    const vox = 1 + 4 * (1 + 4 * 1);
    const probe = probeVoxel(ens, analysis, vox);
    expect(probe.members).toHaveLength(5);
    expect(probe.missingCount).toBe(1);
    expect(probe.members[2].missing).toBe(true);
    expect(Number.isNaN(probe.members[2].value)).toBe(true);
    expect(probe.support).toBe(4);
    expect(probe.coverage).toBeCloseTo(4 / 5, 5);
    // Mean over present members must equal the analysis mean.
    expect(probe.mean).toBeCloseTo(analysis.meanWeighted[vox], 5);
  });

  it('reports no-support voxels honestly', () => {
    let ens = makeStepEnsemble({ nx: 4, ny: 4, nz: 4, nMembers: 3, seed: 3 });
    for (let m = 0; m < ens.members.length; m++) ens = deleteBandFromMember(ens, m, 2, 3);
    const analysis = analyseEnsemble(ens);
    const vox = 2 + 4 * (1 + 4 * 1);
    const probe = probeVoxel(ens, analysis, vox);
    expect(probe.support).toBe(0);
    expect(probe.missingCount).toBe(3);
    expect(Number.isNaN(probe.mean)).toBe(true);
  });
});

describe('coordinate mapping', () => {
  it('round-trips voxel centres and rejects outside points', () => {
    const shape = { nx: 5, ny: 4, nz: 3, spacing: { x: 2, y: 2, z: 2 } };
    const vox = 3 + 5 * (2 + 4 * 1);
    const [x, y, z] = voxelCentre(shape, vox);
    expect([x, y, z]).toEqual([6, 4, 2]);
    expect(pointToVoxel(shape, x, y, z)).toBe(vox);
    // Nearest-voxel sampling extends half a spacing past the outer centres.
    expect(pointToVoxel(shape, -5, 0, 0)).toBe(-1);
    expect(pointToVoxel(shape, 100, 0, 0)).toBe(-1);
  });
});

describe('undetermined summary separates causes', () => {
  it('counts no-support and low-coverage voxels independently', () => {
    let ens = makeStepEnsemble({ nx: 6, ny: 2, nz: 2, nMembers: 4, seed: 5 });
    // Remove x=1 from all members (no support).
    for (let m = 0; m < ens.members.length; m++) ens = deleteBandFromMember(ens, m, 1, 2);
    // Remove x=3 from 3 of 4 members (low coverage).
    for (let m = 0; m < 3; m++) ens = deleteBandFromMember(ens, m, 3, 4);
    const analysis = analyseEnsemble(ens);
    const field = computeField(
      analysis,
      { mode: 'quantile', quantile: 0.5, threshold: 15, side: 'above' },
      { lowerQuantile: 0.1, upperQuantile: 0.9, minCoverage: 0.6, minSupport: 2 },
    );
    const s = undeterminedSummary(field);
    expect(s.noSupport).toBe(4); // one x-plane over 2x2
    expect(s.lowCoverage).toBe(4); // x=3 plane has coverage 1/4 < 0.6
    expect(s.total).toBe(24);
  });
});
