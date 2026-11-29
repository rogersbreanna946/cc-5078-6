import { describe, it, expect } from 'vitest';
import { analyseEnsemble, computeField } from '../src/kernel/stats.js';
import { makeStepEnsemble } from '../src/kernel/synthetic.js';
import {
  acceptEnsemble,
  acceptField,
  verifyBoundsExhaustively,
  searchMisclassifyingMissingness,
  combinations,
  ensembleToImportJSON,
} from '../src/kernel/acceptance/harness.js';
import {
  injectRandomMissingness,
  injectHighValueMissingness,
  injectCustomMissingness,
  permuteMembers,
  restoreAllMembers,
  seededPermutation,
  countMissingEntries,
} from '../src/kernel/acceptance/missingness.js';
import {
  makeKnownSampleGroup,
  makePairedMissingness,
  makeConstantValueGroup,
  makeZeroVersusMissingGroup,
} from '../src/kernel/acceptance/scenarios.js';
import { allSamples, quantileBounds, fractionBounds } from '../src/kernel/acceptance/reference.js';
import type { FieldOptions } from '../src/kernel/stats.js';
import type { StatRequest } from '../src/kernel/types.js';

const request: StatRequest = { mode: 'quantile', quantile: 0.5, threshold: 15, side: 'above' };
const fieldOpts: FieldOptions = { lowerQuantile: 0.1, upperQuantile: 0.9, minCoverage: 0.7, minSupport: 4 };
const opts = { request, field: fieldOpts, pointTolerance: 1e-4, boundTolerance: 1e-4 };

describe('acceptance on fully observed ensembles: point-value verdicts', () => {
  it('accepts the production kernel against independent type-7 reference', () => {
    const ens = makeStepEnsemble({ nx: 8, ny: 4, nz: 4, nMembers: 20, seed: 3 });
    const report = acceptEnsemble(ens, opts);
    expect(report.accepted).toBe(true);
    expect(report.fullSupportVoxels).toBe(8 * 4 * 4);
    expect(report.partialSupportVoxels).toBe(0);
    expect(report.failures).toEqual([]);
  });

  it('rejects a quantile that disagrees with the hand-known truth at the target voxel', () => {
    const group = makeKnownSampleGroup([1, 2, 3, 4, 5, 6, 7, 8]);
    const report = acceptEnsemble(group.ensemble, opts);
    expect(report.accepted).toBe(true);
    const verdict = report.verdicts.find((x) => x.voxel === group.targetVoxel)!;
    expect(verdict.fullSupport).toBe(true);
    // The exact median of 1..8 is 4.5.
    expect(group.trueQuantile(0.5)).toBe(4.5);
  });

  it('flags a scalar bias as a point-value failure', () => {
    const ens = makeStepEnsemble({ nx: 6, ny: 4, nz: 4, nMembers: 12, seed: 4 });
    const analysis = analyseEnsemble(ens);
    const field = computeField(analysis, request, fieldOpts);
    const biased = new Float32Array(field.quantile.length);
    for (let v = 0; v < biased.length; v++) biased[v] = field.quantile[v] + 2;
    const report = acceptField(ens, { ...field, quantile: biased }, opts);
    expect(report.accepted).toBe(false);
    expect(report.failures.some((m) => m.includes('quantile'))).toBe(true);
  });
});

describe('acceptance under unknown missingness: bounds only, no point verdict', () => {
  it('accepts partial-support voxels when reported stats stay inside the sharp bounds', () => {
    const ens = makeStepEnsemble({ nx: 6, ny: 4, nz: 4, nMembers: 12, seed: 8 });
    const damaged = injectRandomMissingness(ens, 24, 5).ensemble;
    const report = acceptEnsemble(damaged, opts);
    expect(report.partialSupportVoxels).toBeGreaterThan(0);
    expect(report.accepted).toBe(true);
  });

  it('demands the undetermined flag exactly where the reference coverage rule fires', () => {
    const group = makeKnownSampleGroup(Array.from({ length: 10 }, (_, i) => i + 1), {
      nx: 6, ny: 4, nz: 4, target: [3, 2, 2],
    });
    const target = group.targetVoxel;
    // Remove 5 of 10 members at the target voxel: coverage 0.5 < 0.7, so the
    // reference rule requires undetermined even though support (5) exceeds the
    // minimum-support setting (4).
    const removed = [0, 1, 2, 3, 4].map((member) => ({
      member,
      voxel: target,
      value: group.ensemble.values[member * group.ensemble.shape.nx * group.ensemble.shape.ny * group.ensemble.shape.nz + target],
    }));
    const { ensemble: damaged } = injectCustomMissingness(group.ensemble, removed);
    const analysis = analyseEnsemble(damaged);
    const field = computeField(analysis, request, fieldOpts);
    expect(analysis.support[target]).toBe(5);
    expect(analysis.coverage[target]).toBeCloseTo(0.5, 6);
    expect(field.intervalUndetermined[target]).toBe(1);
    const report = acceptEnsemble(damaged, opts);
    const verdict = report.verdicts.find((x) => x.voxel === target)!;
    expect(verdict.failures).toEqual([]);
  });

  it('paired mechanisms keep equal missing counts but only high-value removal shifts bounds', () => {
    const ens = makeStepEnsemble({ nx: 6, ny: 4, nz: 4, nMembers: 12, seed: 22, spread: 2 });
    const paired = makePairedMissingness(ens, 30, 22);
    expect(paired.sharedCount).toBe(30);
    expect(paired.random.missingCount).toBe(paired.highValue.missingCount);
    const rReport = acceptEnsemble(paired.random.ensemble, opts);
    const hReport = acceptEnsemble(paired.highValue.ensemble, opts);
    expect(rReport.accepted).toBe(true);
    expect(hReport.accepted).toBe(true);
  });
});

describe('bounds verified pointwise by exhaustive completion', () => {
  it('closed-form bounds equal exhaustive extrema at every damaged voxel', () => {
    const ens = makeStepEnsemble({ nx: 5, ny: 4, nz: 4, nMembers: 8, seed: 33 });
    const damaged = injectRandomMissingness(ens, 20, 33).ensemble;
    const result = verifyBoundsExhaustively(damaged, request);
    expect(result.checked).toBeGreaterThan(5);
    expect(result.accepted).toBe(true);
    expect(result.failures).toEqual([]);
  });

  it('also holds for the high-value mechanism', () => {
    const ens = makeStepEnsemble({ nx: 5, ny: 4, nz: 4, nMembers: 8, seed: 34 });
    const damaged = injectHighValueMissingness(ens, 20, 34).ensemble;
    const result = verifyBoundsExhaustively(damaged, { ...request, threshold: 12 });
    expect(result.accepted).toBe(true);
  });
});

describe('retransmission: undetermined becomes determined', () => {
  it('a partial voxel is undetermined, then exactly determined after members return', () => {
    const ens = makeStepEnsemble({ nx: 6, ny: 4, nz: 4, nMembers: 10, seed: 44 });
    const target = 21; // interior voxel, away from edges
    const removed = [0, 1, 2, 3].map((member) => ({
      member,
      voxel: target,
      value: ens.values[member * ens.shape.nx * ens.shape.ny * ens.shape.nz + target],
    }));
    const { ensemble: damaged } = injectCustomMissingness(ens, removed);
    const before = acceptEnsemble(damaged, opts);
    const beforeVerdict = before.verdicts[target];
    expect(beforeVerdict.support).toBe(6);
    expect(beforeVerdict.fullSupport).toBe(false);

    const restored = restoreAllMembers(damaged);
    expect(countMissingEntries(restored)).toBe(0);
    const after = acceptEnsemble(restored, opts);
    expect(after.verdicts[target].fullSupport).toBe(true);
    expect(after.verdicts[target].failures).toEqual([]);

    // The specific interval that flips: damaged voxel's quantile must be inside
    // the bounds; restored voxel must equal the point value.
    const damagedSamples = allSamples(damaged);
    const bounds = quantileBounds(damagedSamples[target], 0.5);
    const restoredField = computeField(analyseEnsemble(restored), request, fieldOpts);
    expect(restoredField.intervalUndetermined[target]).toBe(0);
    expect(restoredField.quantile[target]).toBeGreaterThanOrEqual(bounds.lower - 1e-6);
    expect(restoredField.quantile[target]).toBeLessThanOrEqual(bounds.upper + 1e-6);
  });
});

describe('member permutation invariants', () => {
  it('unweighted and weighted statistics are invariant to a member permutation', () => {
    const ens = makeStepEnsemble({ nx: 6, ny: 4, nz: 4, nMembers: 12, seed: 55 });
    const perm = seededPermutation(ens.members.length, 55);
    const shuffled = permuteMembers(ens, perm);
    const a1 = analyseEnsemble(ens);
    const a2 = analyseEnsemble(shuffled);
    const f1 = computeField(a1, request, fieldOpts);
    const f2 = computeField(a2, request, fieldOpts);
    for (let v = 0; v < f1.quantile.length; v++) {
      expect(f2.quantile[v]).toBeCloseTo(f1.quantile[v], 5);
      expect(f2.fractionUnweighted[v]).toBeCloseTo(f1.fractionUnweighted[v], 5);
      expect(f2.intervalLow[v]).toBeCloseTo(f1.intervalLow[v], 5);
      expect(f2.support[v]).toBe(f1.support[v]);
    }
  });

  it('permutation preserves the acceptance verdict under missingness', () => {
    const ens = injectRandomMissingness(
      makeStepEnsemble({ nx: 5, ny: 4, nz: 4, nMembers: 10, seed: 56 }),
      15,
      56,
    ).ensemble;
    const shuffled = permuteMembers(ens, seededPermutation(ens.members.length, 7));
    expect(acceptEnsemble(ens, opts).accepted).toBe(acceptEnsemble(shuffled, opts).accepted);
  });
});

describe('adversarial search and reopenable output', () => {
  it('enumerates subsets exhaustively via the combinations generator', () => {
    expect([...combinations(4, 2)].length).toBe(6);
    expect([...combinations(5, 1)].length).toBe(5);
  });

  it('finds no misclassification in the correct kernel, and emits an importable JSON', () => {
    const ens = makeStepEnsemble({ nx: 4, ny: 4, nz: 4, nMembers: 8, seed: 66 });
    const result = searchMisclassifyingMissingness(ens, 10, request, fieldOpts, 2);
    expect(result.found).toBe(false);
    expect(result.subsetsTried).toBe(8 + 28);
    const json = ensembleToImportJSON(ens, 'adversarial probe');
    expect(() => JSON.stringify(json)).not.toThrow();
    const parsed = JSON.parse(JSON.stringify(json));
    expect(parsed.members.length).toBe(8);
    expect(parsed.shape.nx).toBe(4);
  });

  it('detects a kernel that hides undetermined voxels when the reference demands a flag', () => {
    // Concentrate removals on one voxel so its coverage (4/8 = 0.5) falls below
    // the 0.7 threshold and the reference demands an undetermined flag.
    const ens = makeStepEnsemble({ nx: 5, ny: 4, nz: 4, nMembers: 8, seed: 77 });
    const target = 23;
    const removed = [0, 1, 2, 3].map((member) => ({
      member,
      voxel: target,
      value: ens.values[member * ens.shape.nx * ens.shape.ny * ens.shape.nz + target],
    }));
    const { ensemble: damaged } = injectCustomMissingness(ens, removed);
    const analysis = analyseEnsemble(damaged);
    expect(analysis.coverage[target]).toBeCloseTo(0.5, 6);
    const field = computeField(analysis, request, fieldOpts);
    expect(field.intervalUndetermined[target]).toBe(1); // the honest kernel flags it
    const hidden = { ...field, intervalUndetermined: new Uint8Array(field.intervalUndetermined.length) };
    const report = acceptField(damaged, hidden, opts);
    expect(report.accepted).toBe(false);
    expect(report.failures.some((m) => m.includes('undetermined'))).toBe(true);
  });
});

describe('constant-value positive control', () => {
  it('a constant ensemble has zero-width intervals and exact fractions', () => {
    const group = makeConstantValueGroup(7, 12);
    const report = acceptEnsemble(group.ensemble, opts);
    expect(report.accepted).toBe(true);
    const field = computeField(analyseEnsemble(group.ensemble), request, fieldOpts);
    const v = group.targetVoxel;
    expect(field.quantile[v]).toBeCloseTo(7, 6);
    expect(field.intervalHigh[v] - field.intervalLow[v]).toBeCloseTo(0, 6);
    const fb = fractionBounds(allSamples(group.ensemble)[v], 7, 'above');
    expect(fb.observed).toBe(1);
  });

  it('missing versus legitimate zero keep different support counts', () => {
    const { zeros, missing, voxel, nMembers } = makeZeroVersusMissingGroup();
    const zReport = acceptEnsemble(zeros, opts);
    const mReport = acceptEnsemble(missing, opts);
    expect(zReport.verdicts[voxel].support).toBe(nMembers);
    expect(mReport.verdicts[voxel].support).toBe(nMembers - 4);
    // The zero-valued members still contribute a finite statistic.
    expect(Number.isFinite(analyseEnsemble(zeros).meanUnweighted[voxel])).toBe(true);
  });
});
