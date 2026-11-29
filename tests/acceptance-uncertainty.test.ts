import { describe, it, expect } from 'vitest';
import { analyseEnsemble, computeField, type FieldOptions } from '../src/kernel/stats.js';
import type { StatRequest } from '../src/kernel/types.js';
import { makeStepEnsemble } from '../src/kernel/synthetic.js';
import {
  quantileBias,
  probabilityCalibrationError,
  expectedQuantileField,
  expectedFractionField,
  bandCoverage,
} from '../src/kernel/acceptance/uncertainty.js';
import {
  faultMissingAsZero,
  faultReversedThreshold,
  faultOverconfidentBand,
  faultNormaliseByFullCount,
  faultHideUndetermined,
  faultScalarBias,
} from '../src/kernel/acceptance/faults.js';
import { injectRandomMissingness, injectCustomMissingness, permuteMembers, seededPermutation } from '../src/kernel/acceptance/missingness.js';
import { makeConstantValueGroup, makeKnownSampleGroup } from '../src/kernel/acceptance/scenarios.js';
import { acceptEnsemble, acceptField } from '../src/kernel/acceptance/harness.js';

const request: StatRequest = { mode: 'quantile', quantile: 0.5, threshold: 15, side: 'above' };
const fieldOpts: FieldOptions = { lowerQuantile: 0.1, upperQuantile: 0.9, minCoverage: 0.7, minSupport: 4 };

describe('uncertainty metrics on a correct field: no false alarms', () => {
  it('quantile bias is at estimator noise level against the independent reference', () => {
    const ens = makeStepEnsemble({ nx: 8, ny: 4, nz: 4, nMembers: 24, seed: 101, spread: 1.5 });
    const field = computeField(analyseEnsemble(ens), request, fieldOpts);
    const bias = quantileBias(ens, { reported: field.quantile, nodata: field.nodata, quantile: 0.5 });
    // Same estimator, same raw data -> the bias must be numerical, not sampling.
    expect(bias.rms).toBeLessThan(1e-4);
    expect(bias.maxAbs).toBeLessThan(1e-3);
    expect(bias.count).toBe(8 * 4 * 4);
  });

  it('probability calibration error vanishes for an exact fraction field', () => {
    const ens = makeStepEnsemble({ nx: 8, ny: 4, nz: 4, nMembers: 24, seed: 102, spread: 1.5 });
    const thrRequest: StatRequest = { mode: 'threshold', quantile: 0.5, threshold: 15, side: 'above' };
    const field = computeField(analyseEnsemble(ens), thrRequest, fieldOpts);
    const cal = probabilityCalibrationError(ens, {
      reported: field.fractionUnweighted,
      nodata: field.nodata,
      threshold: 15,
      side: 'above',
    });
    expect(cal.rms).toBeLessThan(1e-5);
  });

  it('constant-value ensemble has exactly zero quantile bias at its target voxel', () => {
    const group = makeConstantValueGroup(7, 12);
    const ens = group.ensemble;
    const field = computeField(analyseEnsemble(ens), request, fieldOpts);
    const bias = quantileBias(ens, { reported: field.quantile, nodata: field.nodata, quantile: 0.5 });
    expect(bias.rms).toBeLessThan(1e-6);
    // Only the target voxel is held constant; its exceedance fraction is exact.
    const thrField = computeField(
      analyseEnsemble(ens),
      { mode: 'threshold', quantile: 0.5, threshold: 7, side: 'above' },
      fieldOpts,
    );
    const expectedFrac = expectedFractionField(ens, 7, 'above');
    expect(expectedFrac[group.targetVoxel]).toBe(1);
    expect(thrField.fractionUnweighted[group.targetVoxel]).toBeCloseTo(1, 6);
  });
});

describe('controlled faults are exposed by the uncertainty metrics', () => {
  it('scalar bias inflates quantile bias one-for-one', () => {
    const ens = makeStepEnsemble({ nx: 6, ny: 4, nz: 4, nMembers: 16, seed: 103 });
    const field = computeField(analyseEnsemble(ens), request, fieldOpts);
    const good = quantileBias(ens, { reported: field.quantile, nodata: field.nodata, quantile: 0.5 });
    const biased = faultScalarBias(field, 3);
    const bad = quantileBias(ens, { reported: biased.quantile, nodata: biased.nodata, quantile: 0.5 });
    expect(bad.rms).toBeGreaterThan(2.5);
    expect(bad.rms).toBeGreaterThan(good.rms * 100);
  });

  it('reversed threshold comparison produces a large calibration error', () => {
    const ens = makeStepEnsemble({ nx: 8, ny: 4, nz: 4, nMembers: 30, seed: 104, spread: 1.0 });
    const thrRequest: StatRequest = { mode: 'threshold', quantile: 0.5, threshold: 15, side: 'above' };
    const field = computeField(analyseEnsemble(ens), thrRequest, fieldOpts);
    const reversed = faultReversedThreshold(field);
    const cal = probabilityCalibrationError(ens, {
      reported: reversed.fractionUnweighted,
      nodata: reversed.nodata,
      threshold: 15,
      side: 'above',
    });
    // Step field fractions are ~0 on the low half and ~1 on the high half;
    // reversing makes the error close to 1 almost everywhere.
    expect(cal.rms).toBeGreaterThan(0.8);
  });

  it('treating missing as zero breaks the per-position support cardinality', () => {
    const ens = makeStepEnsemble({ nx: 6, ny: 4, nz: 4, nMembers: 12, seed: 105 });
    const target = 17;
    const removed = [0, 1, 2].map((member) => ({
      member,
      voxel: target,
      value: ens.values[member * ens.shape.nx * ens.shape.ny * ens.shape.nz + target],
    }));
    const { ensemble: damaged } = injectCustomMissingness(ens, removed);
    const faulty = faultMissingAsZero(damaged);
    const baseOpts = { request, field: fieldOpts, pointTolerance: 1e-4, boundTolerance: 1e-4 };
    // The honest damaged ensemble is judged against its own (truthful) masks.
    const honestReport = acceptEnsemble(damaged, baseOpts);
    // The fault-injected field is judged against the pristine, un-deleted truth.
    const faultyReport = acceptField(
      faulty,
      computeField(analyseEnsemble(faulty), request, fieldOpts),
      { ...baseOpts, truthEnsemble: ens },
    );
    expect(honestReport.accepted).toBe(true);
    expect(faultyReport.accepted).toBe(false);
    // The fault inflates support at exactly the damaged voxel.
    expect(faultyReport.verdicts[target].support).toBe(12);
    expect(honestReport.verdicts[target].support).toBe(9);
  });

  it('full-count normalisation biases fractions where support is partial', () => {
    const ens = makeStepEnsemble({ nx: 6, ny: 4, nz: 4, nMembers: 10, seed: 106 });
    const target = 47; // ijk (5,3,1): high-x voxel, every present member above 15
    const removed = [0, 1, 2, 3, 4].map((member) => ({
      member,
      voxel: target,
      value: ens.values[member * ens.shape.nx * ens.shape.ny * ens.shape.nz + target],
    }));
    const { ensemble: damaged } = injectCustomMissingness(ens, removed);
    const thrRequest: StatRequest = { mode: 'threshold', quantile: 0.5, threshold: 15, side: 'above' };
    const field = computeField(analyseEnsemble(damaged), thrRequest, fieldOpts);
    expect(field.fractionUnweighted[target]).toBeCloseTo(1, 6); // honest: 5/5
    const faulty = faultNormaliseByFullCount(field, 10);
    expect(faulty.fractionUnweighted[target]).toBeCloseTo(0.5, 6); // buggy: 5/10
    const cal = probabilityCalibrationError(damaged, {
      reported: faulty.fractionUnweighted,
      nodata: faulty.nodata,
      threshold: 15,
      side: 'above',
    });
    expect(cal.maxAbs).toBeGreaterThan(0.4);
  });

  it('over-confident band collapses the analytic coverage rate', () => {
    const ens = makeStepEnsemble({ nx: 10, ny: 6, nz: 6, nMembers: 40, seed: 107, spread: 2 });
    const field = computeField(analyseEnsemble(ens), request, fieldOpts);
    const expected = expectedQuantileField(ens, 0.5);
    const honest = bandCoverage(expected, field.intervalLow, field.intervalHigh, field.nodata);
    const shrunk = faultOverconfidentBand(field, 0.1);
    const cheated = bandCoverage(expected, shrunk.intervalLow, shrunk.intervalHigh, shrunk.nodata);
    expect(honest.rate).toBeGreaterThan(0.95);
    expect(cheated.rate).toBeLessThan(honest.rate - 0.2);
  });

  it('hidden-undetermined fault is rejected while the honest field passes', () => {
    const ens = makeStepEnsemble({ nx: 5, ny: 4, nz: 4, nMembers: 8, seed: 108 });
    const target = 11;
    const removed = [0, 1, 2].map((member) => ({
      member,
      voxel: target,
      value: ens.values[member * ens.shape.nx * ens.shape.ny * ens.shape.nz + target],
    }));
    const { ensemble: damaged } = injectCustomMissingness(ens, removed);
    const field = computeField(analyseEnsemble(damaged), request, fieldOpts);
    const hidden = faultHideUndetermined(field);
    const opts = { request, field: fieldOpts, pointTolerance: 1e-4, boundTolerance: 1e-4 };
    expect(acceptEnsemble(damaged, opts).accepted).toBe(true);
    expect(acceptField(damaged, hidden, opts).accepted).toBe(false);
  });
});

describe('permutation invariants of the metrics', () => {
  it('quantile bias and calibration error are invariant to member permutation', () => {
    const ens = injectRandomMissingness(
      makeStepEnsemble({ nx: 6, ny: 4, nz: 4, nMembers: 12, seed: 109 }),
      18,
      109,
    ).ensemble;
    const shuffled = permuteMembers(ens, seededPermutation(ens.members.length, 3));
    const field1 = computeField(analyseEnsemble(ens), request, fieldOpts);
    const field2 = computeField(analyseEnsemble(shuffled), request, fieldOpts);
    const b1 = quantileBias(ens, { reported: field1.quantile, nodata: field1.nodata, quantile: 0.5 });
    const b2 = quantileBias(shuffled, { reported: field2.quantile, nodata: field2.nodata, quantile: 0.5 });
    expect(b2.rms).toBeCloseTo(b1.rms, 8);
    const c1 = probabilityCalibrationError(ens, {
      reported: field1.fractionUnweighted, nodata: field1.nodata, threshold: 15, side: 'above',
    });
    const c2 = probabilityCalibrationError(shuffled, {
      reported: field2.fractionUnweighted, nodata: field2.nodata, threshold: 15, side: 'above',
    });
    expect(c2.rms).toBeCloseTo(c1.rms, 8);
  });
});

describe('independent reference is derived from raw values, not the kernel', () => {
  it('expected quantile field matches a hand-known multiset at its target', () => {
    const group = makeKnownSampleGroup([2, 4, 6, 8, 10]);
    const expected = expectedQuantileField(group.ensemble, 0.5);
    // Midpoint estimator median of five values lands on the middle value 6.
    expect(expected[group.targetVoxel]).toBeCloseTo(6, 8);
  });
});
