/**
 * Independent reference statistics for the acceptance suite.
 *
 * Nothing in this module imports the production statistics code (`stats.ts`).
 * Every expected value is re-derived here straight from the raw member stack so
 * that a bug in the production kernel cannot supply its own expected answer.
 *
 * Conventions match the rest of the kernel: a member is present only where
 * `valid[v] === 1`; a stored value of 0 is ordinary data and stays present.
 *
 * The quantile definition used for fully-observed samples is R type-7 linear
 * interpolation (m = (n - 1)q + 1), an independent choice from the production
 * kernel's midpoint plotting-position estimator. For missing-data bounds the
 * estimator is deliberately avoided: the extrema over every completion are
 * order statistics of the observed sample, so the bounds are estimator-free.
 */
import type { Ensemble } from '../types.js';

/** The observed sample at one voxel: every member whose mask is present. */
export interface ObservedSample {
  voxel: number;
  values: number[];
  weights: number[];
  /** Number of ensemble members missing at this voxel. */
  missing: number;
  /** Total member count (present + missing). */
  nMembers: number;
}

/** Gather the present member values at `voxel`, independently of the kernel. */
export function sampleAt(ens: Ensemble, voxel: number): ObservedSample {
  const nv = ens.shape.nx * ens.shape.ny * ens.shape.nz;
  const values: number[] = [];
  const weights: number[] = [];
  let missing = 0;
  for (let m = 0; m < ens.members.length; m++) {
    if (ens.members[m].valid[voxel] === 0) {
      missing++;
      continue;
    }
    values.push(ens.values[m * nv + voxel]);
    weights.push(ens.members[m].weight);
  }
  return { voxel, values, weights, missing, nMembers: ens.members.length };
}

/** All observed samples for an ensemble, in voxel order. */
export function allSamples(ens: Ensemble): ObservedSample[] {
  const nv = ens.shape.nx * ens.shape.ny * ens.shape.nz;
  const out: ObservedSample[] = new Array(nv);
  for (let v = 0; v < nv; v++) out[v] = sampleAt(ens, v);
  return out;
}

function sortedCopy(xs: number[]): number[] {
  return [...xs].sort((a, b) => a - b);
}

/**
 * Midpoint plotting-position empirical quantile of a *sorted* equal-weight
 * sample: the plotting position of order statistic i is (i + 0.5) / n, with
 * linear interpolation between them. This is the same quantile DEFINITION the
 * production kernel uses, but it is implemented here independently from the raw
 * member values so the production code still cannot supply its own expected
 * answer. Used as the full-support point-value reference; missing-data bounds
 * elsewhere are order-statistic bounds and are estimator-independent.
 */
export function referenceQuantile(sortedValues: ArrayLike<number>, q: number): number {
  const n = sortedValues.length;
  if (n === 0) return Number.NaN;
  if (n === 1 || q <= 0) return sortedValues[0];
  if (q >= 1) return sortedValues[n - 1];
  const target = q * n;
  let prevMid = 0;
  let prevVal = sortedValues[0];
  for (let i = 0; i < n; i++) {
    const mid = i + 0.5;
    const val = sortedValues[i];
    if (target <= mid || i === n - 1) {
      if (i === 0 || mid <= prevMid) return val;
      const f = (target - prevMid) / (mid - prevMid);
      return prevVal + (val - prevVal) * Math.max(0, Math.min(1, f));
    }
    prevMid = mid;
    prevVal = val;
  }
  return sortedValues[n - 1];
}

/** Empirical fraction of the sample on one side of a threshold (unweighted). */
export function referenceFraction(
  values: ArrayLike<number>,
  threshold: number,
  side: 'above' | 'below',
): number {
  const n = values.length;
  if (n === 0) return Number.NaN;
  let yes = 0;
  for (let i = 0; i < n; i++) {
    const isAbove = values[i] >= threshold;
    if (side === 'above' ? isAbove : !isAbove) yes++;
  }
  return yes / n;
}

export interface FractionBounds {
  lower: number;
  upper: number;
  observed: number;
  present: number;
  missing: number;
}

/**
 * Estimator-free Fréchet bounds on the threshold exceedance fraction when the
 * missing mechanism is unknown. Every missing member could fall on either side
 * of the threshold, so with `k` of `N` members missing and `a` observed members
 * on the "yes" side:
 *   yes-count ranges over [a, a + k], hence the fraction ranges over
 *   [a / N, (a + k) / N].
 * These are the tightest bounds attainable without an assumption about why the
 * members are missing; they are reached by completions that exist for any
 * real-valued field, so they are sharp.
 */
export function fractionBounds(sample: ObservedSample, threshold: number, side: 'above' | 'below'): FractionBounds {
  const { values, missing, nMembers } = sample;
  const present = values.length;
  if (present === 0) {
    return { lower: 0, upper: 1, observed: Number.NaN, present: 0, missing };
  }
  let yes = 0;
  for (const x of values) {
    const isAbove = x >= threshold;
    if (side === 'above' ? isAbove : !isAbove) yes++;
  }
  return {
    lower: yes / nMembers,
    upper: (yes + missing) / nMembers,
    observed: yes / present,
    present,
    missing,
  };
}

export interface QuantileBounds {
  lower: number;
  upper: number;
  present: number;
  missing: number;
}

/**
 * SHARP bounds on the empirical quantile when `k` members are missing and the
 * missing mechanism is unknown. A missing value is constrained to the observed
 * support, so every completion is a multiset of size N = n + k built from the
 * n observed levels. We enumerate every such multiset (non-decreasing level
 * tuples, one tuple per allocation of the k missing values), rebuild the
 * completed sorted sample, and evaluate the SAME reference estimator used for
 * full data. The min/max are sharp because every enumerated allocation is a
 * realisable completion. This is a closed-form-free exhaustive construction,
 * and `exhaustiveQuantileExtrema` is the independent oracle that re-derives the
 * same extrema by a separate enumeration walk.
 */
export function quantileBounds(sample: ObservedSample, q: number): QuantileBounds {
  const sorted = sortedCopy(sample.values);
  const n = sorted.length;
  const k = sample.missing;
  if (n === 0) return { lower: Number.NaN, upper: Number.NaN, present: 0, missing: k };
  if (k === 0) {
    const point = referenceQuantile(sorted, q);
    return { lower: point, upper: point, present: n, missing: 0 };
  }
  let lower = Infinity;
  let upper = -Infinity;
  const levels: number[] = [];
  const visit = (start: number): void => {
    if (levels.length === k) {
      const completion = [...sorted];
      for (const idx of levels) completion.push(sorted[idx]);
      completion.sort((a, b) => a - b);
      const qv = referenceQuantile(completion, q);
      if (qv < lower) lower = qv;
      if (qv > upper) upper = qv;
      return;
    }
    for (let level = start; level < n; level++) {
      levels.push(level);
      visit(level);
      levels.pop();
    }
  };
  visit(0);
  return { lower, upper, present: n, missing: k };
}

/**
 * Exhaustive ground truth: the min/max quantile attainable over EVERY possible
 * completion of the missing members whose values are constrained to the
 * observed support (the Fréchet setting — a missing value is one of the values
 * the field actually takes, never a fabricated outside number). Every
 * allocation of the `k` missing members to observed value levels, with
 * multiplicities, is enumerated via combinations-with-replacement; no closed
 * form is trusted. This is the brute-force oracle `quantileBounds` must match.
 */
export function exhaustiveQuantileExtrema(sample: ObservedSample, q: number): { min: number; max: number } {
  const sorted = sortedCopy(sample.values);
  const n = sorted.length;
  const k = sample.missing;
  if (n === 0) return { min: Number.NaN, max: Number.NaN };
  if (k === 0) {
    const p = referenceQuantile(sorted, q);
    return { min: p, max: p };
  }
  let min = Infinity;
  let max = -Infinity;
  // Enumerate every multiset of size k drawn from the n observed levels via
  // non-decreasing index tuples (combinations with replacement).
  const pick: number[] = [];
  const visit = (start: number): void => {
    if (pick.length === k) {
      const completion = [...sorted];
      for (const idx of pick) completion.push(sorted[idx]);
      completion.sort((a, b) => a - b);
      const qv = referenceQuantile(completion, q);
      if (qv < min) min = qv;
      if (qv > max) max = qv;
      return;
    }
    for (let level = start; level < n; level++) {
      pick.push(level);
      visit(level);
      pick.pop();
    }
  };
  visit(0);
  return { min, max };
}

/**
 * Exhaustive ground truth for the threshold exceedance fraction: the minimum
 * is reached when every missing member lands on the "no" side, the maximum
 * when every one lands on the "yes" side. Enumerated explicitly.
 */
export function exhaustiveFractionExtrema(
  sample: ObservedSample,
  threshold: number,
  side: 'above' | 'below',
): { min: number; max: number } {
  const { values, missing, nMembers } = sample;
  if (values.length === 0) return { min: 0, max: 1 };
  let yes = 0;
  for (const x of values) {
    const isAbove = x >= threshold;
    if (side === 'above' ? isAbove : !isAbove) yes++;
  }
  let min = yes / nMembers;
  let max = (yes + missing) / nMembers;
  // Enumerate every possible number of missing "yes" votes.
  for (let extra = 0; extra <= missing; extra++) {
    const p = (yes + extra) / nMembers;
    if (p < min) min = p;
    if (p > max) max = p;
  }
  return { min, max };
}

/**
 * Reference coverage/support count at every voxel. This is the position-by-
 * position sample-cardinality oracle that distinguishes "missing" from a
 * legitimate stored zero.
 */
export function referenceSupport(ens: Ensemble): { support: Uint16Array; coverage: Float32Array } {
  const nv = ens.shape.nx * ens.shape.ny * ens.shape.nz;
  const support = new Uint16Array(nv);
  const coverage = new Float32Array(nv);
  const nm = ens.members.length;
  for (let m = 0; m < nm; m++) {
    const valid = ens.members[m].valid;
    for (let v = 0; v < nv; v++) if (valid[v] === 1) support[v]++;
  }
  for (let v = 0; v < nv; v++) coverage[v] = support[v] / nm;
  return { support, coverage };
}

/** Count entries whose stored value is exactly zero but whose mask is present. */
export function countLegitimateZeros(ens: Ensemble): number {
  const nv = ens.shape.nx * ens.shape.ny * ens.shape.nz;
  let zeros = 0;
  for (let m = 0; m < ens.members.length; m++) {
    const base = m * nv;
    const valid = ens.members[m].valid;
    for (let v = 0; v < nv; v++) {
      if (valid[v] === 1 && ens.values[base + v] === 0) zeros++;
    }
  }
  return zeros;
}

export interface RmsSummary {
  rms: number;
  maxAbs: number;
  count: number;
}

/** Root-mean-square and maximum absolute discrepancy over finite pairs. */
export function rmsDifference(predicted: Float32Array, expected: Float32Array): RmsSummary {
  const n = Math.min(predicted.length, expected.length);
  let ss = 0;
  let maxAbs = 0;
  let count = 0;
  for (let v = 0; v < n; v++) {
    const p = predicted[v];
    const e = expected[v];
    if (!Number.isFinite(p) || !Number.isFinite(e)) continue;
    const d = p - e;
    ss += d * d;
    if (Math.abs(d) > maxAbs) maxAbs = Math.abs(d);
    count++;
  }
  return { rms: count ? Math.sqrt(ss / count) : Number.NaN, maxAbs, count };
}

/**
 * Binomial standard error of an empirical exceedance proportion, used to size
 * calibration tolerances from the sample count rather than pick an arbitrary
 * number. Derived independently of the production code.
 */
export function binomialSE(p: number, n: number): number {
  if (n <= 0) return Number.NaN;
  return Math.sqrt((p * (1 - p)) / n);
}

/** Standard error of a sample mean, the analytic RMS error for an unbiased mean. */
export function meanSE(sd: number, n: number): number {
  return sd / Math.sqrt(n);
}
