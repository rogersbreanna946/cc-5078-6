/**
 * Uncertainty metrics for the acceptance suite, with every expected value
 * derived independently of the production kernel.
 *
 * Two summary metrics are defined here and used throughout the acceptance
 * tests:
 *
 *  - quantile bias: the RMS discrepancy between a field's reported quantile
 *    and the independent reference quantile computed straight from the raw
 *    member values (R type-7 estimator on the fully observed ensemble).
 *
 *  - probability calibration error: the RMS discrepancy between a field's
 *    reported threshold exceedance fraction and the independent empirical
 *    fraction of raw member values on the chosen side of the threshold.
 *
 * Both metrics are pure functions of (raw ensemble, reported field), so they
 * can be pointed at a correct field (expect ~0, bounded by estimator noise) or
 * at a field with controlled faults injected (expect a large, positive error).
 */
import type { Ensemble } from '../types.js';
import {
  allSamples,
  referenceQuantile,
  referenceFraction,
  rmsDifference,
  type RmsSummary,
} from './reference.js';

export interface MetricInput {
  /** Reported per-voxel quantile or fraction field (production output under test). */
  reported: Float32Array;
  /** Per-voxel support mask: only finite, supported voxels enter the metric. */
  nodata: Uint8Array;
}

export interface QuantileBiasInput extends MetricInput {
  quantile: number;
}

/**
 * Independently expected quantile at every voxel, recomputed from the raw
 * members. This is the reference side of the quantile-bias metric and never
 * reads the production `EnsembleAnalysis`/`computeField` outputs.
 */
export function expectedQuantileField(ens: Ensemble, q: number): Float32Array {
  const nv = ens.shape.nx * ens.shape.ny * ens.shape.nz;
  const out = new Float32Array(nv);
  for (const sample of allSamples(ens)) {
    if (sample.values.length === 0) {
      out[sample.voxel] = Number.NaN;
      continue;
    }
    const sorted = [...sample.values].sort((a, b) => a - b);
    out[sample.voxel] = referenceQuantile(sorted, q);
  }
  return out;
}

/** Independently expected threshold exceedance fraction at every voxel. */
export function expectedFractionField(
  ens: Ensemble,
  threshold: number,
  side: 'above' | 'below',
): Float32Array {
  const nv = ens.shape.nx * ens.shape.ny * ens.shape.nz;
  const out = new Float32Array(nv);
  for (const sample of allSamples(ens)) {
    out[sample.voxel] =
      sample.values.length === 0 ? Number.NaN : referenceFraction(sample.values, threshold, side);
  }
  return out;
}

function maskFinite(values: Float32Array, nodata: Uint8Array): Float32Array {
  const out = new Float32Array(values.length);
  for (let v = 0; v < values.length; v++) {
    out[v] = nodata[v] === 1 ? Number.NaN : values[v];
  }
  return out;
}

/** RMS quantile bias of a reported field against the independent reference. */
export function quantileBias(ens: Ensemble, input: QuantileBiasInput): RmsSummary {
  const expected = expectedQuantileField(ens, input.quantile);
  const reported = maskFinite(input.reported, input.nodata);
  return rmsDifference(reported, expected);
}

export interface CalibrationInput extends MetricInput {
  threshold: number;
  side: 'above' | 'below';
}

/** RMS probability calibration error against the independent empirical fraction. */
export function probabilityCalibrationError(ens: Ensemble, input: CalibrationInput): RmsSummary {
  const expected = expectedFractionField(ens, input.threshold, input.side);
  const reported = maskFinite(input.reported, input.nodata);
  return rmsDifference(reported, expected);
}

/**
 * Coverage of an analytic distribution: the fraction of reference quantile
 * values that fall inside a reported [low, high] band. A calibrated band of a
 * stationary field should cover at the nominal rate; this counts directly.
 */
export function bandCoverage(
  expected: Float32Array,
  low: Float32Array,
  high: Float32Array,
  nodata: Uint8Array,
): { covered: number; total: number; rate: number } {
  let covered = 0;
  let total = 0;
  for (let v = 0; v < expected.length; v++) {
    if (nodata[v] === 1) continue;
    const e = expected[v];
    if (!Number.isFinite(e) || !Number.isFinite(low[v]) || !Number.isFinite(high[v])) continue;
    total++;
    if (e >= low[v] - 1e-9 && e <= high[v] + 1e-9) covered++;
  }
  return { covered, total, rate: total ? covered / total : Number.NaN };
}
