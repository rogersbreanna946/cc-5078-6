/**
 * Controlled faults for acceptance testing.
 *
 * The acceptance suite must not pass because the implementation happens to
 * agree with itself: these mutators inject the precise, realistic bugs a
 * reviewer is worried about — missing values silently treated as zero, a
 * reversed threshold comparison, over-confident bands, shuffled support. Each
 * mutator returns a new object; the inputs are never modified.
 */
import type { Ensemble } from '../types.js';
import type { FieldResult } from '../stats.js';

/**
 * FAULT: treat every missing member as a measured zero instead of excluding it.
 * This is the "wrong normalisation" bug — support is overstated and means,
 * fractions and quantiles are pulled toward zero exactly where data is absent.
 * The reference support counts expose it position by position.
 */
export function faultMissingAsZero(ens: Ensemble): Ensemble {
  const nv = ens.shape.nx * ens.shape.ny * ens.shape.nz;
  const values = new Float32Array(ens.values);
  const members = ens.members.map((m, mi) => {
    const valid = new Uint8Array(m.valid).fill(1);
    for (let v = 0; v < nv; v++) {
      if (m.valid[v] === 0) values[mi * nv + v] = 0;
    }
    return { ...m, valid };
  });
  return { ...ens, members, values, source: `${ens.source} [FAULT: missing treated as zero]` };
}

/**
 * FAULT: reverse the threshold comparison direction. `above` (value >= t) is
 * computed as the below fraction and vice versa, which is only invisible when
 * the true fraction is exactly 0.5.
 */
export function faultReversedThreshold(field: FieldResult): FieldResult {
  const reverse = (a: Float32Array): Float32Array => {
    const out = new Float32Array(a.length);
    for (let v = 0; v < a.length; v++) {
      out[v] = Number.isFinite(a[v]) ? 1 - a[v] : a[v];
    }
    return out;
  };
  return {
    ...field,
    scalar: reverse(field.scalar),
    fractionWeighted: reverse(field.fractionWeighted),
    fractionUnweighted: reverse(field.fractionUnweighted),
    request: { ...field.request, side: field.request.side === 'above' ? 'below' : 'above' },
  };
}

/**
 * FAULT: shrink the quantile band toward its midpoint, claiming a confidence
 * the sample does not support. The band's nominal coverage must collapse.
 */
export function faultOverconfidentBand(field: FieldResult, shrink = 0.25): FieldResult {
  const low = new Float32Array(field.intervalLow.length);
  const high = new Float32Array(field.intervalHigh.length);
  for (let v = 0; v < low.length; v++) {
    const lo = field.intervalLow[v];
    const hi = field.intervalHigh[v];
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
      low[v] = lo;
      high[v] = hi;
      continue;
    }
    const mid = (lo + hi) / 2;
    low[v] = mid - (mid - lo) * shrink;
    high[v] = mid + (hi - mid) * shrink;
  }
  return { ...field, intervalLow: low, intervalHigh: high };
}

/**
 * FAULT: re-normalise fractions by the full member count even where members
 * are missing, instead of by the present count. Fractions are biased low
 * wherever support is partial; support/coverage arrays are left untouched so a
 * cardinality cross-check can pinpoint the inconsistency.
 */
export function faultNormaliseByFullCount(field: FieldResult, nMembers: number): FieldResult {
  const scale = (a: Float32Array): Float32Array => {
    const out = new Float32Array(a.length);
    for (let v = 0; v < a.length; v++) {
      if (!Number.isFinite(a[v])) {
        out[v] = a[v];
        continue;
      }
      out[v] = a[v] * (field.support[v] / nMembers);
    }
    return out;
  };
  return {
    ...field,
    scalar: scale(field.scalar),
    fractionWeighted: scale(field.fractionWeighted),
    fractionUnweighted: scale(field.fractionUnweighted),
  };
}

/**
 * FAULT: declare every partially-supported voxel fully determined, hiding the
 * undetermined region. Support numbers stay honest, but the confidence map
 * lies. The acceptance check compares this against the reference bounds.
 */
export function faultHideUndetermined(field: FieldResult): FieldResult {
  return { ...field, intervalUndetermined: new Uint8Array(field.intervalUndetermined.length) };
}

/**
 * FAULT: add a fixed bias to every reported scalar, simulating a miscalibrated
 * colormap pipeline. Both uncertainty metrics must flag it.
 */
export function faultScalarBias(field: FieldResult, bias: number): FieldResult {
  const shift = (a: Float32Array): Float32Array => {
    const out = new Float32Array(a.length);
    for (let v = 0; v < a.length; v++) out[v] = Number.isFinite(a[v]) ? a[v] + bias : a[v];
    return out;
  };
  const min = Number.isFinite(field.scalarRange.min) ? field.scalarRange.min + bias : field.scalarRange.min;
  const max = Number.isFinite(field.scalarRange.max) ? field.scalarRange.max + bias : field.scalarRange.max;
  return {
    ...field,
    scalar: shift(field.scalar),
    quantile: shift(field.quantile),
    scalarRange: { min, max },
  };
}
