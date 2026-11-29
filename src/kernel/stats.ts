import type { Ensemble, EnsembleAnalysis, StatRequest } from './types.js';

export const NODATA = Number.NaN;

/**
 * Analyse an ensemble into per-voxel support, weighted/unweighted moments and a
 * pre-sorted per-voxel distribution. Sorting once makes later quantile/threshold
 * changes cheap and keeps every statistic derived from the raw member values.
 *
 * Missing members (`valid[i] === 0`) are excluded from support and moments. A
 * member's weight is used as a reliability weight, never as a substitute for a
 * measured value.
 */
export function analyseEnsemble(ens: Ensemble): EnsembleAnalysis {
  const { nx, ny, nz } = ens.shape;
  const nv = nx * ny * nz;
  const nm = ens.members.length;
  if (nm === 0) throw new Error('ensemble has no members');
  if (ens.values.length !== nm * nv) {
    throw new Error(`values length ${ens.values.length} != members*nvoxels ${nm * nv}`);
  }

  const support = new Uint16Array(nv);
  const meanW = new Float32Array(nv);
  const meanU = new Float32Array(nv);
  const stdW = new Float32Array(nv);
  const stdU = new Float32Array(nv);
  const effN = new Float32Array(nv);
  const totalWeight = new Float32Array(nv);
  const sumW2 = new Float32Array(nv);
  const nodata = new Uint8Array(nv);

  // First pass: weighted sums for mean, plus support and weight bookkeeping.
  for (let m = 0; m < nm; m++) {
    const w = ens.members[m].weight;
    if (!(w >= 0)) throw new Error(`member ${m} has negative weight`);
    const valid = ens.members[m].valid;
    const base = m * nv;
    for (let v = 0; v < nv; v++) {
      if (valid[v] === 0) continue;
      const x = ens.values[base + v];
      support[v]++;
      totalWeight[v] += w;
      sumW2[v] += w * w;
      meanW[v] += w * x;
      meanU[v] += x;
    }
  }

  for (let v = 0; v < nv; v++) {
    const n = support[v];
    if (n === 0) {
      nodata[v] = 1;
      meanW[v] = NODATA;
      meanU[v] = NODATA;
      stdW[v] = NODATA;
      stdU[v] = NODATA;
      effN[v] = 0;
      totalWeight[v] = 0;
      continue;
    }
    const tw = totalWeight[v];
    if (tw > 0) meanW[v] /= tw;
    else meanW[v] = meanU[v] / n; // all-zero weights: fall back to unweighted
    meanU[v] /= n;
    effN[v] = tw > 0 ? (tw * tw) / sumW2[v] : n;
  }

  // Second pass: weighted and unweighted variances about their own means.
  const varW = new Float32Array(nv);
  const varU = new Float32Array(nv);
  for (let m = 0; m < nm; m++) {
    const w = ens.members[m].weight;
    const valid = ens.members[m].valid;
    const base = m * nv;
    for (let v = 0; v < nv; v++) {
      if (valid[v] === 0) continue;
      const dW = ens.values[base + v] - meanW[v];
      const dU = ens.values[base + v] - meanU[v];
      varW[v] += w * dW * dW;
      varU[v] += dU * dU;
    }
  }
  for (let v = 0; v < nv; v++) {
    const n = support[v];
    if (n === 0) continue;
    const tw = totalWeight[v];
    // Unbiased weighted variance (reduces to the sample variance for equal weights).
    const denomW = tw > 0 ? tw - sumW2[v] / tw : 0;
    stdW[v] = denomW > 0 ? Math.sqrt(varW[v] / denomW) : 0;
    stdU[v] = n >= 2 ? Math.sqrt(varU[v] / (n - 1)) : 0;
  }

  // Per-voxel sorted distributions. Invalid members are pushed past `count`.
  const distValues = new Float32Array(nv * nm);
  const distWeights = new Float32Array(nv * nm);
  const count = new Uint16Array(nv);
  const scratchV = new Float64Array(nm);
  const scratchW = new Float64Array(nm);

  for (let v = 0; v < nv; v++) {
    const n = support[v];
    count[v] = n;
    if (n === 0) continue;
    // Gather valid member values + weights.
    let k = 0;
    for (let m = 0; m < nm; m++) {
      if (ens.members[m].valid[v] === 0) continue;
      scratchV[k] = ens.values[m * nv + v];
      scratchW[k] = ens.members[m].weight;
      k++;
    }
    // Insertion sort (n is small) by value.
    for (let i = 1; i < n; i++) {
      const vi = scratchV[i];
      const wi = scratchW[i];
      let j = i - 1;
      while (j >= 0 && scratchV[j] > vi) {
        scratchV[j + 1] = scratchV[j];
        scratchW[j + 1] = scratchW[j];
        j--;
      }
      scratchV[j + 1] = vi;
      scratchW[j + 1] = wi;
    }
    const off = v * nm;
    for (let i = 0; i < n; i++) {
      distValues[off + i] = scratchV[i];
      distWeights[off + i] = scratchW[i];
    }
  }

  const coverage = new Float32Array(nv);
  for (let v = 0; v < nv; v++) coverage[v] = support[v] / nm;

  return {
    shape: ens.shape,
    nMembers: nm,
    support,
    nodata,
    meanWeighted: meanW,
    meanUnweighted: meanU,
    stdWeighted: stdW,
    stdUnweighted: stdU,
    effectiveN: effN,
    coverage,
    distributions: { values: distValues, weights: distWeights, count, stride: nm },
  };
}

/**
 * Weighted quantile from a pre-sorted stride slice. Uses midpoint plotting
 * positions so the result is a smooth, monotone function of q. With equal
 * weights this approaches the standard median-unbiased sample quantile.
 */
export function quantileSorted(
  values: Float32Array,
  weights: Float32Array,
  offset: number,
  n: number,
  q: number,
): number {
  if (n === 0) return NODATA;
  if (n === 1 || q <= 0) return values[offset];
  if (q >= 1) return values[offset + n - 1];

  let total = 0;
  for (let i = 0; i < n; i++) total += weights[offset + i];
  if (!(total > 0)) {
    // Degenerate weights: fall back to index-space interpolation.
    const pos = q * (n - 1);
    const lo = Math.floor(pos);
    const hi = Math.min(n - 1, lo + 1);
    const f = pos - lo;
    return values[offset + lo] * (1 - f) + values[offset + hi] * f;
  }

  // Cumulative midpoint positions m_i = (c_{i-1} + c_i) / 2, in plotting units.
  // Midpoints are >= 0.5/n, so the first interval handles q below the first midpoint.
  const target = q * total;
  let cum = 0;
  let prevMid = 0;
  let prevVal = values[offset];
  for (let i = 0; i < n; i++) {
    const w = weights[offset + i];
    const mid = cum + w / 2;
    const val = values[offset + i];
    if (target <= mid || i === n - 1) {
      if (i === 0 || mid <= prevMid) return val;
      const f = (target - prevMid) / (mid - prevMid);
      return prevVal + (val - prevVal) * clamp01(f);
    }
    prevMid = mid;
    prevVal = val;
    cum += w;
  }
  return values[offset + n - 1];
}

/**
 * Empirical fraction of valid samples on one side of `threshold` in a sorted
 * slice. Semantics partition the samples exactly:
 *   side 'above' -> value >= threshold
 *   side 'below' -> value <  threshold
 * Returns both weighted and unweighted proportions (NaN for n == 0).
 */
export function fractionSorted(
  values: Float32Array,
  weights: Float32Array,
  offset: number,
  n: number,
  threshold: number,
  side: 'above' | 'below',
): { weighted: number; unweighted: number; count: number } {
  if (n === 0) return { weighted: NODATA, unweighted: NODATA, count: 0 };
  // First index with value >= threshold (lower bound).
  let lo = 0;
  let hi = n;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (values[offset + mid] >= threshold) hi = mid;
    else lo = mid + 1;
  }
  const split = lo;
  const yes = side === 'above' ? n - split : split;
  let tw = 0;
  let wyes = 0;
  for (let i = 0; i < n; i++) {
    const w = weights[offset + i];
    tw += w;
    if (side === 'above' ? i >= split : i < split) wyes += w;
  }
  return {
    weighted: tw > 0 ? wyes / tw : yes / n,
    unweighted: yes / n,
    count: yes,
  };
}

/** Statistics the viewport needs after a mode/level change. */
export interface FieldResult {
  request: StatRequest;
  scalar: Float32Array; // colouring field: quantile value or fraction
  quantile: Float32Array; // Q at the requested quantile
  intervalLow: Float32Array; // Q(low)
  intervalHigh: Float32Array; // Q(high)
  fractionWeighted: Float32Array;
  fractionUnweighted: Float32Array;
  mean: Float32Array;
  std: Float32Array;
  support: Uint16Array;
  coverage: Float32Array;
  effectiveN: Float32Array;
  nodata: Uint8Array;
  lowSupport: Uint8Array;
  /** Interval is only formed where coverage >= minCoverage; elsewhere unflagged. */
  intervalUndetermined: Uint8Array;
  scalarRange: { min: number; max: number };
  scalarLabel: string;
  scalarUnit: string;
}

export interface FieldOptions {
  lowerQuantile: number;
  upperQuantile: number;
  minCoverage: number;
  minSupport: number;
}

/**
 * Turn an analysis into a renderable field. `fraction` is always computed from
 * the valid member values; it is an empirical proportion, not a confidence
 * bound. `intervalUndetermined` marks voxels where coverage is too low for the
 * quantile interval to be trusted even though support is non-zero.
 */
export function computeField(
  analysis: EnsembleAnalysis,
  request: StatRequest,
  opts: FieldOptions,
): FieldResult {
  const nv = analysis.support.length;
  const nm = analysis.nMembers;
  const { values, weights, count } = analysis.distributions;
  const quantile = new Float32Array(nv);
  const intervalLow = new Float32Array(nv);
  const intervalHigh = new Float32Array(nv);
  const fractionWeighted = new Float32Array(nv);
  const fractionUnweighted = new Float32Array(nv);
  const scalar = new Float32Array(nv);
  const lowSupport = new Uint8Array(nv);
  const intervalUndetermined = new Uint8Array(nv);

  const q = clamp01(request.quantile);
  const qLo = clamp01(Math.min(opts.lowerQuantile, opts.upperQuantile));
  const qHi = clamp01(Math.max(opts.lowerQuantile, opts.upperQuantile));

  for (let v = 0; v < nv; v++) {
    const n = count[v];
    const off = v * nm;
    if (n === 0) {
      quantile[v] = NODATA;
      intervalLow[v] = NODATA;
      intervalHigh[v] = NODATA;
      fractionWeighted[v] = NODATA;
      fractionUnweighted[v] = NODATA;
      scalar[v] = NODATA;
      lowSupport[v] = 1;
      intervalUndetermined[v] = 1;
      continue;
    }
    const qv = quantileSorted(values, weights, off, n, q);
    quantile[v] = qv;
    const lo = quantileSorted(values, weights, off, n, qLo);
    const hi = quantileSorted(values, weights, off, n, qHi);
    intervalLow[v] = lo;
    intervalHigh[v] = hi;
    const fr = fractionSorted(values, weights, off, n, request.threshold, request.side);
    fractionWeighted[v] = fr.weighted;
    fractionUnweighted[v] = fr.unweighted;

    lowSupport[v] = n < opts.minSupport ? 1 : 0;
    intervalUndetermined[v] =
      lowSupport[v] === 1 || analysis.coverage[v] < opts.minCoverage ? 1 : 0;

    scalar[v] = request.mode === 'quantile' ? qv : fr.weighted;
  }

  let min = Infinity;
  let max = -Infinity;
  for (let v = 0; v < nv; v++) {
    const s = scalar[v];
    if (!Number.isFinite(s)) continue;
    if (s < min) min = s;
    if (s > max) max = s;
  }
  if (!Number.isFinite(min)) {
    min = 0;
    max = 1;
  }

  return {
    request,
    scalar,
    quantile,
    intervalLow,
    intervalHigh,
    fractionWeighted,
    fractionUnweighted,
    mean: analysis.meanWeighted,
    std: analysis.stdWeighted,
    support: analysis.support,
    coverage: analysis.coverage,
    effectiveN: analysis.effectiveN,
    nodata: analysis.nodata,
    lowSupport,
    intervalUndetermined,
    scalarRange: { min, max },
    scalarLabel:
      request.mode === 'quantile'
        ? `Q${(q * 100).toFixed(0)} of member values`
        : `Fraction of members ${request.side} ${request.threshold}`,
    scalarUnit: request.mode === 'quantile' ? 'value' : 'proportion',
  };
}

function clamp01(x: number): number {
  if (!Number.isFinite(x)) return 0.5;
  return x < 0 ? 0 : x > 1 ? 1 : x;
}
