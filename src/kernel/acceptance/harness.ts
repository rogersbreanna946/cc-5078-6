/**
 * Ensemble statistics acceptance harness.
 *
 * This is the executable version of the acceptance brief. It drives the real
 * production kernel (`analyseEnsemble`/`computeField`) but judges every output
 * against the independent reference in `reference.ts`, which never imports the
 * production statistics code.
 *
 * Decision rule at every voxel:
 *
 *  - full members recoverable (support == nMembers): the reported quantile and
 *    fraction must match the independent reference point values;
 *  - missing mechanism unknown (support < nMembers): no point value is
 *    demanded. The reported statistics must be consistent with the sharp
 *    Fréchet bounds, and the voxel must be flagged undetermined exactly when
 *    its coverage falls below the requested minimum.
 *
 * The harness also performs pointwise exhaustive verification of the bound
 * formulas and an adversarial search for a missing-member subset that makes the
 * production confidence-band classification wrong.
 */
import type { Ensemble, StatRequest } from '../types.js';
import { analyseEnsemble, computeField, type FieldOptions, type FieldResult } from '../stats.js';
import {
  allSamples,
  exhaustiveFractionExtrema,
  exhaustiveQuantileExtrema,
  fractionBounds,
  quantileBounds,
  referenceFraction,
  referenceQuantile,
  referenceSupport,
} from './reference.js';
import { injectCustomMissingness, type MissingEntry } from './missingness.js';

export interface AcceptanceOptions {
  request: StatRequest;
  field: FieldOptions;
  /** Absolute tolerance for the full-support point-value comparison. */
  pointTolerance: number;
  /** Tolerance for bound containment (guards float rounding only). */
  boundTolerance: number;
  /**
   * Optional pristine ensemble whose masks are the ground truth. When the
   * field under test was produced from a fault-injected ensemble (e.g. missing
   * values silently treated as zero), pass the original, un-deleted ensemble
   * here so reference support and coverage are taken from truth rather than
   * from the contaminated masks the field happened to report.
   */
  truthEnsemble?: Ensemble;
}

export interface VoxelVerdict {
  voxel: number;
  support: number;
  nMembers: number;
  fullSupport: boolean;
  /** Failures found at this voxel; empty means accepted. */
  failures: string[];
}

export interface AcceptanceReport {
  accepted: boolean;
  voxels: number;
  fullSupportVoxels: number;
  partialSupportVoxels: number;
  noSupportVoxels: number;
  verdicts: VoxelVerdict[];
  failures: string[];
}

const EPS = 1e-6;

/** Run the production kernel and accept its output against the reference. */
export function acceptEnsemble(ens: Ensemble, opts: AcceptanceOptions): AcceptanceReport {
  const analysis = analyseEnsemble(ens);
  const field = computeField(analysis, opts.request, opts.field);
  return acceptField(ens, field, opts);
}

/**
 * Judge an already-computed production field against the independent reference.
 * `ens` is the ensemble the field was computed from; when a separate pristine
 * `opts.truthEnsemble` is supplied, reference support/coverage and full-support
 * expectations are derived from that truth instead.
 */
export function acceptField(ens: Ensemble, field: FieldResult, opts: AcceptanceOptions): AcceptanceReport {
  const truth = opts.truthEnsemble ?? ens;
  const samples = allSamples(ens);
  const { support: refSupport } = referenceSupport(truth);
  const { support: measuredMaskSupport } = referenceSupport(ens);
  const truthSamples = allSamples(truth);
  const verdicts: VoxelVerdict[] = [];
  const failures: string[] = [];
  let full = 0;
  let partial = 0;
  let none = 0;

  for (const sample of samples) {
    const v = sample.voxel;
    const truthSample = truthSamples[v];
    const verdict: VoxelVerdict = {
      voxel: v,
      support: sample.values.length,
      nMembers: sample.nMembers,
      fullSupport: truthSample.missing === 0,
      failures: [],
    };

    // Cardinality first. The production support must match BOTH the count
    // implied by the masks it was given AND the truth-mask count. The second
    // comparison is the missing-vs-zero trap: a field that fabricates present
    // values for missing members reports support above the truth even though
    // its own (contaminated) masks are internally consistent.
    if (field.support[v] !== measuredMaskSupport[v]) {
      verdict.failures.push(
        `support ${field.support[v]} != mask count ${measuredMaskSupport[v]}`,
      );
    }
    if (field.support[v] !== refSupport[v]) {
      verdict.failures.push(
        `support ${field.support[v]} != reference ${refSupport[v]} (missing/zero confusion?)`,
      );
    }
    const expectedCoverage = refSupport[v] / sample.nMembers;
    if (Math.abs(field.coverage[v] - expectedCoverage) > EPS) {
      verdict.failures.push(`coverage ${field.coverage[v]} != reference ${expectedCoverage}`);
    }

    if (truthSample.values.length === 0) {
      none++;
      if (field.nodata[v] !== 1) verdict.failures.push('no-evidence voxel not flagged nodata');
      if (Number.isFinite(field.scalar[v])) verdict.failures.push('scalar is finite at a no-evidence voxel');
      pushFailures(failures, v, verdict.failures);
      verdicts.push(verdict);
      continue;
    }

    if (truthSample.missing === 0) {
      full++;
      checkFullSupport(truthSample, field, opts, verdict);
    } else {
      partial++;
      checkPartialSupport(sample, truthSample, field, opts, verdict);
    }
    pushFailures(failures, v, verdict.failures);
    verdicts.push(verdict);
  }

  return {
    accepted: failures.length === 0,
    voxels: samples.length,
    fullSupportVoxels: full,
    partialSupportVoxels: partial,
    noSupportVoxels: none,
    verdicts,
    failures,
  };
}

function pushFailures(failures: string[], voxel: number, msgs: string[]): void {
  for (const m of msgs) failures.push(`voxel ${voxel}: ${m}`);
}

function checkFullSupport(
  sample: ReturnType<typeof allSamples>[number],
  field: FieldResult,
  opts: AcceptanceOptions,
  verdict: VoxelVerdict,
): void {
  const v = sample.voxel;
  const sorted = [...sample.values].sort((a, b) => a - b);

  // Quantile point value against the independent type-7 reference.
  const refQ = referenceQuantile(sorted, opts.request.quantile);
  if (Math.abs(field.quantile[v] - refQ) > opts.pointTolerance) {
    verdict.failures.push(`quantile ${field.quantile[v]} != reference ${refQ}`);
  }
  // Band endpoints against the same independent estimator.
  const refLo = referenceQuantile(sorted, opts.field.lowerQuantile);
  const refHi = referenceQuantile(sorted, opts.field.upperQuantile);
  if (Math.abs(field.intervalLow[v] - refLo) > opts.pointTolerance) {
    verdict.failures.push(`interval low ${field.intervalLow[v]} != reference ${refLo}`);
  }
  if (Math.abs(field.intervalHigh[v] - refHi) > opts.pointTolerance) {
    verdict.failures.push(`interval high ${field.intervalHigh[v]} != reference ${refHi}`);
  }
  // Fraction point value against the independently counted proportion.
  const refF = referenceFraction(sample.values, opts.request.threshold, opts.request.side);
  if (Math.abs(field.fractionUnweighted[v] - refF) > opts.pointTolerance) {
    verdict.failures.push(
      `fraction ${field.fractionUnweighted[v]} != reference ${refF} (threshold direction?)`,
    );
  }
  // Full support is always determined.
  if (field.intervalUndetermined[v] === 1) {
    verdict.failures.push('full-support voxel wrongly flagged undetermined');
  }
}

function checkPartialSupport(
  sample: ReturnType<typeof allSamples>[number],
  truthSample: ReturnType<typeof allSamples>[number],
  field: FieldResult,
  opts: AcceptanceOptions,
  verdict: VoxelVerdict,
): void {
  const v = sample.voxel;
  const tol = opts.boundTolerance;

  // The observed quantile must sit inside the sharp Fréchet bounds derived
  // from the values the field actually had available.
  const qb = quantileBounds(sample, opts.request.quantile);
  const qv = field.quantile[v];
  if (qv < qb.lower - tol || qv > qb.upper + tol) {
    verdict.failures.push(`quantile ${qv} outside reference bounds [${qb.lower}, ${qb.upper}]`);
  }
  const lb = quantileBounds(sample, opts.field.lowerQuantile);
  const hb = quantileBounds(sample, opts.field.upperQuantile);
  if (field.intervalLow[v] < lb.lower - tol || field.intervalLow[v] > lb.upper + tol) {
    verdict.failures.push(`interval low ${field.intervalLow[v]} outside bounds [${lb.lower}, ${lb.upper}]`);
  }
  if (field.intervalHigh[v] < hb.lower - tol || field.intervalHigh[v] > hb.upper + tol) {
    verdict.failures.push(`interval high ${field.intervalHigh[v]} outside bounds [${hb.lower}, ${hb.upper}]`);
  }

  // The reported fraction must sit inside the exhaustive exceedance bounds.
  const fb = fractionBounds(sample, opts.request.threshold, opts.request.side);
  const fr = field.fractionUnweighted[v];
  if (fr < fb.lower - tol || fr > fb.upper + tol) {
    verdict.failures.push(`fraction ${fr} outside reference bounds [${fb.lower}, ${fb.upper}]`);
  }

  // The undetermined flag must track the production rule exactly: a voxel is
  // undetermined when support is below the minimum-support floor OR coverage is
  // below the minimum-coverage threshold. The reference evaluates the same two
  // conditions from the truth masks so a field cannot clear the flag by
  // fabricating support for missing entries.
  const truthSupport = truthSample.values.length;
  // Compare against the Float32-rounded coverage the production kernel actually
  // stores: 7/10 rounds to just below 0.7 in Float32, so a JS-number comparison
  // would disagree with the kernel's threshold test at the exact boundary.
  const storedCoverage = Math.fround(truthSupport / truthSample.nMembers);
  const shouldBeUndetermined =
    truthSupport < opts.field.minSupport || storedCoverage < opts.field.minCoverage;
  const isUndetermined = field.intervalUndetermined[v] === 1;
  if (shouldBeUndetermined !== isUndetermined) {
    verdict.failures.push(
      `undetermined flag ${isUndetermined} but reference rule says ${shouldBeUndetermined}`,
    );
  }
}

/**
 * Pointwise exhaustive check: at every partially observed voxel the closed-form
 * bounds must equal the extrema found by enumerating every completion. This
 * refuses a "smooth heatmap" pass — bound correctness is proven per voxel, not
 * inferred from an aggregate image looking plausible.
 */
export function verifyBoundsExhaustively(ens: Ensemble, request: StatRequest): {
  accepted: boolean;
  checked: number;
  failures: string[];
} {
  const failures: string[] = [];
  let checked = 0;
  for (const sample of allSamples(ens)) {
    if (sample.missing === 0 || sample.values.length === 0) continue;
    checked++;
    const qExact = exhaustiveQuantileExtrema(sample, request.quantile);
    const qb = quantileBounds(sample, request.quantile);
    if (Math.abs(qb.lower - qExact.min) > EPS || Math.abs(qb.upper - qExact.max) > EPS) {
      failures.push(
        `voxel ${sample.voxel}: quantile bounds [${qb.lower},${qb.upper}] != exhaustive [${qExact.min},${qExact.max}]`,
      );
    }
    const fExact = exhaustiveFractionExtrema(sample, request.threshold, request.side);
    const fb = fractionBounds(sample, request.threshold, request.side);
    if (Math.abs(fb.lower - fExact.min) > EPS || Math.abs(fb.upper - fExact.max) > EPS) {
      failures.push(
        `voxel ${sample.voxel}: fraction bounds [${fb.lower},${fb.upper}] != exhaustive [${fExact.min},${fExact.max}]`,
      );
    }
  }
  return { accepted: failures.length === 0, checked, failures };
}

export interface AdversarialFinding {
  voxel: number;
  /** Member indices whose removal makes the production classification wrong. */
  removedMembers: number[];
  supportAfter: number;
  coverageAfter: number;
  productionUndetermined: boolean;
  referenceUndetermined: boolean;
  detail: string;
}

export interface AdversarialSearchResult {
  found: boolean;
  finding: AdversarialFinding | null;
  subsetsTried: number;
}

/**
 * Actively search for a missing-member subset at one voxel that makes the
 * production confidence-band classification wrong. Every subset of size up to
 * `maxRemoved` is enumerated (pointwise exhaustive search, not a random probe),
 * the production kernel is rerun for each, and the undetermined flag is
 * compared with the independent coverage rule.
 */
export function searchMisclassifyingMissingness(
  ens: Ensemble,
  voxel: number,
  request: StatRequest,
  fieldOpts: FieldOptions,
  maxRemoved = 3,
): AdversarialSearchResult {
  const nm = ens.members.length;
  let tried = 0;
  for (let k = 1; k <= Math.min(maxRemoved, nm - 1); k++) {
    for (const subset of combinations(nm, k)) {
      tried++;
      const removed: MissingEntry[] = subset.map((member) => ({
        member,
        voxel,
        value: ens.values[member * (ens.shape.nx * ens.shape.ny * ens.shape.nz) + voxel],
      }));
      const { ensemble: damaged } = injectCustomMissingness(ens, removed);
      const analysis = analyseEnsemble(damaged);
      const field = computeField(analysis, request, fieldOpts);
      const support = analysis.support[voxel];
      const referenceFlag =
        support < fieldOpts.minSupport || support / nm < fieldOpts.minCoverage;
      const productionFlag = field.intervalUndetermined[voxel] === 1;
      if (referenceFlag !== productionFlag) {
        return {
          found: true,
          subsetsTried: tried,
          finding: {
            voxel,
            removedMembers: subset,
            supportAfter: support,
            coverageAfter: support / nm,
            productionUndetermined: productionFlag,
            referenceUndetermined: referenceFlag,
            detail:
              `removing members [${subset.join(', ')}] at voxel ${voxel} leaves support ${support}/${nm}; ` +
              `kernel says undetermined=${productionFlag}, reference rule says ${referenceFlag}`,
          },
        };
      }
    }
  }
  return { found: false, finding: null, subsetsTried: tried };
}

/** Enumerate every k-element subset of {0,...,n-1}. */
export function* combinations(n: number, k: number): Generator<number[]> {
  const combo: number[] = Array.from({ length: k }, (_, i) => i);
  if (k === 0) {
    yield [];
    return;
  }
  while (true) {
    yield [...combo];
    let i = k - 1;
    while (i >= 0 && combo[i] === n - k + i) i--;
    if (i < 0) return;
    combo[i]++;
    for (let j = i + 1; j < k; j++) combo[j] = combo[j - 1] + 1;
  }
}

/**
 * Serialise an ensemble to the documented import JSON shape so that any output
 * of the adversarial search can be reopened directly by the plotting viewport.
 * `null` marks missing entries; legitimate zeros stay as 0.
 */
export function ensembleToImportJSON(ens: Ensemble, source: string): unknown {
  const { nx, ny, nz } = ens.shape;
  const nv = nx * ny * nz;
  return {
    shape: { nx, ny, nz, spacing: { ...ens.shape.spacing } },
    source,
    members: ens.members.map((m, mi) => ({
      id: m.id,
      label: m.label,
      weight: m.weight,
      values: Array.from({ length: nv }, (_, v) => (m.valid[v] === 0 ? null : ens.values[mi * nv + v])),
    })),
  };
}
