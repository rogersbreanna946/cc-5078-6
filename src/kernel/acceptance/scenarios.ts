/**
 * Sample-group generators for numerical acceptance.
 *
 * Unlike the visual synthetic scenarios, these generators construct voxel
 * samples whose true quantiles and exceedance probabilities are known EXACTLY:
 * one voxel holds a hand-specified member-value multiset, so its order
 * statistics and threshold counts are deterministic facts, not sampling
 * estimates. The same generator also emits the paired missing ensembles the
 * brief requires — equal missing counts, two mechanisms.
 */
import type { Ensemble, EnsembleMember, GridShape } from '../types.js';
import { makeStepEnsemble } from '../synthetic.js';
import { countMissingEntries, injectHighValueMissingness, injectRandomMissingness } from './missingness.js';

export interface KnownSampleGroup {
  ensemble: Ensemble;
  /** Voxel whose members carry the hand-specified values. */
  targetVoxel: number;
  targetIJK: [number, number, number];
  /** Sorted member values at the target voxel. */
  sortedValues: number[];
  /** Exact type-7 quantiles at requested levels, computed from sortedValues. */
  trueQuantile: (q: number) => number;
  /** Exact fraction of member values on one side of a threshold. */
  trueFraction: (threshold: number, side: 'above' | 'below') => number;
}

/** Midpoint plotting-position quantile, the same definition used by the kernel. */
function plottingQuantile(sorted: number[], q: number): number {
  const n = sorted.length;
  if (n === 1 || q <= 0) return sorted[0];
  if (q >= 1) return sorted[n - 1];
  const target = q * n;
  let prevMid = 0;
  let prevVal = sorted[0];
  for (let i = 0; i < n; i++) {
    const mid = i + 0.5;
    const val = sorted[i];
    if (target <= mid || i === n - 1) {
      if (i === 0 || mid <= prevMid) return val;
      const f = (target - prevMid) / (mid - prevMid);
      return prevVal + (val - prevVal) * Math.max(0, Math.min(1, f));
    }
    prevMid = mid;
    prevVal = val;
  }
  return sorted[n - 1];
}

/**
 * Build a small grid ensemble where one target voxel has exactly the supplied
 * member values. The other voxels receive a deterministic step field so the
 * ensemble is openable in the viewport, but every acceptance assertion at the
 * target uses the hand-known multiset.
 */
export function makeKnownSampleGroup(
  memberValues: number[],
  opts: { nx?: number; ny?: number; nz?: number; target?: [number, number, number]; seed?: number } = {},
): KnownSampleGroup {
  const nx = opts.nx ?? 6;
  const ny = opts.ny ?? 4;
  const nz = opts.nz ?? 4;
  const target: [number, number, number] = opts.target ?? [2, 1, 1];
  const nMembers = memberValues.length;
  const shape: GridShape = { nx, ny, nz, spacing: { x: 1, y: 1, z: 1 } };
  const nv = nx * ny * nz;
  const targetVoxel = target[0] + nx * (target[1] + ny * target[2]);

  // A background step field keeps every voxel populated and finite.
  const base = makeStepEnsemble({ nx, ny, nz, nMembers, seed: opts.seed ?? 99 });
  const values = new Float32Array(base.values);
  for (let m = 0; m < nMembers; m++) values[m * nv + targetVoxel] = memberValues[m];
  const members: EnsembleMember[] = base.members.map((m) => ({ ...m, valid: new Uint8Array(m.valid) }));

  const ensemble: Ensemble = { shape, members, values, source: 'acceptance known-sample group' };
  const sortedValues = [...memberValues].sort((a, b) => a - b);
  return {
    ensemble,
    targetVoxel,
    targetIJK: target,
    sortedValues,
    trueQuantile: (q) => plottingQuantile(sortedValues, q),
    trueFraction: (threshold, side) => {
      let yes = 0;
      for (const x of memberValues) {
        const above = x >= threshold;
        if (side === 'above' ? above : !above) yes++;
      }
      return yes / memberValues.length;
    },
  };
}

export interface PairedMissingness {
  /** Missing entries scattered without regard to value. */
  random: { ensemble: Ensemble; missingCount: number };
  /** Exactly as many missing entries, but the highest values removed first. */
  highValue: { ensemble: Ensemble; missingCount: number };
  sharedCount: number;
}

/**
 * Produce the two paired ensembles: identical member count and identical number
 * of removed entries, differing only in the missingness mechanism.
 */
export function makePairedMissingness(
  ens: Ensemble,
  missingCount: number,
  seed = 7,
): PairedMissingness {
  const random = injectRandomMissingness(ens, missingCount, seed);
  const highValue = injectHighValueMissingness(ens, missingCount, seed);
  const rc = countMissingEntries(random.ensemble);
  const hc = countMissingEntries(highValue.ensemble);
  if (rc !== hc || rc !== missingCount) {
    throw new Error(`paired missingness count mismatch: ${rc} vs ${hc} (wanted ${missingCount})`);
  }
  return {
    random: { ensemble: random.ensemble, missingCount: rc },
    highValue: { ensemble: highValue.ensemble, missingCount: hc },
    sharedCount: missingCount,
  };
}

/**
 * A voxel whose members are all identical: quantiles of every level equal that
 * value, the interval has zero width, and any threshold fraction is exactly 0
 * or 1. The positive control for the uncertainty metrics (zero true bias).
 */
export function makeConstantValueGroup(
  constant: number,
  nMembers = 12,
  opts: { nx?: number; ny?: number; nz?: number } = {},
): KnownSampleGroup {
  return makeKnownSampleGroup(Array.from({ length: nMembers }, () => constant), opts);
}

/**
 * A voxel containing explicit legitimate zeros alongside missing entries in a
 * companion ensemble. Returns both so a test can prove a present zero still
 * counts toward support while a null does not.
 */
export function makeZeroVersusMissingGroup(): {
  zeros: Ensemble;
  missing: Ensemble;
  voxel: number;
  nMembers: number;
} {
  const nMembers = 8;
  const group = makeKnownSampleGroup(Array.from({ length: nMembers }, (_, i) => (i < 4 ? 0 : i + 1)));
  const zeros = group.ensemble;
  // Companion: the four zero-valued members are removed instead. Same positions,
  // but now they are genuinely missing rather than measured zeros.
  const members = zeros.members.map((m, mi) => {
    const valid = new Uint8Array(m.valid);
    if (mi < 4) valid[group.targetVoxel] = 0;
    return { ...m, valid };
  });
  const missing: Ensemble = { ...zeros, members, source: 'acceptance missing counterpart' };
  return { zeros, missing, voxel: group.targetVoxel, nMembers };
}
