/**
 * Missingness injection and member permutation for the acceptance suite.
 *
 * Two missingness mechanisms with the SAME number of removed entries are
 * produced on purpose:
 *
 *  - random missingness: the deleted (member, voxel) pairs are chosen without
 *    regard to the measured value, so the observed sample stays representative;
 *  - high-value-only missingness: exactly as many entries are removed, but only
 *    the largest values, which is informative (MNAR-style) and must inflate the
 *    Fréchet bounds even though the raw count of missing entries is identical.
 *
 * The harness never mutates an ensemble in place; every call returns a new
 * ensemble plus the explicit plan of what was removed.
 */
import type { Ensemble } from '../types.js';
import { mulberry32 } from '../synthetic.js';

export interface MissingEntry {
  member: number;
  voxel: number;
  value: number;
}

export interface MissingnessPlan {
  kind: 'random' | 'high-value' | 'custom';
  /** Every (member, voxel) pair removed, with the value that used to be there. */
  removed: MissingEntry[];
  /** Number of distinct members touched. */
  membersTouched: number;
  /** Distinct voxels touched. */
  voxelsTouched: number;
  seed: number;
}

export interface MissingnessResult {
  ensemble: Ensemble;
  plan: MissingnessPlan;
}

function cloneWithMasks(ens: Ensemble, masks: Uint8Array[]): Ensemble {
  return {
    ...ens,
    members: ens.members.map((m, i) => ({ ...m, valid: masks[i] })),
  };
}

function summarise(removed: MissingEntry[], kind: MissingnessPlan['kind'], seed: number): MissingnessPlan {
  const memberSet = new Set<number>();
  const voxelSet = new Set<number>();
  for (const e of removed) {
    memberSet.add(e.member);
    voxelSet.add(e.voxel);
  }
  return {
    kind,
    removed,
    membersTouched: memberSet.size,
    voxelsTouched: voxelSet.size,
    seed,
  };
}

/**
 * Inject `count` missing entries chosen uniformly at random over (member,
 * voxel) pairs. Missingness is independent of the measured value.
 */
export function injectRandomMissingness(ens: Ensemble, count: number, seed = 1): MissingnessResult {
  const rng = mulberry32(seed);
  const nv = ens.shape.nx * ens.shape.ny * ens.shape.nz;
  const nm = ens.members.length;
  const total = nm * nv;
  if (count > total) throw new Error(`cannot remove ${count} of ${total} entries`);
  const masks = ens.members.map((m) => new Uint8Array(m.valid));
  const removed: MissingEntry[] = [];
  const chosen = new Set<number>();
  while (removed.length < count) {
    const idx = Math.floor(rng() * total);
    if (chosen.has(idx)) continue;
    chosen.add(idx);
    const member = Math.floor(idx / nv);
    const voxel = idx % nv;
    if (masks[member][voxel] === 0) continue;
    removed.push({ member, voxel, value: ens.values[member * nv + voxel] });
    masks[member][voxel] = 0;
  }
  return { ensemble: cloneWithMasks(ens, masks), plan: summarise(removed, 'random', seed) };
}

/**
 * Inject exactly `count` missing entries, removing the LARGEST measured values
 * first. Ties are broken by a seeded shuffle so the result is reproducible.
 * The count matches a companion random plan but the mechanism is informative.
 */
export function injectHighValueMissingness(ens: Ensemble, count: number, seed = 1): MissingnessResult {
  const rng = mulberry32(seed);
  const nv = ens.shape.nx * ens.shape.ny * ens.shape.nz;
  const nm = ens.members.length;
  const entries: MissingEntry[] = [];
  for (let m = 0; m < nm; m++) {
    const base = m * nv;
    const valid = ens.members[m].valid;
    for (let v = 0; v < nv; v++) {
      if (valid[v] === 1) entries.push({ member: m, voxel: v, value: ens.values[base + v] });
    }
  }
  if (count > entries.length) throw new Error(`cannot remove ${count} of ${entries.length} present entries`);
  // Random tie-break keys, then descending value.
  const keyed = entries.map((e) => ({ e, k: rng() }));
  keyed.sort((a, b) => b.e.value - a.e.value || a.k - b.k);
  const removed = keyed.slice(0, count).map((x) => x.e);
  const masks = ens.members.map((m) => new Uint8Array(m.valid));
  for (const r of removed) masks[r.member][r.voxel] = 0;
  return { ensemble: cloneWithMasks(ens, masks), plan: summarise(removed, 'high-value', seed) };
}

/**
 * Apply an explicit set of (member, voxel) removals. Used by the adversarial
 * search, which needs full control over which members disappear.
 */
export function injectCustomMissingness(ens: Ensemble, removed: MissingEntry[], seed = 0): MissingnessResult {
  const nv = ens.shape.nx * ens.shape.ny * ens.shape.nz;
  const masks = ens.members.map((m) => new Uint8Array(m.valid));
  const filled: MissingEntry[] = [];
  for (const r of removed) {
    if (masks[r.member][r.voxel] === 0) continue;
    masks[r.member][r.voxel] = 0;
    filled.push({ ...r, value: ens.values[r.member * nv + r.voxel] });
  }
  void nv;
  return { ensemble: cloneWithMasks(ens, masks), plan: summarise(filled, 'custom', seed) };
}

/**
 * Permute the member order. Every per-voxel multiset of values is identical
 * afterwards, so every unweighted statistic must be invariant; only member ids
 * move. Weights are permuted together with values, so weighted statistics must
 * also be invariant.
 */
export function permuteMembers(ens: Ensemble, permutation: number[]): Ensemble {
  const nm = ens.members.length;
  if (permutation.length !== nm || new Set(permutation).size !== nm) {
    throw new Error('permutation must contain every member index exactly once');
  }
  const nv = ens.shape.nx * ens.shape.ny * ens.shape.nz;
  const values = new Float32Array(nm * nv);
  const members = permutation.map((oldIdx, newIdx) => {
    values.set(ens.values.subarray(oldIdx * nv, (oldIdx + 1) * nv), newIdx * nv);
    const old = ens.members[oldIdx];
    return { id: old.id, label: old.label, weight: old.weight, valid: new Uint8Array(old.valid) };
  });
  return { ...ens, members, values };
}

/** A deterministic seeded permutation of 0..n-1. */
export function seededPermutation(n: number, seed = 1): number[] {
  const rng = mulberry32(seed);
  const idx = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [idx[i], idx[j]] = [idx[j], idx[i]];
  }
  return idx;
}

/**
 * Restore all members of an ensemble (undo missingness). Used to prove that a
 * region flagged "undetermined" under partial data becomes exactly determined
 * once the removed members are retransmitted.
 */
export function restoreAllMembers(ens: Ensemble): Ensemble {
  return cloneWithMasks(ens, ens.members.map(() => new Uint8Array(ens.shape.nx * ens.shape.ny * ens.shape.nz).fill(1)));
}

/** Total number of missing (member, voxel) entries across an ensemble. */
export function countMissingEntries(ens: Ensemble): number {
  let total = 0;
  for (const m of ens.members) for (let v = 0; v < m.valid.length; v++) if (m.valid[v] === 0) total++;
  return total;
}
