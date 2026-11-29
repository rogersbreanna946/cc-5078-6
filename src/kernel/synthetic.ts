import type { Ensemble, EnsembleMember, GridShape } from './types.js';

/** Small deterministic PRNG so synthetic fields are reproducible across runs. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Box-Muller using a supplied uniform source. */
export function gaussian(rng: () => number): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export interface SynthOptions {
  nx: number;
  ny: number;
  nz: number;
  nMembers: number;
  seed?: number;
  spacing?: { x: number; y: number; z: number };
}

/**
 * "Step" scenario: a true field that is exactly 10 in the x < nx/2 half and 20
 * in the other half, with per-member Gaussian noise of sd = memberSpread.
 * The true mean is therefore known analytically, and so is the true fraction
 * above any threshold within each half. This is the primary ground truth.
 */
export interface SynthResult extends Ensemble {
  /** Analytic mean at a voxel centre (index space). */
  trueMean: Float32Array;
  /** Analytic population sd at a voxel centre. */
  trueStd: Float32Array;
}

export function makeStepEnsemble(opts: SynthOptions & { spread?: number; low?: number; high?: number }): SynthResult {
  const shape: GridShape = {
    nx: opts.nx,
    ny: opts.ny,
    nz: opts.nz,
    spacing: opts.spacing ?? { x: 1, y: 1, z: 1 },
  };
  const nv = shape.nx * shape.ny * shape.nz;
  const nm = opts.nMembers;
  const spread = opts.spread ?? 1.5;
  const low = opts.low ?? 10;
  const high = opts.high ?? 20;
  const rng = mulberry32(opts.seed ?? 12345);

  const values = new Float32Array(nm * nv);
  const trueMean = new Float32Array(nv);
  const trueStd = new Float32Array(nv);
  const members: EnsembleMember[] = [];

  for (let z = 0; z < shape.nz; z++) {
    for (let y = 0; y < shape.ny; y++) {
      for (let x = 0; x < shape.nx; x++) {
        const v = x + shape.nx * (y + shape.ny * z);
        const m = x < shape.nx / 2 ? low : high;
        trueMean[v] = m;
        trueStd[v] = spread;
      }
    }
  }

  for (let mi = 0; mi < nm; mi++) {
    const valid = new Uint8Array(nv).fill(1);
    for (let v = 0; v < nv; v++) {
      values[mi * nv + v] = trueMean[v] + spread * gaussian(rng);
    }
    members.push({ id: `m${mi + 1}`, label: `member ${mi + 1}`, weight: 1, valid });
  }

  return {
    shape,
    members,
    values,
    trueMean,
    trueStd,
    source: `synthetic step (low=${low}, high=${high}, sd=${spread}, n=${nm})`,
  };
}

/**
 * "Heteroscedastic" scenario: the mean ramps linearly in x while the spread
 * itself changes with x. Used to prove that the opacity mapping can follow a
 * stated rule rather than accidentally conflating "noisy" with "important".
 */
export function makeRampEnsemble(opts: SynthOptions & { baseSpread?: number; extraSpread?: number }): SynthResult {
  const shape: GridShape = {
    nx: opts.nx,
    ny: opts.ny,
    nz: opts.nz,
    spacing: opts.spacing ?? { x: 1, y: 1, z: 1 },
  };
  const nv = shape.nx * shape.ny * shape.nz;
  const nm = opts.nMembers;
  const baseSpread = opts.baseSpread ?? 0.5;
  const extraSpread = opts.extraSpread ?? 2.0;
  const rng = mulberry32(opts.seed ?? 777);

  const values = new Float32Array(nm * nv);
  const trueMean = new Float32Array(nv);
  const trueStd = new Float32Array(nv);

  for (let z = 0; z < shape.nz; z++) {
    for (let y = 0; y < shape.ny; y++) {
      for (let x = 0; x < shape.nx; x++) {
        const v = x + shape.nx * (y + shape.ny * z);
        const t = shape.nx > 1 ? x / (shape.nx - 1) : 0;
        trueMean[v] = 5 + 10 * t;
        trueStd[v] = baseSpread + extraSpread * t;
      }
    }
  }

  const members: EnsembleMember[] = [];
  for (let mi = 0; mi < nm; mi++) {
    const valid = new Uint8Array(nv).fill(1);
    for (let v = 0; v < nv; v++) {
      values[mi * nv + v] = trueMean[v] + trueStd[v] * gaussian(rng);
    }
    members.push({ id: `m${mi + 1}`, label: `member ${mi + 1}`, weight: 1, valid });
  }

  return {
    shape,
    members,
    values,
    trueMean,
    trueStd,
    source: `synthetic ramp (mean 5..15, sd ${baseSpread}..${baseSpread + extraSpread}, n=${nm})`,
  };
}

/**
 * Make one member a controlled outlier: add `offset` to every valid value, or
 * only inside an optional x-band. The outlier is a *present* member, so support
 * and coverage are unaffected — this is exactly the case that must not be
 * confused with missing data. Robust statistics (median) should barely move,
 * while the mean shifts; comparing them proves the masking is not fooled.
 */
export function addOutlierMember<T extends Ensemble>(
  ens: T,
  memberIndex: number,
  offset: number,
  band?: { x0: number; x1: number },
): T {
  const { nx, ny, nz } = ens.shape;
  const nv = nx * ny * nz;
  const values = new Float32Array(ens.values);
  const m = ens.members[memberIndex];
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const v = x + nx * (y + ny * z);
        if (m.valid[v] === 0) continue;
        if (band && (x < band.x0 || x >= band.x1)) continue;
        values[memberIndex * nv + v] += offset;
      }
    }
  }
  return { ...ens, values };
}

/**
 * Delete a narrow x-band from exactly one member. This is the ensemble-only
 * deletion the brief calls out: the band must become `nodata` support, not a
 * filled low-variance surface, and the two sides must not be bridged.
 */
export function deleteBandFromMember<T extends Ensemble>(
  ens: T,
  memberIndex: number,
  x0: number,
  x1: number,
): T {
  const { nx, ny, nz } = ens.shape;
  const valid = new Uint8Array(ens.members[memberIndex].valid);
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = x0; x < x1; x++) {
        valid[x + nx * (y + ny * z)] = 0;
      }
    }
  }
  const members = ens.members.map((m, i) => (i === memberIndex ? { ...m, valid } : m));
  return { ...ens, members };
}

/**
 * Add spatial correlated field so the isosurface has interesting topology
 * while keeping a known analytic family. We only use it for visual/numerical
 * checks beyond the step case.
 */
export function makeBlobEnsemble(opts: SynthOptions & { centre?: [number, number, number]; radius?: number }): SynthResult {
  const shape: GridShape = {
    nx: opts.nx,
    ny: opts.ny,
    nz: opts.nz,
    spacing: opts.spacing ?? { x: 1, y: 1, z: 1 },
  };
  const nv = shape.nx * shape.ny * shape.nz;
  const nm = opts.nMembers;
  const rng = mulberry32(opts.seed ?? 4242);
  const c = opts.centre ?? [shape.nx / 2, shape.ny / 2, shape.nz / 2];
  const radius = opts.radius ?? Math.min(shape.nx, shape.ny, shape.nz) / 3;
  const spread = opts.nMembers > 0 ? 1.2 : 1;

  const values = new Float32Array(nm * nv);
  const trueMean = new Float32Array(nv);
  const trueStd = new Float32Array(nv);
  for (let z = 0; z < shape.nz; z++) {
    for (let y = 0; y < shape.ny; y++) {
      for (let x = 0; x < shape.nx; x++) {
        const v = x + shape.nx * (y + shape.ny * z);
        const dx = x - c[0];
        const dy = y - c[1];
        const dz = z - c[2];
        const r2 = dx * dx + dy * dy + dz * dz;
        const g = Math.exp(-r2 / (2 * radius * radius));
        trueMean[v] = 5 + 15 * g;
        trueStd[v] = spread;
      }
    }
  }
  const members: EnsembleMember[] = [];
  for (let mi = 0; mi < nm; mi++) {
    const valid = new Uint8Array(nv).fill(1);
    for (let v = 0; v < nv; v++) values[mi * nv + v] = trueMean[v] + spread * gaussian(rng);
    members.push({ id: `m${mi + 1}`, label: `member ${mi + 1}`, weight: 1, valid });
  }
  return {
    shape,
    members,
    values,
    trueMean,
    trueStd,
    source: `synthetic Gaussian blob (mean 5..20, sd ${spread}, n=${nm})`,
  };
}
