import type { Ensemble, EnsembleAnalysis } from './types.js';
import { NODATA } from './stats.js';

/** Per-member disclosure for a single voxel. */
export interface MemberProbe {
  id: string;
  label: string;
  weight: number;
  /** Value, or NaN when the member is missing at this voxel. */
  value: number;
  missing: boolean;
}

export interface VoxelProbe {
  /** Flat voxel index, or -1 if the queried coordinate falls outside the grid. */
  voxel: number;
  ijk: [number, number, number];
  inGrid: boolean;
  nMembers: number;
  support: number;
  coverage: number;
  effectiveN: number;
  members: MemberProbe[];
  /** Statistics over the available members, computed from the raw values. */
  mean: number;
  std: number;
  min: number;
  max: number;
  missingCount: number;
}

/**
 * Full disclosure at a voxel: every member's value (or its missing state),
 * plus the support/coverage that the visualised field is built from. This is
 * what backs the "visually prominent regions must have a direct data basis"
 * requirement: the same numbers the colour/opacity used are shown verbatim.
 */
export function probeVoxel(ens: Ensemble, analysis: EnsembleAnalysis, voxel: number): VoxelProbe {
  const { nx, ny, nz } = ens.shape;
  const nv = nx * ny * nz;
  const inGrid = voxel >= 0 && voxel < nv;
  if (!inGrid) {
    return {
      voxel: -1,
      ijk: [-1, -1, -1],
      inGrid: false,
      nMembers: ens.members.length,
      support: 0,
      coverage: 0,
      effectiveN: 0,
      members: [],
      mean: NODATA,
      std: NODATA,
      min: NODATA,
      max: NODATA,
      missingCount: 0,
    };
  }
  const i = voxel % nx;
  const j = Math.floor(voxel / nx) % ny;
  const k = Math.floor(voxel / (nx * ny));
  const members: MemberProbe[] = ens.members.map((m, mi) => {
    const missing = m.valid[voxel] === 0;
    return {
      id: m.id,
      label: m.label,
      weight: m.weight,
      value: missing ? NODATA : ens.values[mi * nv + voxel],
      missing,
    };
  });
  const present = members.filter((m) => !m.missing);
  let mean = NODATA;
  let std = NODATA;
  let min = NODATA;
  let max = NODATA;
  if (present.length > 0) {
    let s = 0;
    min = Infinity;
    max = -Infinity;
    for (const m of present) {
      s += m.value;
      if (m.value < min) min = m.value;
      if (m.value > max) max = m.value;
    }
    mean = s / present.length;
    if (present.length >= 2) {
      let ss = 0;
      for (const m of present) ss += (m.value - mean) ** 2;
      std = Math.sqrt(ss / (present.length - 1));
    } else {
      std = 0;
    }
    const tw = present.reduce((acc, m) => acc + m.weight, 0);
    if (tw > 0) {
      const wm = present.reduce((acc, m) => acc + m.weight * m.value, 0) / tw;
      mean = wm;
    }
  }
  return {
    voxel,
    ijk: [i, j, k],
    inGrid: true,
    nMembers: ens.members.length,
    support: analysis.support[voxel],
    coverage: analysis.coverage[voxel],
    effectiveN: analysis.effectiveN[voxel],
    members,
    mean,
    std,
    min,
    max,
    missingCount: members.length - present.length,
  };
}

/** Map a physical point to the nearest voxel index, or -1 if outside. */
export function pointToVoxel(shape: Ensemble['shape'], x: number, y: number, z: number): number {
  const { nx, ny, nz, spacing } = shape;
  const i = Math.round(x / spacing.x);
  const j = Math.round(y / spacing.y);
  const k = Math.round(z / spacing.z);
  if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return -1;
  return i + nx * (j + ny * k);
}

/** Voxel centre in physical coordinates. */
export function voxelCentre(shape: Ensemble['shape'], voxel: number): [number, number, number] {
  const { nx, ny, spacing } = shape;
  const i = voxel % nx;
  const j = Math.floor(voxel / nx) % ny;
  const k = Math.floor(voxel / (nx * ny));
  return [i * spacing.x, j * spacing.y, k * spacing.z];
}

/**
 * Count voxels where the quantile interval is "undetermined" for one of two
 * reasons, kept separate so the UI can state which:
 *   - noSupport: support == 0 (no evidence at all)
 *   - lowCoverage: support > 0 but coverage below the threshold (wide, weak)
 */
export function undeterminedSummary(field: {
  nodata: Uint8Array;
  intervalUndetermined: Uint8Array;
  lowSupport: Uint8Array;
}): { noSupport: number; lowCoverage: number; total: number } {
  let noSupport = 0;
  let lowCoverage = 0;
  const total = field.nodata.length;
  for (let v = 0; v < total; v++) {
    if (field.nodata[v] === 1) noSupport++;
    else if (field.intervalUndetermined[v] === 1) lowCoverage++;
  }
  return { noSupport, lowCoverage, total };
}
