/**
 * Core data model for ensemble fields.
 *
 * Layout convention: member data is stored member-major, `value[member * nvoxels + voxel]`,
 * voxel index runs `x + nx * (y + ny * z)` with x fastest. All statistics travel with
 * explicit `valid`/`nodata` masks — a value of 0 is data, not absence.
 */

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

/** Spatial extents of the grid in index space plus optional world spacing. */
export interface GridShape {
  nx: number;
  ny: number;
  nz: number;
  /** Physical size of one voxel along each axis. Defaults to 1. */
  spacing: Vec3;
}

export interface EnsembleMember {
  id: string;
  label: string;
  /** Member weight used by weighted statistics. Must be >= 0; normalised internally. */
  weight: number;
  /** True where this member has a measured value at the voxel. */
  valid: Uint8Array;
}

/** One synthetic or loaded ensemble, all members sharing the grid. */
export interface Ensemble {
  shape: GridShape;
  members: EnsembleMember[];
  /** Member-major values. Length = members.length * nvoxels. */
  values: Float32Array;
  /** Optional true field the synthetic generator used, for validation. */
  groundTruth?: Float32Array;
  /** Provenance label shown in the UI. */
  source: string;
}

export type StatMode = 'quantile' | 'threshold';

/** A per-voxel statistic is either a quantile band or an exceedance fraction. */
export interface StatRequest {
  mode: StatMode;
  /** Level in (0,1) for quantile mode. */
  quantile: number;
  /** Cut value for threshold mode. */
  threshold: number;
  /** 'above' or 'below' the threshold for fraction mode. */
  side: 'above' | 'below';
}

/** Per-voxel sorted distributions, stored stride-major (voxel * stride + rank). */
export interface VoxelDistributions {
  values: Float32Array;
  weights: Float32Array;
  /** Valid sample count per voxel. */
  count: Uint16Array;
  stride: number;
}

/** Everything `analyseEnsemble` derives once from the raw member stack. */
export interface EnsembleAnalysis {
  shape: GridShape;
  nMembers: number;
  /** Number of valid members per voxel. */
  support: Uint16Array;
  /** 1 where support == 0 (no evidence). */
  nodata: Uint8Array;
  meanWeighted: Float32Array;
  meanUnweighted: Float32Array;
  stdWeighted: Float32Array;
  stdUnweighted: Float32Array;
  /** Kish effective sample size from member weights. */
  effectiveN: Float32Array;
  /** support / nMembers. */
  coverage: Float32Array;
  distributions: VoxelDistributions;
}
