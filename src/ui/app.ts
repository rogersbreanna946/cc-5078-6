/**
 * Application state + orchestration. This is the "ensemble field kernel" the
 * UI is driven by: every control calls a method here, every failure surfaces as
 * an AppError event, and the viewport renders only what this layer computes.
 */
import type { Ensemble, EnsembleAnalysis, StatMode } from '../kernel/types.js';
import { analyseEnsemble, computeField, type FieldOptions, type FieldResult } from '../kernel/stats.js';
import { computeAlpha, type OpacityMode } from '../kernel/colormap.js';
import { extractIsosurface, gridComponents, meshComponents, type IsoGeometry } from '../kernel/isosurface.js';
import { probeVoxel, undeterminedSummary, voxelCentre, type VoxelProbe } from '../kernel/probe.js';
import { makeStepEnsemble, makeRampEnsemble, makeBlobEnsemble, deleteBandFromMember, addOutlierMember } from '../kernel/synthetic.js';
import { importEnsembleJSON } from '../kernel/import.js';
import type { VolumePayload, IsoPayload, SliceAxis } from './viewer.js';

export type ScenarioId = 'step' | 'ramp' | 'blob' | 'imported';

export interface ScenarioParams {
  scenario: ScenarioId;
  nx: number;
  ny: number;
  nz: number;
  nMembers: number;
  seed: number;
  spread: number;
}

export interface ViewSettings {
  mode: StatMode;
  quantile: number;
  threshold: number;
  side: 'above' | 'below';
  lowerQuantile: number;
  upperQuantile: number;
  minCoverage: number;
  minSupport: number;
  opacityMode: OpacityMode;
  showVolume: boolean;
  showIso: boolean;
  showUndetermined: boolean;
  showSlice: boolean;
  sliceEnabled: boolean;
  sliceAxis: SliceAxis;
  slicePosition: number;
  isoValue: number;
  hardFloor: number;
}

export interface AppError {
  stage: string;
  message: string;
  detail?: string;
}

export interface Derived {
  field: FieldResult;
  alpha: Float32Array;
  iso: IsoGeometry;
  isoMeshComponents: { count: number; sizes: number[] };
  gridComponents: { count: number; sizes: number[] };
  undetermined: { noSupport: number; lowCoverage: number; total: number };
  volume: VolumePayload;
  isoPayload: IsoPayload;
  scalarHistogram: { bins: number[]; min: number; max: number };
  /** Which member band was deleted, for the deletion scenario. */
  deletion: { member: number; x0: number; x1: number; applied: boolean } | null;
  /** Controlled outlier currently applied, if any (a present, extreme member). */
  outlier: { member: number; offset: number; band: { x0: number; x1: number } | null } | null;
}

export interface AppState {
  ensemble: Ensemble;
  analysis: EnsembleAnalysis;
  params: ScenarioParams;
  settings: ViewSettings;
  derived: Derived | null;
  error: AppError | null;
  selected: VoxelProbe | null;
  /** Non-fatal notes from the last import. */
  importWarnings: string[];
}

export const DEFAULT_PARAMS: ScenarioParams = {
  scenario: 'step',
  nx: 24,
  ny: 16,
  nz: 16,
  nMembers: 40,
  seed: 12345,
  spread: 1.5,
};

export const DEFAULT_SETTINGS: ViewSettings = {
  mode: 'quantile',
  quantile: 0.5,
  threshold: 15,
  side: 'above',
  lowerQuantile: 0.1,
  upperQuantile: 0.9,
  minCoverage: 0.5,
  minSupport: 2,
  opacityMode: 'coverage',
  showVolume: false,
  showIso: true,
  showUndetermined: true,
  showSlice: true,
  sliceEnabled: true,
  sliceAxis: 'z',
  slicePosition: 0.5,
  isoValue: 15,
  hardFloor: 1,
};

export interface DeletionSpec {
  member: number;
  x0: number;
  x1: number;
  applied: boolean;
}

export class EnsembleFieldKernel {
  private listeners = new Set<(state: AppState) => void>();
  private state: AppState;
  private deletion: DeletionSpec | null = null;
  private outlier: { member: number; offset: number; band: { x0: number; x1: number } | null } | null = null;
  private weights: Map<number, number> = new Map();
  private baseEnsemble: Ensemble;

  constructor(params: ScenarioParams = DEFAULT_PARAMS, settings: ViewSettings = DEFAULT_SETTINGS) {
    this.baseEnsemble = buildScenario(params);
    this.state = {
      ensemble: this.baseEnsemble,
      analysis: analyseEnsemble(this.baseEnsemble),
      params: { ...params },
      settings: { ...settings },
      derived: null,
      error: null,
      selected: null,
      importWarnings: [],
    };
    // Compute once up front, reporting any failure through the same path the UI uses.
    this.guard('initial');
  }

  getState(): AppState {
    return this.state;
  }

  subscribe(fn: (state: AppState) => void): () => void {
    this.listeners.add(fn);
    fn(this.state);
    return () => this.listeners.delete(fn);
  }

  private emit(): void {
    for (const fn of this.listeners) fn(this.state);
  }

  /** Wrap a UI action so any failure is captured and reported back to the UI. */
  private guard(stage: string, fn?: () => void): void {
    try {
      if (fn) fn();
      this.state = { ...this.state, derived: this.computeDerived(), error: null };
    } catch (err) {
      this.state = {
        ...this.state,
        error: {
          stage,
          message: err instanceof Error ? err.message : String(err),
          detail: err instanceof Error ? err.stack : undefined,
        },
      };
    }
    this.emit();
  }

  setScenario(patch: Partial<ScenarioParams>): void {
    this.guard('scenario', () => {
      const params = { ...this.state.params, ...patch };
      if (params.nx < 4 || params.ny < 4 || params.nz < 4) {
        throw new Error('grid must be at least 4 voxels on every axis');
      }
      if (params.nMembers < 2) throw new Error('need at least 2 ensemble members');
      if (params.nMembers > 200) throw new Error('member count capped at 200 for interactive use');
      if (params.spread <= 0) throw new Error('spread must be positive');
      this.state.params = params;
      this.baseEnsemble = buildScenario(params);
      this.weights.clear();
      this.outlier = null;
      this.deletion = null;
      this.rebuildFromBase();
    });
  }

  /** Apply or clear the ensemble-only deletion of one member's narrow band. */
  setDeletion(spec: DeletionSpec | null): void {
    this.guard('deletion', () => {
      const ens = this.baseEnsemble;
      if (spec && spec.applied) {
        if (spec.member < 0 || spec.member >= ens.members.length) {
          throw new Error(`member index ${spec.member} out of range 0..${ens.members.length - 1}`);
        }
        if (spec.x0 < 0 || spec.x1 > ens.shape.nx || spec.x0 >= spec.x1) {
          throw new Error(`invalid band [${spec.x0},${spec.x1}) for nx=${ens.shape.nx}`);
        }
        if (spec.x1 - spec.x0 > 4) {
          throw new Error('band width capped at 4 voxels for legibility');
        }
        this.deletion = spec;
      } else {
        this.deletion = null;
      }
      this.rebuildFromBase();
    });
  }

  /**
   * Apply the same band deletion to every member. This is the "no evidence at
   * all" case: support drops to zero in the band, so the isosurface must cut a
   * hole rather than bridge it.
   */
  setDeletionAllMembers(spec: { x0: number; x1: number; applied: boolean }): void {
    this.guard('deletion-all', () => {
      const ens = this.baseEnsemble;
      if (!spec.applied) {
        this.deletion = null;
      } else {
        if (spec.x0 < 0 || spec.x1 > ens.shape.nx || spec.x0 >= spec.x1) {
          throw new Error(`invalid band [${spec.x0},${spec.x1}) for nx=${ens.shape.nx}`);
        }
        if (spec.x1 - spec.x0 > 4) {
          throw new Error('band width capped at 4 voxels for legibility');
        }
        this.deletion = { member: -1, x0: spec.x0, x1: spec.x1, applied: true };
      }
      this.rebuildFromBase();
    });
  }

  setSettings(patch: Partial<ViewSettings>): void {
    this.guard('settings', () => {
      const next = { ...this.state.settings, ...patch };
      if (next.lowerQuantile >= next.upperQuantile) {
        throw new Error('lower quantile must be below upper quantile');
      }
      if (next.minCoverage < 0 || next.minCoverage > 1) {
        throw new Error('min coverage must be within [0,1]');
      }
      if (next.minSupport < 1) throw new Error('min support must be at least 1');
      this.state.settings = next;
    });
  }

  selectAtPoint(world: { x: number; y: number; z: number }): void {
    this.guard('probe', () => {
      const { shape } = this.state.ensemble;
      const i = Math.round(world.x / shape.spacing.x);
      const j = Math.round(world.y / shape.spacing.y);
      const k = Math.round(world.z / shape.spacing.z);
      if (i < 0 || j < 0 || k < 0 || i >= shape.nx || j >= shape.ny || k >= shape.nz) {
        throw new Error('clicked point is outside the grid');
      }
      const voxel = i + shape.nx * (j + shape.ny * k);
      this.state.selected = probeVoxel(this.state.ensemble, this.state.analysis, voxel);
    });
  }

  selectVoxel(voxel: number): void {
    this.guard('probe', () => {
      this.state.selected = probeVoxel(this.state.ensemble, this.state.analysis, voxel);
    });
  }

  /** Choose a voxel using index coordinates (used by tests and the UI form). */
  selectIndex(i: number, j: number, k: number): void {
    this.guard('probe', () => {
      const { nx, ny, nz } = this.state.ensemble.shape;
      if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) {
        throw new Error(`index (${i},${j},${k}) outside grid ${nx}x${ny}x${nz}`);
      }
      this.state.selected = probeVoxel(this.state.ensemble, this.state.analysis, i + nx * (j + ny * k));
    });
  }

  /**
   * Apply a controlled outlier: shift one member (everywhere, or within an x-band).
   * The shifted member remains valid, so missingness does not change.
   */
  setOutlier(spec: { member: number; offset: number; band: { x0: number; x1: number } | null } | null): void {
    this.guard('outlier', () => {
      if (spec && Math.abs(spec.offset) > 50) {
        throw new Error('outlier offset capped at ±50 for legibility');
      }
      if (spec && (spec.member < 0 || spec.member >= this.baseEnsemble.members.length)) {
        throw new Error(`member index ${spec.member} out of range`);
      }
      this.outlier = spec;
      this.rebuildFromBase();
    });
  }

  /** Set a member's reliability weight (>= 0). Recomputes weighted statistics. */
  setMemberWeight(member: number, weight: number): void {
    this.guard('weights', () => {
      if (member < 0 || member >= this.baseEnsemble.members.length) {
        throw new Error(`member index ${member} out of range`);
      }
      if (!(weight >= 0)) throw new Error('weight must be non-negative');
      this.weights.set(member, weight);
      this.rebuildFromBase();
    });
  }

  /** Reset all member weights to 1. */
  resetWeights(): void {
    this.guard('weights', () => {
      this.weights.clear();
      this.rebuildFromBase();
    });
  }

  /**
   * Load an imported ensemble (JSON string or already-parsed object). All
   * modifiers (weights, outlier, deletion) are cleared because the members and
   * their indices no longer refer to the synthetic base.
   */
  loadEnsemble(raw: string | unknown): void {
    this.guard('import', () => {
      const parsed = typeof raw === 'string' ? JSON.parse(raw) : raw;
      const { ensemble, warnings } = importEnsembleJSON(parsed);
      this.baseEnsemble = ensemble;
      this.weights.clear();
      this.outlier = null;
      this.deletion = null;
      this.state.params = {
        ...this.state.params,
        nx: ensemble.shape.nx,
        ny: ensemble.shape.ny,
        nz: ensemble.shape.nz,
        nMembers: ensemble.members.length,
      };
      this.state.ensemble = ensemble;
      this.state.analysis = analyseEnsemble(ensemble);
      this.state.selected = null;
      this.state.importWarnings = warnings;
    });
  }

  private rebuildFromBase(): void {
    // Start from the pristine ensemble, then apply weights, outlier, then deletion
    // in a fixed order so the result is deterministic.
    let base: Ensemble = this.baseEnsemble;
    if (this.weights.size > 0) {
      const members = base.members.map((m, i) =>
        this.weights.has(i) ? { ...m, weight: this.weights.get(i)! } : m,
      );
      base = { ...base, members };
    }
    this.state.ensemble = base;
    if (this.outlier) {
      this.state.ensemble = addOutlierMember(
        this.state.ensemble,
        this.outlier.member,
        this.outlier.offset,
        this.outlier.band ?? undefined,
      );
    }
    if (this.deletion?.applied) {
      const spec = this.deletion;
      const nx = this.baseEnsemble.shape.nx;
      if (spec.x1 <= nx) {
        if (spec.member === -1) {
          let next: Ensemble = this.state.ensemble;
          for (let m = 0; m < next.members.length; m++) next = deleteBandFromMember(next, m, spec.x0, spec.x1);
          this.state.ensemble = next;
        } else if (spec.member < this.baseEnsemble.members.length) {
          this.state.ensemble = deleteBandFromMember(this.state.ensemble, spec.member, spec.x0, spec.x1);
        } else {
          this.deletion = null;
        }
      } else {
        this.deletion = null;
      }
    }
    this.state.analysis = analyseEnsemble(this.state.ensemble);
    // Preserve the probed voxel across reweights/outliers/deletions so the user
    // can see the same point update; only drop it if the grid shape changed.
    const sel = this.state.selected;
    if (sel && sel.inGrid && sel.voxel < this.state.analysis.support.length) {
      this.state.selected = probeVoxel(this.state.ensemble, this.state.analysis, sel.voxel);
    } else {
      this.state.selected = null;
    }
  }

  private computeDerived(): Derived {
    const { analysis, settings, ensemble } = this.state;
    const opts: FieldOptions = {
      lowerQuantile: settings.lowerQuantile,
      upperQuantile: settings.upperQuantile,
      minCoverage: settings.minCoverage,
      minSupport: settings.minSupport,
    };
    const field = computeField(
      analysis,
      {
        mode: settings.mode,
        quantile: settings.quantile,
        threshold: settings.threshold,
        side: settings.side,
      },
      opts,
    );

    const nv = field.scalar.length;
    const intervalWidth = new Float32Array(nv);
    for (let v = 0; v < nv; v++) {
      const lo = field.intervalLow[v];
      const hi = field.intervalHigh[v];
      intervalWidth[v] = Number.isFinite(lo) && Number.isFinite(hi) ? hi - lo : NaN;
    }
    const range = field.scalarRange;
    const alpha = computeAlpha(settings.opacityMode, {
      coverage: field.coverage,
      intervalWidth,
      widthScale: Math.max(range.max - range.min, 1e-6),
    });

    const noEvidence = new Uint8Array(nv);
    for (let v = 0; v < nv; v++) {
      if (field.nodata[v] === 1 || field.support[v] < settings.hardFloor) noEvidence[v] = 1;
    }
    const undetermined = new Uint8Array(nv);
    for (let v = 0; v < nv; v++) {
      if (noEvidence[v] === 0 && field.intervalUndetermined[v] === 1) undetermined[v] = 1;
    }

    // The isosurface marches on the scalar field. In threshold mode the scalar
    // is a fraction and the iso level is a probability contour, which is a
    // meaningful "exceedance surface"; in quantile mode it is a value contour.
    const iso = extractIsosurface({
      shape: ensemble.shape,
      scalar: field.scalar,
      nodata: field.nodata,
      undetermined,
      noEvidence,
      isoValue: settings.isoValue,
    });
    const isoMeshComponents = meshComponents(iso);
    const comps = gridComponents(ensemble.shape, noEvidence, 6);
    const undeterminedSum = undeterminedSummary(field);

    const histogram = buildHistogram(field.scalar, 48, range.min, range.max);

    const volume: VolumePayload = {
      nx: ensemble.shape.nx,
      ny: ensemble.shape.ny,
      nz: ensemble.shape.nz,
      spacing: ensemble.shape.spacing,
      scalar: field.scalar,
      alpha,
      undetermined,
      scalarMin: range.min,
      scalarMax: range.max,
    };
    const isoPayload: IsoPayload = {
      positions: iso.positions,
      indices: iso.indices,
      triangleClass: iso.triangleClass,
      triangleCount: iso.triangleCount,
      undeterminedTriangles: iso.undeterminedTriangles,
    };

    return {
      field,
      alpha,
      iso,
      isoMeshComponents,
      gridComponents: comps,
      undetermined: undeterminedSum,
      volume,
      isoPayload,
      scalarHistogram: histogram,
      deletion: this.deletion,
      outlier: this.outlier,
    };
  }
}

function buildScenario(params: ScenarioParams): Ensemble {
  const shared = {
    nx: params.nx,
    ny: params.ny,
    nz: params.nz,
    nMembers: params.nMembers,
    seed: params.seed,
  };
  switch (params.scenario) {
    case 'step':
      return makeStepEnsemble({ ...shared, spread: params.spread });
    case 'ramp':
      return makeRampEnsemble({ ...shared, baseSpread: params.spread * 0.4, extraSpread: params.spread });
    case 'blob':
      return makeBlobEnsemble({ ...shared });
    case 'imported':
      throw new Error('the imported ensemble cannot be regenerated by the scenario builder');
    default:
      throw new Error(`unknown scenario ${params.scenario}`);
  }
}

function buildHistogram(values: Float32Array, bins: number, min: number, max: number): { bins: number[]; min: number; max: number } {
  const counts = new Array<number>(bins).fill(0);
  const span = Math.max(max - min, 1e-9);
  let counted = 0;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (!Number.isFinite(v)) continue;
    let b = Math.floor(((v - min) / span) * bins);
    if (b < 0) b = 0;
    if (b >= bins) b = bins - 1;
    counts[b]++;
    counted++;
  }
  if (counted === 0) counts[0] = 1;
  return { bins: counts, min, max };
}

export { voxelCentre };
