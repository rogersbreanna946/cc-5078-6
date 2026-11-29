/**
 * Ensemble import from a simple, explicit on-disk format.
 *
 * Accepted JSON shape:
 *   {
 *     "shape": { "nx": 24, "ny": 16, "nz": 16, "spacing": { "x": 1, "y": 1, "z": 1 } },
 *     "members": [
 *       { "id": "m1", "label": "run 1", "weight": 1, "values": [ ... nx*ny*nz ... ] },
 *       ...
 *     ]
 *   }
 *
 * Missing samples are written as `null` in `values`. Coordinates are index-space
 * times `spacing`; the first value is voxel (0,0,0), x fastest, then y, then z.
 * The importer validates lengths, rejects non-finite values, and never invents
 * data for `null` — those entries become invalid voxels, which the kernel treats
 * as missing support.
 */
import type { Ensemble, EnsembleMember, GridShape } from './types.js';

export interface ImportedMember {
  id?: string;
  label?: string;
  weight?: number;
  values: Array<number | null>;
}

export interface ImportedEnsemble {
  shape: { nx: number; ny: number; nz: number; spacing?: { x?: number; y?: number; z?: number } };
  members: ImportedMember[];
  source?: string;
}

export interface ImportResult {
  ensemble: Ensemble;
  warnings: string[];
}

export function importEnsembleJSON(raw: unknown): ImportResult {
  if (typeof raw !== 'object' || raw === null) throw new Error('import: root must be an object');
  const obj = raw as Partial<ImportedEnsemble>;
  if (!obj.shape) throw new Error('import: missing "shape"');
  const { nx, ny, nz } = obj.shape;
  for (const [name, v] of [['nx', nx], ['ny', ny], ['nz', nz]] as const) {
    if (!Number.isInteger(v) || (v as number) < 1) throw new Error(`import: ${name} must be a positive integer`);
  }
  if (!Array.isArray(obj.members) || obj.members.length === 0) {
    throw new Error('import: "members" must be a non-empty array');
  }
  const nv = nx * ny * nz;
  const warnings: string[] = [];
  const shape: GridShape = {
    nx,
    ny,
    nz,
    spacing: {
      x: obj.shape?.spacing?.x ?? 1,
      y: obj.shape?.spacing?.y ?? 1,
      z: obj.shape?.spacing?.z ?? 1,
    },
  };
  for (const axis of ['x', 'y', 'z'] as const) {
    if (!(shape.spacing[axis] > 0)) throw new Error(`import: spacing.${axis} must be positive`);
  }

  const values = new Float32Array(obj.members.length * nv);
  const members: EnsembleMember[] = [];
  obj.members.forEach((m, mi) => {
    if (!Array.isArray(m.values)) throw new Error(`import: member ${mi} missing "values" array`);
    if (m.values.length !== nv) {
      throw new Error(`import: member ${mi} has ${m.values.length} values, expected ${nv}`);
    }
    const valid = new Uint8Array(nv);
    let missing = 0;
    for (let v = 0; v < nv; v++) {
      const x = m.values[v];
      if (x === null || x === undefined) {
        missing++;
        valid[v] = 0;
      } else if (typeof x !== 'number' || !Number.isFinite(x)) {
        throw new Error(`import: member ${mi} value ${v} is not a finite number or null`);
      } else {
        values[mi * nv + v] = x;
        valid[v] = 1;
      }
    }
    if (missing === nv) warnings.push(`member ${mi} ("${m.id ?? mi}") has no valid values at all`);
    const weight = m.weight ?? 1;
    if (!(weight >= 0)) throw new Error(`import: member ${mi} weight must be >= 0`);
    if (weight !== 1) warnings.push(`member ${mi} weight = ${weight}`);
    members.push({
      id: m.id ?? `m${mi + 1}`,
      label: m.label ?? `member ${mi + 1}`,
      weight,
      valid,
    });
  });

  return {
    ensemble: {
      shape,
      members,
      values,
      source: obj.source ?? 'imported ensemble',
    },
    warnings,
  };
}
