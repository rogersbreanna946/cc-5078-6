import { describe, it, expect } from 'vitest';
import { importEnsembleJSON } from '../src/kernel/import.js';
import { analyseEnsemble } from '../src/kernel/stats.js';

const ok = {
  shape: { nx: 2, ny: 2, nz: 2, spacing: { x: 2, y: 2, z: 2 } },
  members: [
    { id: 'a', weight: 1, values: [1, 2, 3, 4, 5, 6, 7, 8] },
    { id: 'b', weight: 1, values: [1, 2, 3, 4, 5, 6, 7, null] },
  ],
};

describe('ensemble import', () => {
  it('loads a valid ensemble and preserves spacing and weights', () => {
    const { ensemble, warnings } = importEnsembleJSON(ok);
    expect(ensemble.shape.nx).toBe(2);
    expect(ensemble.shape.spacing.x).toBe(2);
    expect(ensemble.members).toHaveLength(2);
    expect(ensemble.values.length).toBe(2 * 8);
    expect(warnings).toEqual([]);
    const a = analyseEnsemble(ensemble);
    // Last voxel is missing in member b -> support 1 there.
    expect(a.support[7]).toBe(1);
    expect(a.support[0]).toBe(2);
  });

  it('treats null as missing, never as a zero', () => {
    const { ensemble } = importEnsembleJSON(ok);
    const a = analyseEnsemble(ensemble);
    // Voxel 7: only member a's value 8 is present.
    expect(a.meanUnweighted[7]).toBeCloseTo(8, 5);
  });

  it('rejects wrong value counts', () => {
    const bad = { shape: { nx: 2, ny: 2, nz: 2 }, members: [{ values: [1, 2, 3] }] };
    expect(() => importEnsembleJSON(bad)).toThrow(/expected 8/);
  });

  it('rejects non-finite non-null values', () => {
    const bad = {
      shape: { nx: 2, ny: 2, nz: 1 },
      members: [{ values: [1, 2, 3, NaN] }],
    };
    expect(() => importEnsembleJSON(bad)).toThrow(/finite number or null/);
  });

  it('rejects negative weights and zero members', () => {
    expect(() =>
      importEnsembleJSON({ shape: { nx: 1, ny: 1, nz: 1 }, members: [{ weight: -1, values: [1] }] }),
    ).toThrow(/non-negative|weight must be/);
    expect(() => importEnsembleJSON({ shape: { nx: 1, ny: 1, nz: 1 }, members: [] })).toThrow(/non-empty/);
  });

  it('warns about a member with no valid values but still loads it', () => {
    const empty = {
      shape: { nx: 2, ny: 1, nz: 1 },
      members: [
        { id: 'full', values: [1, 2] },
        { id: 'empty', values: [null, null] },
      ],
    };
    const { ensemble, warnings } = importEnsembleJSON(empty);
    expect(warnings.join(' ')).toMatch(/no valid values/);
    const a = analyseEnsemble(ensemble);
    expect(a.support[0]).toBe(1);
  });
});
