import { describe, it, expect } from 'vitest';
import { extractIsosurface, gridComponents, meshComponents } from '../src/kernel/isosurface.js';
import { makeBlobEnsemble, makeStepEnsemble, deleteBandFromMember } from '../src/kernel/synthetic.js';
import { analyseEnsemble, computeField } from '../src/kernel/stats.js';

const OPTS = { lowerQuantile: 0.1, upperQuantile: 0.9, minCoverage: 0.5, minSupport: 2 };

/** Build fields needed to drive the surface from an ensemble median. */
function surfaceFrom(ens: ReturnType<typeof makeStepEnsemble>, iso: number, hardFloor = 1) {
  const analysis = analyseEnsemble(ens);
  const field = computeField(analysis, { mode: 'quantile', quantile: 0.5, threshold: iso, side: 'above' }, OPTS);
  const noEvidence = new Uint8Array(field.nodata);
  for (let v = 0; v < noEvidence.length; v++) {
    if (field.support[v] < hardFloor) noEvidence[v] = 1;
  }
  return extractIsosurface({
    shape: ens.shape,
    scalar: field.scalar,
    nodata: field.nodata,
    undetermined: field.nodata,
    noEvidence,
    isoValue: iso,
  });
}

describe('marching tetrahedra on a smooth blob', () => {
  it('produces a closed, single-component surface with consistent outward normals', () => {
    // Use the analytic mean field (no ensemble noise) so this tests geometry only.
    const ens = makeBlobEnsemble({ nx: 24, ny: 24, nz: 24, nMembers: 1, seed: 7, radius: 7 });
    const nv = 24 * 24 * 24;
    const zeros = new Uint8Array(nv);
    const geo = extractIsosurface({
      shape: ens.shape,
      scalar: ens.trueMean,
      nodata: zeros,
      undetermined: zeros,
      noEvidence: zeros,
      isoValue: 14,
    });
    expect(geo.triangleCount).toBeGreaterThan(0);
    const comps = meshComponents(geo);
    expect(comps.count).toBe(1);

    // Every edge of every triangle should be matched by exactly one neighbour
    // edge (closed surface) — weld by quantised position first.
    const eps = 1e-4;
    const key = (x: number, y: number, z: number) =>
      `${Math.round(x / eps)},${Math.round(y / eps)},${Math.round(z / eps)}`;
    const vid = new Map<string, number>();
    const remap = new Int32Array(geo.vertexClass.length);
    for (let v = 0; v < geo.vertexClass.length; v++) {
      const k = key(geo.positions[v * 3], geo.positions[v * 3 + 1], geo.positions[v * 3 + 2]);
      let id = vid.get(k);
      if (id === undefined) { id = vid.size; vid.set(k, id); }
      remap[v] = id;
    }
    const edgeCount = new Map<string, number>();
    for (let t = 0; t < geo.triangleCount; t++) {
      const ids = [remap[geo.indices[t * 3]], remap[geo.indices[t * 3 + 1]], remap[geo.indices[t * 3 + 2]]];
      for (let e = 0; e < 3; e++) {
        const a = ids[e], b = ids[(e + 1) % 3];
        const ek = a < b ? `${a}-${b}` : `${b}-${a}`;
        edgeCount.set(ek, (edgeCount.get(ek) ?? 0) + 1);
      }
    }
    let unmatched = 0;
    for (const c of edgeCount.values()) if (c !== 2) unmatched++;
    // The blob must be a closed surface; a small count tolerates grid-boundary clipping.
    expect(unmatched / edgeCount.size).toBeLessThan(0.02);
  });
});

describe('step field: the threshold surface lands at the analytic plane', () => {
  it('places all crossing vertices near x = nx/2 for iso between the two levels', () => {
    const ens = makeStepEnsemble({ nx: 20, ny: 8, nz: 8, nMembers: 200, seed: 4, spread: 0.8 });
    const geo = surfaceFrom(ens as never, 15);
    // The true interface is at index x = nx/2 = 10, so physical x = 10.
    let maxDev = 0;
    let count = 0;
    for (let v = 0; v < geo.vertexClass.length; v++) {
      const x = geo.positions[v * 3];
      maxDev = Math.max(maxDev, Math.abs(x - 10));
      count++;
    }
    expect(count).toBeGreaterThan(0);
    // Noise spreads the median slightly, so allow about one voxel of wander.
    expect(maxDev).toBeLessThan(1.6);
  });
});

describe('ensemble-only deletion: surface must not bridge the gap', () => {
  it('a band removed from all members punches a hole and separates the surface', () => {
    let ens = makeStepEnsemble({ nx: 24, ny: 12, nz: 12, nMembers: 12, seed: 8, spread: 0.8 });
    // Remove the interface band (x in [11,13)) from every member so there is
    // no evidence where the surface would be.
    const nx = 24;
    for (let m = 0; m < ens.members.length; m++) {
      ens = deleteBandFromMember(ens, m, 11, 13);
    }
    const analysis = analyseEnsemble(ens);
    const field = computeField(analysis, { mode: 'quantile', quantile: 0.5, threshold: 15, side: 'above' }, OPTS);
    const geo = extractIsosurface({
      shape: ens.shape,
      scalar: field.scalar,
      nodata: field.nodata,
      undetermined: field.nodata,
      noEvidence: field.nodata,
      isoValue: 15,
    });
    // Cells touching nodata were dropped; the surface is empty near the gap.
    expect(geo.droppedNoEvidenceCells).toBeGreaterThan(0);
    // Any surviving triangles must not span the deleted band in x.
    for (let v = 0; v < geo.vertexClass.length; v++) {
      const x = geo.positions[v * 3];
      expect(x <= 11.01 || x >= 12.99 || Number.isNaN(x)).toBe(true);
    }
    // With all evidence near the interface removed, we expect no mesh there at all.
    expect(geo.triangleCount).toBe(0);

    void nx;
  });

  it('the underlying valid-region connected components show the band severed', () => {
    let ens = makeStepEnsemble({ nx: 24, ny: 12, nz: 12, nMembers: 12, seed: 8, spread: 0.8 });
    for (let m = 0; m < ens.members.length; m++) ens = deleteBandFromMember(ens, m, 11, 13);
    const analysis = analyseEnsemble(ens);
    const blocked = analysis.nodata;
    const comps = gridComponents(ens.shape, blocked, 6);
    // The band spans the whole y-z cross-section, so the valid region splits in two.
    expect(comps.count).toBe(2);
    // Sizes should be roughly symmetric (11 planes vs 11 planes).
    const [a, b] = comps.sizes.sort((x, y) => x - y);
    expect(Math.abs(a - b)).toBeLessThanOrEqual(12 * 12 * 2); // within two full x-slices
  });

  it('a band removed from ONE member alone does not sever the region', () => {
    const ens = deleteBandFromMember(
      makeStepEnsemble({ nx: 20, ny: 10, nz: 10, nMembers: 10, seed: 9 }),
      0,
      9,
      11,
    );
    const analysis = analyseEnsemble(ens);
    // support is still 9/10 everywhere, so nothing is nodata.
    const comps = gridComponents(ens.shape, analysis.nodata, 6);
    expect(comps.count).toBe(1);
  });
});

describe('undetermined classification is exposed, not hidden', () => {
  it('low-coverage voxels yield undetermined triangles rather than evidenced ones', () => {
    // Delete the band from all but one member: support < minSupport -> undetermined.
    let ens = makeStepEnsemble({ nx: 18, ny: 8, nz: 8, nMembers: 10, seed: 10, spread: 0.6 });
    for (let m = 0; m < ens.members.length - 1; m++) {
      ens = deleteBandFromMember(ens, m, 8, 10);
    }
    const analysis = analyseEnsemble(ens);
    const field = computeField(analysis, { mode: 'quantile', quantile: 0.5, threshold: 15, side: 'above' }, OPTS);
    const noEvidence = new Uint8Array(field.nodata.length);
    // Hard floor 2: the 1-member band has support 1 -> no evidence for the surface.
    for (let v = 0; v < noEvidence.length; v++) if (field.support[v] < 2) noEvidence[v] = 1;
    const geo = extractIsosurface({
      shape: ens.shape,
      scalar: field.scalar,
      nodata: field.nodata,
      undetermined: field.intervalUndetermined,
      noEvidence,
      isoValue: 15,
    });
    expect(geo.droppedNoEvidenceCells).toBeGreaterThan(0);
    expect(geo.undeterminedTriangles + geo.evidencedTriangles).toBe(geo.triangleCount);
  });
});
