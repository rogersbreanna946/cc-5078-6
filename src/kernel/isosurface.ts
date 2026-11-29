/**
 * Isosurface extraction over a scalar field that may contain undetermined and
 * no-evidence voxels.
 *
 * Method: marching tetrahedra. Each cell is split into six tetrahedra with an
 * alternating body diagonal chosen by cell parity, which keeps shared faces
 * triangulated identically and therefore yields a watertight surface. This is
 * chosen over the 256-case marching-cubes table because the case logic here is
 * small, auditable, and easy to test.
 *
 * Evidence rules (the important part):
 *   - A cell that touches a `noEvidence` voxel (support == 0, or below the hard
 *     floor) is NOT emitted at all. A gap in the data becomes a hole in the
 *     surface — never a fabricated low-variance wall.
 *   - A cell that touches an `undetermined` voxel (low support / low coverage)
 *     is emitted but every triangle from it is tagged `undetermined`, so the
 *     caller can hide it or draw it separately.
 *   - Everything else is an evidenced triangle.
 */

import type { GridShape } from './types.js';

export interface IsoInput {
  shape: GridShape;
  /** Scalar used for marching; must be finite at corners that are used. */
  scalar: Float32Array;
  /** 1 where the voxel has zero member support. */
  nodata: Uint8Array;
  /** 1 where support/coverage is too low to trust an interval. */
  undetermined: Uint8Array;
  /** 1 where support is below the hard floor (treated as no evidence). */
  noEvidence: Uint8Array;
  isoValue: number;
}

export type TriangleClass = 0 | 1; // 0 evidenced, 1 undetermined

export interface IsoGeometry {
  /** Flat xyz triples, in physical coordinates (index * spacing). */
  positions: Float32Array;
  /** Per-vertex class: 0 evidenced, 1 undetermined. */
  vertexClass: Uint8Array;
  /** Flat triangle indices (3 per triangle) into the vertex arrays. */
  indices: Uint32Array;
  /** Class per triangle. */
  triangleClass: Uint8Array;
  triangleCount: number;
  evidencedTriangles: number;
  undeterminedTriangles: number;
  /** Cells skipped because a corner had no evidence. */
  droppedNoEvidenceCells: number;
  bounds: { min: [number, number, number]; max: [number, number, number] };
}

const CORNERS: Array<[number, number, number]> = [
  [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
  [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
];

// Six tetrahedra fanning around the body diagonal 0-6. Using the SAME
// decomposition for every cell makes shared faces induce identical diagonals
// (verified for +x, +y and +z neighbours), so the surface is watertight.
// Alternating body diagonals by parity would mismatch the +y/+z face diagonals
// and punch holes through the mesh, so it is deliberately not done.
const TETS: ReadonlyArray<readonly [number, number, number, number]> = [
  [0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6],
];

const TET_EDGES: ReadonlyArray<readonly [number, number]> = [
  [0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3],
];
void TET_EDGES;

export function extractIsosurface(input: IsoInput): IsoGeometry {
  const { shape, scalar, nodata, undetermined, noEvidence, isoValue } = input;
  const { nx, ny, nz, spacing } = shape;
  if (nx < 2 || ny < 2 || nz < 2) throw new Error('isosurface needs grid >= 2 in every axis');

  const posOut: number[] = [];
  const indices: number[] = [];
  const triClass: number[] = [];
  const vertClass: number[] = [];
  let droppedNoEvidenceCells = 0;

  // Reusable per-tet buffers.
  const cx = new Float64Array(4);
  const cy = new Float64Array(4);
  const cz = new Float64Array(4);
  const cv = new Float64Array(4);
  const cin = new Uint8Array(4);

  const cornerIndex = (i: number, j: number, k: number) => i + nx * (j + ny * k);

  for (let k = 0; k < nz - 1; k++) {
    for (let j = 0; j < ny - 1; j++) {
      for (let i = 0; i < nx - 1; i++) {
        // Gather the 8 cell corners.
        const cornerVox = new Array<number>(8);
        let cellNoEvidence = false;
        let cellUndetermined = false;
        for (let c = 0; c < 8; c++) {
          const [dx, dy, dz] = CORNERS[c];
          const idx = cornerIndex(i + dx, j + dy, k + dz);
          cornerVox[c] = idx;
          if (nodata[idx] === 1 || noEvidence[idx] === 1) cellNoEvidence = true;
          if (undetermined[idx] === 1) cellUndetermined = true;
        }
        if (cellNoEvidence) {
          droppedNoEvidenceCells++;
          continue;
        }
        const cls: TriangleClass = cellUndetermined ? 1 : 0;

        for (const tet of TETS) {
          for (let t = 0; t < 4; t++) {
            const ci = tet[t];
            const [dx, dy, dz] = CORNERS[ci];
            cx[t] = (i + dx) * spacing.x;
            cy[t] = (j + dy) * spacing.y;
            cz[t] = (k + dz) * spacing.z;
            cv[t] = scalar[cornerVox[ci]];
            cin[t] = cv[t] > isoValue ? 1 : 0;
          }
          emitTetTriangles(
            cx, cy, cz, cv, cin, cls, isoValue,
            posOut, indices, triClass, vertClass,
          );
        }
      }
    }
  }

  const positions = Float32Array.from(posOut);
  const indexArray = Uint32Array.from(indices);
  const bounds = computeBounds(positions);
  let evidenced = 0;
  for (let t = 0; t < triClass.length; t++) if (triClass[t] === 0) evidenced++;
  return {
    positions,
    indices: indexArray,
    vertexClass: Uint8Array.from(vertClass),
    triangleClass: Uint8Array.from(triClass),
    triangleCount: triClass.length,
    evidencedTriangles: evidenced,
    undeterminedTriangles: triClass.length - evidenced,
    droppedNoEvidenceCells,
    bounds,
  };
}

function emitTetTriangles(
  cx: Float64Array, cy: Float64Array, cz: Float64Array,
  cv: Float64Array, cin: Uint8Array,
  cls: TriangleClass, isoValue: number,
  posOut: number[], indices: number[], triClass: number[], vertClass: number[],
): void {
  // Count inside vertices.
  let nIn = 0;
  for (let t = 0; t < 4; t++) nIn += cin[t];
  if (nIn === 0 || nIn === 4) return;

  // Crossing points keyed by tet edge (pairs of tet-vertex indices).
  const crossings = new Map<string, number>(); // edgeKey -> vertex handle
  const insideIdx: number[] = [];
  const outsideIdx: number[] = [];
  for (let t = 0; t < 4; t++) (cin[t] ? insideIdx : outsideIdx).push(t);

  const edgeKey = (a: number, b: number) => (a < b ? `${a}-${b}` : `${b}-${a}`);
  const crossingPoint = (a: number, b: number): number => {
    const key = edgeKey(a, b);
    const existing = crossings.get(key);
    if (existing !== undefined) return existing;
    const va = cv[a];
    const vb = cv[b];
    const denom = vb - va;
    // `a` and `b` differ in inside/outside, so va != vb unless iso sits exactly
    // on a corner; guard the degenerate case by landing on the midpoint.
    const f = denom !== 0 ? clamp01((isoValue - va) / denom) : 0.5;
    const px = cx[a] + (cx[b] - cx[a]) * f;
    const py = cy[a] + (cy[b] - cy[a]) * f;
    const pz = cz[a] + (cz[b] - cz[a]) * f;
    const handle = vertClass.length;
    vertClass.push(cls);
    posOut.push(px, py, pz);
    crossings.set(key, handle);
    return handle;
  };

  const pushTri = (a: number, b: number, c: number) => {
    // Orient so the normal points from the outside set to the inside set.
    const ax = posOut[a * 3], ay = posOut[a * 3 + 1], az = posOut[a * 3 + 2];
    const bx = posOut[b * 3], by = posOut[b * 3 + 1], bz = posOut[b * 3 + 2];
    const px = posOut[c * 3], py = posOut[c * 3 + 1], pz = posOut[c * 3 + 2];
    const ux = bx - ax, uy = by - ay, uz = bz - az;
    const vx = px - ax, vy = py - ay, vz = pz - az;
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    // Direction from outside centroid to inside centroid.
    let ocx = 0, ocy = 0, ocz = 0, icx = 0, icy = 0, icz = 0;
    for (const o of outsideIdx) { ocx += cx[o]; ocy += cy[o]; ocz += cz[o]; }
    for (const ii of insideIdx) { icx += cx[ii]; icy += cy[ii]; icz += cz[ii]; }
    ocx /= outsideIdx.length; ocy /= outsideIdx.length; ocz /= outsideIdx.length;
    icx /= insideIdx.length; icy /= insideIdx.length; icz /= insideIdx.length;
    const dx = icx - ocx, dy = icy - ocy, dz = icz - ocz;
    const dot = nx * dx + ny * dy + nz * dz;
    if (dot < 0) {
      indices.push(a, c, b);
    } else {
      indices.push(a, b, c);
    }
    triClass.push(cls);
  };

  if (nIn === 1 || nIn === 3) {
    const odd = nIn === 1 ? insideIdx[0] : outsideIdx[0];
    const others = [0, 1, 2, 3].filter((t) => t !== odd);
    const p0 = crossingPoint(odd, others[0]);
    const p1 = crossingPoint(odd, others[1]);
    const p2 = crossingPoint(odd, others[2]);
    pushTri(p0, p1, p2);
  } else {
    // 2 inside, 2 outside: quad of four crossing edges.
    const [a, b] = insideIdx;
    const [c, d] = outsideIdx;
    const p_ac = crossingPoint(a, c);
    const p_ad = crossingPoint(a, d);
    const p_bd = crossingPoint(b, d);
    const p_bc = crossingPoint(b, c);
    pushTri(p_ac, p_ad, p_bd);
    pushTri(p_ac, p_bd, p_bc);
  }
}

function clamp01(x: number): number {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

function computeBounds(positions: Float32Array): { min: [number, number, number]; max: [number, number, number] } {
  if (positions.length === 0) {
    return { min: [0, 0, 0], max: [0, 0, 0] };
  }
  const min: [number, number, number] = [Infinity, Infinity, Infinity];
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < positions.length; i += 3) {
    for (let a = 0; a < 3; a++) {
      const val = positions[i + a];
      if (val < min[a]) min[a] = val;
      if (val > max[a]) max[a] = val;
    }
  }
  return { min, max };
}

/**
 * Label connected components of the *valid* voxel region using 6-connectivity.
 * Voxels flagged `blocked` are not traversable. Adjacent valid voxels that touch
 * only through a corner or edge are NOT connected (6-connectivity), which is the
 * conservative choice for deciding whether a gap has truly severed two regions.
 */
export interface GridComponents {
  labels: Int32Array; // -1 for blocked, else component id >= 0
  count: number;
  sizes: number[];
}

export function gridComponents(
  shape: GridShape,
  blocked: Uint8Array,
  connectivity: 6 | 18 | 26 = 6,
): GridComponents {
  const { nx, ny, nz } = shape;
  const nv = nx * ny * nz;
  const labels = new Int32Array(nv).fill(-1);
  const sizes: number[] = [];

  const neighbours6 = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
  const neighbours18 = [
    ...neighbours6,
    [1, 1, 0], [1, -1, 0], [-1, 1, 0], [-1, -1, 0],
    [1, 0, 1], [1, 0, -1], [-1, 0, 1], [-1, 0, -1],
    [0, 1, 1], [0, 1, -1], [0, -1, 1], [0, -1, -1],
  ];
  const neighbours26 = [
    ...neighbours18,
    [1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1],
    [-1, 1, 1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1],
  ];
  const neighbours = connectivity === 6 ? neighbours6 : connectivity === 18 ? neighbours18 : neighbours26;

  const stack = new Int32Array(nv);
  let count = 0;
  for (let start = 0; start < nv; start++) {
    if (blocked[start] === 1 || labels[start] !== -1) continue;
    const id = count++;
    let size = 0;
    let sp = 0;
    stack[sp++] = start;
    labels[start] = id;
    while (sp > 0) {
      const cur = stack[--sp];
      size++;
      const cx = cur % nx;
      const cy = Math.floor(cur / nx) % ny;
      const cz = Math.floor(cur / (nx * ny));
      for (const [dx, dy, dz] of neighbours) {
        const x = cx + dx, y = cy + dy, z = cz + dz;
        if (x < 0 || y < 0 || z < 0 || x >= nx || y >= ny || z >= nz) continue;
        const nidx = x + nx * (y + ny * z);
        if (blocked[nidx] === 1 || labels[nidx] !== -1) continue;
        labels[nidx] = id;
        stack[sp++] = nidx;
      }
    }
    sizes.push(size);
  }
  return { labels, count, sizes };
}

/**
 * Count connected components of an extracted triangle mesh by welding vertices
 * that share a position (within a small epsilon). Used to check that a cut in
 * the field actually separates the surface, rather than being bridged by a
 * fabricated sheet.
 */
export function meshComponents(geo: IsoGeometry, epsilon = 1e-4): { count: number; sizes: number[] } {
  const vcount = geo.vertexClass.length;
  const parent = new Int32Array(vcount);
  for (let i = 0; i < vcount; i++) parent[i] = i;
  const find = (a: number): number => {
    let root = a;
    while (parent[root] !== root) root = parent[root];
    while (parent[a] !== root) {
      const next = parent[a];
      parent[a] = root;
      a = next;
    }
    return root;
  };
  const union = (a: number, b: number) => {
    const ra = find(a), rb = find(b);
    if (ra !== rb) parent[ra] = rb;
  };

  // Weld by quantised position.
  const keyOf = (x: number, y: number, z: number) => {
    const q = (v: number) => Math.round(v / epsilon);
    return `${q(x)},${q(y)},${q(z)}`;
  };
  const firstByKey = new Map<string, number>();
  for (let v = 0; v < vcount; v++) {
    const key = keyOf(geo.positions[v * 3], geo.positions[v * 3 + 1], geo.positions[v * 3 + 2]);
    const first = firstByKey.get(key);
    if (first === undefined) firstByKey.set(key, v);
    else union(v, first);
  }
  // Connect triangles: all three corners are in one component.
  for (let t = 0; t < geo.triangleCount; t++) {
    const a = geo.indices[t * 3], b = geo.indices[t * 3 + 1], c = geo.indices[t * 3 + 2];
    union(a, b);
    union(b, c);
  }
  // Count roots that are actually used by a vertex.
  const rootSize = new Map<number, number>();
  const used = new Set<number>();
  for (let t = 0; t < geo.triangleCount; t++) {
    for (let c = 0; c < 3; c++) used.add(find(geo.indices[t * 3 + c]));
  }
  for (const r of used) rootSize.set(r, 0);
  const seen = new Set<number>();
  for (let v = 0; v < vcount; v++) {
    if (seen.has(v)) continue;
    const r = find(v);
    if (rootSize.has(r)) rootSize.set(r, (rootSize.get(r) ?? 0) + 1);
    seen.add(v);
  }
  return { count: used.size, sizes: [...rootSize.values()] };
}
