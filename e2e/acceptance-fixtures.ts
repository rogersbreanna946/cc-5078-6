/**
 * Generate the small, GUI-importable ensemble files the acceptance e2e tests
 * open. Playwright runs this once before the spec via globalSetup. The files
 * use the documented import shape (root-level `shape`/`members`, explicit
 * nulls), so the same files can be reopened manually through the viewport's
 * Import JSON control.
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { makeStepEnsemble } from '../src/kernel/synthetic.js';
import { injectRandomMissingness, injectHighValueMissingness, injectCustomMissingness } from '../src/kernel/acceptance/missingness.js';
import { ensembleToImportJSON } from '../src/kernel/acceptance/harness.js';
import type { Ensemble } from '../src/kernel/types.js';

const here = dirname(fileURLToPath(import.meta.url));
export const fixtureDir = resolve(here, '..', 'test-results', 'e2e-fixtures');

function write(name: string, ens: Ensemble): string {
  const path = resolve(fixtureDir, name);
  writeFileSync(path, `${JSON.stringify(ensembleToImportJSON(ens, name), null, 2)}\n`);
  return path;
}

export default function setup(): void {
  mkdirSync(fixtureDir, { recursive: true });
  // Small field so the imported file stays compact and every assertion is fast.
  const base = makeStepEnsemble({ nx: 6, ny: 4, nz: 4, nMembers: 10, seed: 2026, spread: 1.5 });

  // Paired mechanisms with the SAME missing count.
  const missingCount = 20;
  write('acceptance-random-missing.json', injectRandomMissingness(base, missingCount, 2026).ensemble);
  write('acceptance-highvalue-missing.json', injectHighValueMissingness(base, missingCount, 2026).ensemble);

  // A fully observed counterpart and one with a concentrated gap that forces
  // an undetermined region (5 of 10 members missing at one voxel).
  write('acceptance-complete.json', base);
  const target = 23;
  const nv = base.shape.nx * base.shape.ny * base.shape.nz;
  const removed = [0, 1, 2, 3, 4].map((member) => ({
    member,
    voxel: target,
    value: base.values[member * nv + target],
  }));
  write('acceptance-concentrated-gap.json', injectCustomMissingness(base, removed).ensemble);
}
