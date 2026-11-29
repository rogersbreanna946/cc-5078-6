/**
 * Command-line helper for the ensemble statistics acceptance suite.
 *
 * The GUI remains the primary entry point (see docs/ACCEPTANCE.md); this script
 * only automates the same kernel/acceptance code for CI and for producing small
 * reopenable ensembles. It never implements statistics of its own — every
 * verdict and metric comes from src/kernel/acceptance.
 *
 * Subcommands:
 *   accept        run point-value / bound / cardinality acceptance on a field
 *   adversarial   actively search for a missing-member subset that makes the
 *                 confidence-band classification wrong, and write the small
 *                 ensemble (plus reference statistics) as an importable JSON
 *   metrics       print quantile bias and probability calibration error
 *
 * Run: npx tsx scripts/acceptance-cli.ts <subcommand> [--out path]
 */
import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { analyseEnsemble, computeField, type FieldOptions } from '../src/kernel/stats.js';
import type { StatRequest } from '../src/kernel/types.js';
import { makeStepEnsemble } from '../src/kernel/synthetic.js';
import {
  acceptEnsemble,
  searchMisclassifyingMissingness,
  verifyBoundsExhaustively,
  ensembleToImportJSON,
} from '../src/kernel/acceptance/harness.js';
import { injectRandomMissingness, injectHighValueMissingness } from '../src/kernel/acceptance/missingness.js';
import { quantileBias, probabilityCalibrationError } from '../src/kernel/acceptance/uncertainty.js';

interface CliArgs {
  command: string;
  out: string;
  nMembers: number;
  missing: number;
  seed: number;
}

function parseArgs(argv: string[]): CliArgs {
  const [command = 'accept'] = argv;
  const flag = (name: string, fallback: string): string => {
    const i = argv.indexOf(name);
    return i >= 0 && argv[i + 1] ? argv[i + 1] : fallback;
  };
  return {
    command,
    out: flag('--out', 'test-results/acceptance-adversarial.json'),
    nMembers: Number(flag('--members', '10')),
    missing: Number(flag('--missing', '24')),
    seed: Number(flag('--seed', '2026')),
  };
}

const request: StatRequest = { mode: 'quantile', quantile: 0.5, threshold: 15, side: 'above' };
const fieldOpts: FieldOptions = { lowerQuantile: 0.1, upperQuantile: 0.9, minCoverage: 0.7, minSupport: 4 };
const tolerance = { pointTolerance: 1e-4, boundTolerance: 1e-4 };

function smallEnsemble(args: CliArgs) {
  // Deliberately small so the adversarial output stays a compact, reopenable file.
  return makeStepEnsemble({ nx: 6, ny: 4, nz: 4, nMembers: args.nMembers, seed: args.seed, spread: 1.5 });
}

function writeJson(path: string, payload: unknown): void {
  const abs = resolve(path);
  mkdirSync(dirname(abs), { recursive: true });
  writeFileSync(abs, `${JSON.stringify(payload, null, 2)}\n`);
  console.log(`wrote ${abs}`);
}

/**
 * The plotting viewport's importer expects root-level `shape`/`members`, so the
 * reopenable ensemble is written as its own flat file alongside the wrapped
 * report. Both are emitted; only the flat file is importable via the GUI.
 */
function writeReopenableEnsemble(outPath: string, report: unknown, ensembleJson: unknown): void {
  writeJson(outPath, report);
  const flatPath = outPath.replace(/\.json$/, '.ensemble.json');
  writeJson(flatPath, ensembleJson);
}

function runAccept(args: CliArgs): void {
  const ens = smallEnsemble(args);
  const pristineReport = acceptEnsemble(ens, { request, field: fieldOpts, ...tolerance });
  console.log(`full ensemble: ${pristineReport.fullSupportVoxels} full-support voxels, accepted=${pristineReport.accepted}`);

  const random = injectRandomMissingness(ens, args.missing, args.seed);
  const high = injectHighValueMissingness(ens, args.missing, args.seed);
  const rReport = acceptEnsemble(random.ensemble, { request, field: fieldOpts, ...tolerance });
  const hReport = acceptEnsemble(high.ensemble, { request, field: fieldOpts, ...tolerance });
  console.log(`random missingness (${args.missing} entries): accepted=${rReport.accepted}, partial voxels=${rReport.partialSupportVoxels}`);
  console.log(`high-value missingness (${args.missing} entries): accepted=${hReport.accepted}, partial voxels=${hReport.partialSupportVoxels}`);

  const exhaustive = verifyBoundsExhaustively(random.ensemble, request);
  console.log(`exhaustive bound verification: ${exhaustive.checked} partial voxels, accepted=${exhaustive.accepted}`);

  const allAccepted = pristineReport.accepted && rReport.accepted && hReport.accepted && exhaustive.accepted;
  if (!allAccepted) {
    for (const msg of [...pristineReport.failures, ...rReport.failures, ...hReport.failures, ...exhaustive.failures].slice(0, 20)) {
      console.error(`FAIL ${msg}`);
    }
    process.exitCode = 1;
  }
}

function runAdversarial(args: CliArgs): void {
  const ens = smallEnsemble(args);
  // Search the interior voxels; report the first subset that breaks the flag.
  const nv = ens.shape.nx * ens.shape.ny * ens.shape.nz;
  let totalTried = 0;
  for (let voxel = 0; voxel < nv; voxel++) {
    const result = searchMisclassifyingMissingness(ens, voxel, request, fieldOpts, 2);
    totalTried += result.subsetsTried;
    if (result.found && result.finding) {
      console.log('MISCLASSIFICATION FOUND:');
      console.log(`  ${result.finding.detail}`);
      const payload = {
        kind: 'adversarial-ensemble',
        generatedBy: 'scripts/acceptance-cli.ts adversarial',
        finding: result.finding,
        referenceStatistics: referenceSnapshot(ens),
        ensemble: ensembleToImportJSON(ens, 'adversarial acceptance ensemble'),
      };
      writeReopenableEnsemble(args.out, payload, payload.ensemble);
      process.exitCode = 1;
      return;
    }
  }
  console.log(`no misclassifying subset found across ${nv} voxels (${totalTried} subsets enumerated); kernel classification is consistent with the reference rule`);
  // Still emit a small reopenable ensemble with reference statistics so the GUI
  // can open the exact case the search ran on.
  const payload = {
    kind: 'adversarial-ensemble',
    generatedBy: 'scripts/acceptance-cli.ts adversarial',
    finding: null,
    subsetsEnumerated: totalTried,
    referenceStatistics: referenceSnapshot(ens),
    ensemble: ensembleToImportJSON(ens, 'adversarial acceptance ensemble (no fault found)'),
  };
  writeReopenableEnsemble(args.out, payload, payload.ensemble);
}

function referenceSnapshot(ens: ReturnType<typeof smallEnsemble>) {
  const analysis = analyseEnsemble(ens);
  const field = computeField(analysis, request, fieldOpts);
  const bias = quantileBias(ens, { reported: field.quantile, nodata: field.nodata, quantile: request.quantile });
  const cal = probabilityCalibrationError(ens, {
    reported: field.fractionUnweighted,
    nodata: field.nodata,
    threshold: request.threshold,
    side: request.side,
  });
  return {
    nMembers: ens.members.length,
    nVoxels: ens.shape.nx * ens.shape.ny * ens.shape.nz,
    quantileBiasRms: bias.rms,
    quantileBiasMax: bias.maxAbs,
    calibrationErrorRms: cal.rms,
    calibrationErrorMax: cal.maxAbs,
    note: 'independently re-derived from raw member values; not read from the production field',
  };
}

function runMetrics(args: CliArgs): void {
  const ens = smallEnsemble(args);
  const analysis = analyseEnsemble(ens);
  const field = computeField(analysis, request, fieldOpts);
  const bias = quantileBias(ens, { reported: field.quantile, nodata: field.nodata, quantile: request.quantile });
  const cal = probabilityCalibrationError(ens, {
    reported: field.fractionUnweighted,
    nodata: field.nodata,
    threshold: request.threshold,
    side: request.side,
  });
  console.log('independent uncertainty metrics (correct kernel, expect ~0):');
  console.log(`  quantile bias        RMS=${bias.rms.toExponential(3)}  max=${bias.maxAbs.toExponential(3)}`);
  console.log(`  calibration error    RMS=${cal.rms.toExponential(3)}  max=${cal.maxAbs.toExponential(3)}`);
}

const args = parseArgs(process.argv.slice(2));
switch (args.command) {
  case 'accept':
    runAccept(args);
    break;
  case 'adversarial':
    runAdversarial(args);
    break;
  case 'metrics':
    runMetrics(args);
    break;
  default:
    console.error(`unknown command ${args.command}; expected one of: accept, adversarial, metrics`);
    process.exit(2);
}
