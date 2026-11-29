/**
 * Numerical + rendering validation against a synthetic field with a KNOWN
 * distribution change. Run with `npm run validate`.
 *
 * It checks, in order:
 *   1. numbers   — per-voxel mean/median/fraction against analytic truth;
 *   2. surface   — the threshold isosurface sits at the analytic interface;
 *   3. connectivity — an all-member deletion severs the valid region in two;
 *   4. image     — the actual canvas pixels encode the low and high sides
 *                  distinctly, with the low side darker in luminance.
 *
 * Exits non-zero on any failed check.
 */
import { chromium } from '@playwright/test';
import { spawn, type ChildProcess } from 'node:child_process';
import { once } from 'node:events';

interface Check {
  name: string;
  pass: boolean;
  detail: string;
}

const checks: Check[] = [];
function record(name: string, pass: boolean, detail: string): void {
  checks.push({ name, pass, detail });
  console.log(`${pass ? 'PASS' : 'FAIL'}  ${name}\n      ${detail}`);
}

async function startServer(): Promise<{ proc: ChildProcess; url: string }> {
  const proc = spawn('npx', ['vite', '--host', '127.0.0.1', '--port', '5199', '--strictPort', '--bypass-lock'], {
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  const url = 'http://127.0.0.1:5199';
  await new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('vite did not start in 30s')), 30_000);
    proc.stdout!.on('data', (d) => {
      if (d.toString().includes('Local:')) {
        clearTimeout(timer);
        resolve();
      }
    });
    proc.stderr!.on('data', (d) => process.stderr.write(d));
  });
  return { proc, url };
}

async function main(): Promise<void> {
  const { proc, url } = await startServer();
  try {
    const browser = await chromium.launch({
      args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
    });
    const page = await browser.newPage({ viewport: { width: 1560, height: 940 }, deviceScaleFactor: 1 });
    page.on('pageerror', (e) => console.error('PAGEERROR', e.message));
    await page.goto(url, { waitUntil: 'networkidle' });
    await page.waitForTimeout(800);

    // ---- 1. numbers via the in-page kernel (default step scenario) ----
    // Check RMS error against analytic standard errors rather than raw maxima:
    // with thousands of voxels the maximum of ~N draws is expected to reach
    // several sigma, so a max bound would be arbitrary. RMS is the estimator's
    // actual root-mean-square error and should match its theoretical SE.
    const numbers = await page.evaluate(async () => {
      // Vite serves these module URLs in the browser; use a non-literal
      // specifier so TypeScript does not try to resolve them on disk.
      const mod = await import(/* @vite-ignore */ '/src/kernel/synthetic.ts' as string);
      const stats = await import(/* @vite-ignore */ '/src/kernel/stats.ts' as string);
      const N = 200, spread = 1.5;
      const ens = mod.makeStepEnsemble({ nx: 24, ny: 16, nz: 16, nMembers: N, seed: 12345, spread });
      const a = stats.analyseEnsemble(ens);
      const f = stats.computeField(a, { mode: 'quantile', quantile: 0.5, threshold: 15, side: 'above' }, {
        lowerQuantile: 0.1, upperQuantile: 0.9, minCoverage: 0.5, minSupport: 2,
      });
      const ft = stats.computeField(a, { mode: 'threshold', quantile: 0.5, threshold: 15, side: 'above' }, {
        lowerQuantile: 0.1, upperQuantile: 0.9, minCoverage: 0.5, minSupport: 2,
      });
      const nx = 24, ny = 16, nz = 16;
      let ssMean = 0, ssMed = 0, maxFracErr = 0, count = 0;
      for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
        const v = x + nx * (y + ny * z);
        const truth = x < nx / 2 ? 10 : 20;
        ssMean += (a.meanUnweighted[v] - truth) ** 2;
        ssMed += (f.quantile[v] - truth) ** 2;
        const fracTruth = x < nx / 2 ? 0 : 1;
        maxFracErr = Math.max(maxFracErr, Math.abs(ft.fractionWeighted[v] - fracTruth));
        count++;
      }
      return {
        rmsMean: Math.sqrt(ssMean / count),
        rmsMed: Math.sqrt(ssMed / count),
        seMean: spread / Math.sqrt(N),
        seMed: 1.2533 * spread / Math.sqrt(N),
        maxFracErr,
      };
    });
    const meanRatio = numbers.rmsMean / numbers.seMean;
    const medRatio = numbers.rmsMed / numbers.seMed;
    record('numbers: RMS mean error ~ analytic SE (0.7-1.3x)',
      meanRatio > 0.7 && meanRatio < 1.3,
      `RMS ${numbers.rmsMean.toFixed(3)} vs SE ${numbers.seMean.toFixed(3)} (ratio ${meanRatio.toFixed(2)})`);
    record('numbers: RMS median error ~ analytic SE (0.7-1.4x)',
      medRatio > 0.7 && medRatio < 1.4,
      `RMS ${numbers.rmsMed.toFixed(3)} vs SE ${numbers.seMed.toFixed(3)} (ratio ${medRatio.toFixed(2)})`);
    record('numbers: threshold fraction within 0.03 of {0,1}', numbers.maxFracErr < 0.03, `max |fraction - truth| = ${numbers.maxFracErr.toFixed(3)}`);

    // ---- 2. surface at the analytic interface ----
    const surface = await page.evaluate(async () => {
      const mod = await import(/* @vite-ignore */ '/src/kernel/synthetic.ts' as string);
      const stats = await import(/* @vite-ignore */ '/src/kernel/stats.ts' as string);
      const iso = await import(/* @vite-ignore */ '/src/kernel/isosurface.ts' as string);
      const ens = mod.makeStepEnsemble({ nx: 24, ny: 16, nz: 16, nMembers: 200, seed: 12345, spread: 0.8 });
      const a = stats.analyseEnsemble(ens);
      const f = stats.computeField(a, { mode: 'quantile', quantile: 0.5, threshold: 15, side: 'above' }, {
        lowerQuantile: 0.1, upperQuantile: 0.9, minCoverage: 0.5, minSupport: 2,
      });
      const geo = iso.extractIsosurface({
        shape: ens.shape, scalar: f.scalar, nodata: f.nodata,
        undetermined: f.nodata, noEvidence: f.nodata, isoValue: 15,
      });
      let maxDev = 0;
      for (let v = 0; v < geo.vertexClass.length; v++) {
        maxDev = Math.max(maxDev, Math.abs(geo.positions[v * 3] - 12));
      }
      return { triangles: geo.triangleCount, maxDev };
    });
    record('surface: triangles exist', surface.triangles > 0, `${surface.triangles} triangles`);
    record('surface: near x=12 interface', surface.maxDev < 1.7, `max |x - 12| = ${surface.maxDev.toFixed(3)}`);

    // ---- 3. connectivity after all-member deletion ----
    const conn = await page.evaluate(async () => {
      const mod = await import(/* @vite-ignore */ '/src/kernel/synthetic.ts' as string);
      const stats = await import(/* @vite-ignore */ '/src/kernel/stats.ts' as string);
      const iso = await import(/* @vite-ignore */ '/src/kernel/isosurface.ts' as string);
      let ens = mod.makeStepEnsemble({ nx: 24, ny: 12, nz: 12, nMembers: 10, seed: 8, spread: 0.8 });
      for (let m = 0; m < ens.members.length; m++) ens = mod.deleteBandFromMember(ens, m, 11, 13);
      const a = stats.analyseEnsemble(ens);
      const comps = iso.gridComponents(ens.shape, a.nodata, 6);
      return { count: comps.count, sizes: comps.sizes };
    });
    record('connectivity: deletion severs region into 2', conn.count === 2, `components = ${conn.count}, sizes = ${JSON.stringify(conn.sizes)}`);

    // ---- 4. rendered pixels: low side darker than high side ----
    // Turn the volume on so the whole field fills the frame, then sample the
    // canvas in the left and right thirds.
    await page.locator('#showVolume').check();
    await page.locator('#opacityMode').selectOption('constant');
    await page.locator('#showIso').uncheck();
    await page.locator('#showUndetermined').uncheck();
    await page.locator('#showSlice').uncheck();
    await page.waitForTimeout(600);
    // Use a string body: tsx/esbuild injects a `__name` helper into arrow
    // functions, which does not exist inside the browser page context.
    const lum = (await page.evaluate(`(() => {
      const canvases = Array.from(document.querySelectorAll('canvas'));
      const c = canvases.find((x) => x.width > 400 && x.getContext('webgl2'));
      if (!c) return null;
      const gl = c.getContext('webgl2');
      const w = c.width, h = c.height;
      const buf = new Uint8Array(w * h * 4);
      gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, buf);
      function sample(x0, x1) {
        let sum = 0, n = 0;
        for (let y = Math.floor(h * 0.3); y < h * 0.7; y++) {
          for (let x = Math.floor(w * x0); x < Math.floor(w * x1); x++) {
            const o = (y * w + x) * 4;
            sum += 0.2126 * buf[o] + 0.7152 * buf[o + 1] + 0.0722 * buf[o + 2];
            n++;
          }
        }
        return n ? sum / n : 0;
      }
      return { left: sample(0.1, 0.3), right: sample(0.7, 0.9) };
    })()`)) as { left: number; right: number } | null;
    if (!lum) {
      record('image: canvas readback', false, 'could not read webgl canvas');
    } else {
      record('image: high side brighter than low side', lum.right > lum.left + 5,
        `left luminance ${lum.left.toFixed(1)}, right ${lum.right.toFixed(1)}`);
    }

    await page.screenshot({ path: 'test-results/validate-render.png' });
    await browser.close();
  } finally {
    proc.kill('SIGKILL');
    await Promise.race([
      once(proc, 'exit').catch(() => {}),
      new Promise((r) => setTimeout(r, 2000)),
    ]);
  }

  const failed = checks.filter((c) => !c.pass);
  console.log(`\n${checks.length - failed.length}/${checks.length} checks passed`);
  process.exit(failed.length > 0 ? 1 : 0);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
