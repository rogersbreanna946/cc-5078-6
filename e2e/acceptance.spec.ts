import { test, expect, type Page } from '@playwright/test';
import { resolve } from 'node:path';
import { fixtureDir } from './acceptance-fixtures';

async function boot(page: Page) {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push('PAGEERROR: ' + e.message));
  await page.goto('/');
  await expect(page.locator('#status-kernel')).toContainText('kernel OK');
  await page.waitForTimeout(300);
  return errors;
}

async function settled(page: Page) {
  await expect(page.locator('#status-kernel')).toHaveText(/kernel OK/);
  await page.waitForTimeout(200);
}

async function importFixture(page: Page, name: string) {
  await page.locator('#importFile').setInputFiles(resolve(fixtureDir, name));
  await settled(page);
}

test.describe('acceptance ensembles from the plotting viewport', () => {
  test('the complete acceptance ensemble imports with full support and no errors', async ({ page }) => {
    const errors = await boot(page);
    await importFixture(page, 'acceptance-complete.json');
    await expect(page.locator('#status-members')).toContainText('10 members');
    await expect(page.locator('#status-grid')).toContainText('6×4×4');
    // Full support everywhere: coverage 100%.
    await expect(page.locator('#summaryStats')).toContainText('10–10');
    await expect(page.locator('#summaryStats')).toContainText('100–100%');
    expect(errors).toEqual([]);
    await page.screenshot({ path: 'test-results/acceptance-01-complete.png' });
  });

  test('manual threshold selection drives the real probability distribution', async ({ page }) => {
    await boot(page);
    await importFixture(page, 'acceptance-complete.json');
    // Switch to threshold fraction mode and pick a threshold manually.
    await page.locator('#modeSeg button[data-mode="threshold"]').click();
    await settled(page);
    await page.locator('#threshold').fill('15');
    await page.locator('#threshold').dispatchEvent('input');
    await settled(page);
    await expect(page.locator('#legendCaption')).toContainText('Fraction of members');
    // The step field is ~0 on the low-x half and ~1 on the high-x half; the
    // reported fraction range must span both endpoints using real computation.
    const summary = await page.locator('#summaryStats').innerText();
    expect(summary).toMatch(/fraction range/i);
    const rangeMatch = summary.match(/fraction range\s*([\d.]+)\s*[–\-]\s*([\d.]+)/i);
    expect(rangeMatch).not.toBeNull();
    // Real computation must reach both ends of the probability scale.
    expect(Number(rangeMatch![1])).toBeLessThanOrEqual(0.05);
    expect(Number(rangeMatch![2])).toBeGreaterThanOrEqual(0.95);
    await page.screenshot({ path: 'test-results/acceptance-02-threshold.png' });
  });

  test('a concentrated gap is drawn as an undetermined region, not a confident value', async ({ page }) => {
    await boot(page);
    await importFixture(page, 'acceptance-concentrated-gap.json');
    // Raise the coverage floor above the damaged voxel's 50% support so the
    // undetermined region must appear (the controls drive the real kernel).
    await page.locator('#minCoverage').fill('0.7');
    await page.locator('#minCoverage').dispatchEvent('input');
    await page.locator('#minSupport').fill('6');
    await page.locator('#minSupport').dispatchEvent('input');
    await settled(page);
    await expect(page.locator('#summaryStats')).toContainText('low coverage');
    const summary = await page.locator('#summaryStats').innerText();
    const lowCov = summary.match(/low coverage\s*(\d+)/i);
    expect(lowCov).not.toBeNull();
    expect(Number(lowCov![1])).toBeGreaterThan(0);
    // Support is partial but never zero at the gap: no-evidence stays 0.
    await expect(page.locator('#summaryStats')).toContainText('no evidence');
    // The point inspector at the damaged voxel reports 5/10 support explicitly.
    await page.locator('#pickI').fill('5');
    await page.locator('#pickJ').fill('3');
    await page.locator('#pickK').fill('0');
    await page.locator('#pickBtn').click();
    await settled(page);
    await expect(page.locator('#probeHost')).toContainText('5 / 10');
    await expect(page.locator('#probeHost')).toContainText('5 of 10');
    await page.screenshot({ path: 'test-results/acceptance-03-undetermined.png' });
  });

  test('paired random and high-value ensembles share the same partial-support count', async ({ page }) => {
    const errors = await boot(page);
    await importFixture(page, 'acceptance-random-missing.json');
    const randomSummary = await page.locator('#summaryStats').innerText();
    await importFixture(page, 'acceptance-highvalue-missing.json');
    const highSummary = await page.locator('#summaryStats').innerText();
    // Both removed exactly 20 entries; the support min reported in the summary
    // must be identical even though the mechanisms differ.
    const supportRange = (s: string) => (s.match(/support\s*(\d+)\s*[–\-]\s*(\d+)/i) ?? [])[0];
    expect(supportRange(randomSummary)).toBe(supportRange(highSummary));
    expect(errors).toEqual([]);
  });

  test('an exception during import is surfaced by the interface and keeps the prior field', async ({ page }) => {
    await boot(page);
    // First load a valid ensemble so there is a known good field to fall back to.
    await importFixture(page, 'acceptance-complete.json');
    // A structurally invalid file must produce the shared error banner, not a
    // crash or a silently fabricated field.
    await page.locator('#importFile').setInputFiles({
      name: 'broken.json',
      mimeType: 'application/json',
      buffer: Buffer.from('{"shape":{"nx":2},"members":[]}'),
    });
    await expect(page.locator('.banner.err')).toBeVisible();
    await expect(page.locator('#status-kernel')).toContainText('kernel error: import');
    // The previously imported valid ensemble remains on screen.
    await expect(page.locator('#status-grid')).toContainText('6×4×4');
    await page.screenshot({ path: 'test-results/acceptance-04-error.png' });
  });
});
