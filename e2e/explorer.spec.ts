import { test, expect, type Page } from '@playwright/test';

async function boot(page: Page) {
  const errors: string[] = [];
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text());
  });
  page.on('pageerror', (e) => errors.push('PAGEERROR: ' + e.message));
  await page.goto('/');
  await expect(page.locator('#status-members')).toContainText('members');
  await page.waitForTimeout(400);
  return errors;
}

/** Wait until the kernel has recomputed: status pill is OK and summary present. */
async function settled(page: Page) {
  await expect(page.locator('#status-kernel')).toHaveText(/kernel OK/);
  await page.waitForTimeout(250);
}

test.describe('kernel-driven viewport', () => {
  test('boots without console errors and shows the field summary', async ({ page }) => {
    const errors = await boot(page);
    await settled(page);
    await expect(page.locator('#summaryStats .stat')).toHaveCount(6);
    // Default step scenario: support is full and coverage 100%.
    await expect(page.locator('#summaryStats')).toContainText('40–40');
    await expect(page.locator('#summaryStats')).toContainText('100–100%');
    expect(errors).toEqual([]);
    await page.screenshot({ path: 'test-results/01-default.png' });
  });

  test('changing the quantile recomputes the field numerically', async ({ page }) => {
    await boot(page);
    const before = await page.locator('#summaryStats').innerText();
    await page.locator('#quantile').fill('0.9');
    await page.locator('#quantile').dispatchEvent('input');
    await settled(page);
    const after = await page.locator('#summaryStats').innerText();
    expect(after).not.toBe(before);
    await expect(page.locator('#qVal')).toHaveText('90%');
  });

  test('threshold mode reports an empirical fraction', async ({ page }) => {
    await boot(page);
    await page.locator('#modeSeg button[data-mode="threshold"]').click();
    await settled(page);
    await expect(page.locator('#legendCaption')).toContainText('Fraction of members');
    await expect(page.locator('#proportionCaveat')).toContainText('not a confidence probability');
    await page.screenshot({ path: 'test-results/02-threshold.png' });
  });
});

test.describe('ensemble-only deletion is surfaced, not papered over', () => {
  test('deleting a band from one member reports reduced coverage, zero no-evidence', async ({ page }) => {
    await boot(page);
    await page.locator('#delMember').fill('1');
    await page.locator('#delX0').fill('10');
    await page.locator('#delX1').fill('12');
    await page.locator('#applyDeletion').click();
    await settled(page);
    // 1 of 40 members missing in the band -> coverage 97.5% -> displayed as 98-100%, support 39-40.
    await expect(page.locator('#summaryStats')).toContainText('39–40');
    await expect(page.locator('#summaryStats')).toContainText('98–100%');
    // No evidence stays 0: the other 39 members still provide data.
    await expect(page.locator('#summaryStats')).toContainText('no evidence');
    await page.screenshot({ path: 'test-results/03-single-member-deletion.png' });
  });

  test('deleting the band from ALL members produces no-evidence and severs composition', async ({ page }) => {
    await boot(page);
    await page.locator('#delX0').fill('10');
    await page.locator('#delX1').fill('12');
    await page.locator('#applyDeletionAll').click();
    await settled(page);
    await expect(page.locator('#summaryStats')).toContainText('no evidence');
    await expect(page.locator('#summaryStats .stat.bad')).toHaveCount(1);
    // The integrity panel must report the valid region split into two components.
    await expect(page.locator('#integrityHost')).toContainText('severed');
    await expect(page.locator('#integrityHost')).toContainText('2 components');
    await page.screenshot({ path: 'test-results/04-full-band-deletion.png' });
  });
});

test.describe('point inspector discloses members', () => {
  test('inspecting a voxel lists every member value with missing flags', async ({ page }) => {
    await boot(page);
    await page.locator('#pickI').fill('5');
    await page.locator('#pickJ').fill('3');
    await page.locator('#pickK').fill('3');
    await page.locator('#pickBtn').click();
    await settled(page);
    const rows = page.locator('table.members tbody tr');
    await expect(rows).toHaveCount(40);
    await expect(page.locator('#probeHost')).toContainText('40 / 40');
    await page.screenshot({ path: 'test-results/05-point-inspector.png' });
  });

  test('after a deletion, the affected member shows as missing at the band', async ({ page }) => {
    await boot(page);
    await page.locator('#delMember').fill('2');
    await page.locator('#delX0').fill('4');
    await page.locator('#delX1').fill('6');
    await page.locator('#applyDeletion').click();
    await page.locator('#pickI').fill('5');
    await page.locator('#pickJ').fill('3');
    await page.locator('#pickK').fill('3');
    await page.locator('#pickBtn').click();
    await settled(page);
    // member 2 is index 1; its row should be marked missing.
    await expect(page.locator('table.members tbody tr.missing')).toHaveCount(1);
    await expect(page.locator('#probeHost')).toContainText('39 / 40');
    await page.screenshot({ path: 'test-results/06-missing-member.png' });
  });
});

test.describe('render modes', () => {
  test('volume raymarch can be enabled without errors', async ({ page }) => {
    const errors = await boot(page);
    await page.locator('#showVolume').check();
    await settled(page);
    await page.screenshot({ path: 'test-results/07-volume.png' });
    expect(errors).toEqual([]);
  });

  test('opacity mapping is documented and switchable', async ({ page }) => {
    await boot(page);
    await page.locator('#opacityMode').selectOption('uncertainty');
    await settled(page);
    await expect(page.locator('#opacityCaption')).toContainText('Wide intervals are more transparent');
    await page.locator('#opacityMode').selectOption('constant');
    await settled(page);
    await expect(page.locator('#opacityCaption')).toContainText('NOT encoded');
  });
});

test.describe('failure feedback returns to the UI', () => {
  test('an invalid band reports an error banner and keeps the kernel consistent', async ({ page }) => {
    await boot(page);
    await page.locator('#delX0').fill('20');
    await page.locator('#delX1').fill('5'); // x0 > x1
    await page.locator('#applyDeletion').click();
    await expect(page.locator('.banner.err')).toBeVisible();
    await expect(page.locator('#status-kernel')).toContainText('kernel error');
    await page.screenshot({ path: 'test-results/08-error.png' });
  });
});

test.describe('controlled outlier and weights', () => {
  test('applying an outlier keeps support full but shifts the mean', async ({ page }) => {
    await boot(page);
    // Inspect a low-side voxel first.
    await page.locator('#pickI').fill('2');
    await page.locator('#pickJ').fill('3');
    await page.locator('#pickK').fill('3');
    await page.locator('#pickBtn').click();
    const meanBefore = await page.locator('#probeHost').innerText();
    await page.locator('#outMember').fill('1');
    await page.locator('#outOffset').fill('40');
    await page.locator('#applyOutlier').click();
    await settled(page);
    // Support must remain full: the outlier is present, not missing.
    await expect(page.locator('#probeHost')).toContainText('40 / 40');
    const meanAfter = await page.locator('#probeHost').innerText();
    expect(meanAfter).not.toBe(meanBefore);
    await expect(page.locator('#outlierNote')).toContainText('still present');
    await page.screenshot({ path: 'test-results/09-outlier.png' });
  });

  test('setting a member weight is reflected in the effective n', async ({ page }) => {
    await boot(page);
    await page.locator('#pickI').fill('2');
    await page.locator('#pickJ').fill('3');
    await page.locator('#pickK').fill('3');
    await page.locator('#pickBtn').click();
    await expect(page.locator('#probeHost')).toContainText('effective n');
    // Equal weights -> effective n = 40.
    await expect(page.locator('#probeHost')).toContainText('40.00');
    await page.locator('#wMember').fill('1');
    await page.locator('#wValue').fill('50');
    await page.locator('#setWeight').click();
    await settled(page);
    // A single heavy member drops effective n toward 1.
    const txt = await page.locator('#probeHost').innerText();
    const m = txt.match(/effective n\s*([\d.]+)/i);
    expect(m).not.toBeNull();
    expect(Number(m![1])).toBeLessThan(5);
    await expect(page.locator('#weightsNote')).toContainText('reweighted');
  });

  test('the point inspector shows a local distribution chart', async ({ page }) => {
    await boot(page);
    await page.locator('#pickI').fill('2');
    await page.locator('#pickJ').fill('3');
    await page.locator('#pickK').fill('3');
    await page.locator('#pickBtn').click();
    await settled(page);
    await expect(page.locator('#probeHost svg rect').first()).toBeVisible();
    await expect(page.locator('#probeHost')).toContainText('median (amber line)');
    await expect(page.locator('#probeHost')).toContainText('n with data');
    await page.screenshot({ path: 'test-results/10-distribution.png' });
  });
});

test.describe('scenario switching', () => {
  test('the heteroscedastic ramp shows spread that grows with x', async ({ page }) => {
    await boot(page);
    await page.locator('#scenario').selectOption('ramp');
    await page.locator('#rebuild').click();
    await settled(page);
    await expect(page.locator('#status-grid')).toContainText('24×16×16');
    // Probe low-x and high-x on the same y,z and compare max-min (spread).
    await page.locator('#pickI').fill('1');
    await page.locator('#pickJ').fill('8');
    await page.locator('#pickK').fill('8');
    await page.locator('#pickBtn').click();
    await settled(page);
    const lowX = await page.locator('#probeHost').innerText();
    await page.locator('#pickI').fill('22');
    await page.locator('#pickBtn').click();
    await settled(page);
    const highX = await page.locator('#probeHost').innerText();
    const spread = (t: string) => {
      const mm = t.match(/min \/ max\s*([\d.]+) \/ ([\d.]+)/i);
      return mm ? Number(mm[2]) - Number(mm[1]) : -1;
    };
    expect(spread(highX)).toBeGreaterThan(spread(lowX));
    await page.screenshot({ path: 'test-results/11-ramp.png' });
  });

  test('out-of-range grid parameters are refused with a message', async ({ page }) => {
    await boot(page);
    await page.locator('#nx').fill('2');
    await page.locator('#rebuild').click();
    await expect(page.locator('.banner.err')).toBeVisible();
    await expect(page.locator('.banner.err')).toContainText('at least 4');
  });
});

test.describe('ensemble import', () => {
  test('imports a JSON file with explicit nulls and weight warnings', async ({ page }) => {
    await boot(page);
    const payload = {
      shape: { nx: 4, ny: 4, nz: 4, spacing: { x: 1, y: 1, z: 1 } },
      source: 'e2e import',
      members: [
        { id: 'a', weight: 2, values: Array.from({ length: 64 }, (_, v) => (v % 7 === 0 ? null : 10 + (v % 5))) },
        { id: 'b', weight: 1, values: Array.from({ length: 64 }, (_, v) => 20 + (v % 5)) },
        { id: 'c', weight: 1, values: Array.from({ length: 64 }, () => 15) },
      ],
    };
    await page.locator('#importFile').setInputFiles({
      name: 'ens.json',
      mimeType: 'application/json',
      buffer: Buffer.from(JSON.stringify(payload)),
    });
    await settled(page);
    await expect(page.locator('#status-grid')).toContainText('4×4×4');
    await expect(page.locator('#status-members')).toContainText('3 members');
    await expect(page.locator('#importNote')).toContainText('Imported with notes');
    await page.locator('#pickI').fill('0');
    await page.locator('#pickJ').fill('0');
    await page.locator('#pickK').fill('0');
    await page.locator('#pickBtn').click();
    await settled(page);
    // Voxel 0 is null in member a -> support 2 of 3.
    await expect(page.locator('#probeHost')).toContainText('2 / 3');
    await expect(page.locator('table.members tbody tr.missing')).toHaveCount(1);
    await page.screenshot({ path: 'test-results/12-import.png' });
  });

  test('malformed import reports an error, keeps the prior ensemble', async ({ page }) => {
    await boot(page);
    await page.locator('#importFile').setInputFiles({
      name: 'bad.json',
      mimeType: 'application/json',
      buffer: Buffer.from('{"shape":{"nx":2},"members":[]}'),
    });
    // Errors surface through the kernel guard into the shared error banner.
    await expect(page.locator('.banner.err')).toBeVisible();
    await expect(page.locator('#status-kernel')).toContainText('kernel error: import');
    // The original synthetic ensemble is still shown.
    await expect(page.locator('#status-grid')).toContainText('24×16×16');
  });
});
