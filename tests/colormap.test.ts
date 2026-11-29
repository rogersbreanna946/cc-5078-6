import { describe, it, expect } from 'vitest';
import { computeAlpha, describeOpacity } from '../src/kernel/colormap.js';

describe('opacity mapping is explicit', () => {
  const coverage = Float32Array.from([0, 0.25, 0.5, 1]);
  const width = Float32Array.from([1, 2, 4, 8]);

  it('coverage mode is exactly the support fraction', () => {
    const a = computeAlpha('coverage', { coverage, intervalWidth: width, widthScale: 8 });
    expect(Array.from(a)).toEqual([0, 0.25, 0.5, 1]);
  });

  it('uncertainty mode makes WIDER intervals MORE transparent, never more opaque', () => {
    const a = computeAlpha('uncertainty', { coverage, intervalWidth: width, widthScale: 8 });
    for (let i = 1; i < a.length; i++) {
      expect(a[i]).toBeLessThanOrEqual(a[i - 1] + 1e-9);
    }
    expect(a[3]).toBeCloseTo(0.4, 6);
  });

  it('constant mode ignores both coverage and width', () => {
    const a = computeAlpha('constant', { coverage, intervalWidth: width, widthScale: 8 });
    expect(Array.from(a)).toEqual([1, 1, 1, 1]);
  });

  it('confidence mode zeroes out sub-half coverage', () => {
    const a = computeAlpha('confidence', { coverage, intervalWidth: width, widthScale: 8 });
    expect(a[0]).toBe(0);
    expect(a[1]).toBe(0);
    expect(a[2]).toBe(0);
    expect(a[3]).toBe(1);
  });

  it('non-finite interval width is transparent, not opaque', () => {
    const a = computeAlpha('uncertainty', {
      coverage,
      intervalWidth: Float32Array.from([NaN, NaN]),
      widthScale: 8,
    });
    expect(a[0]).toBe(0);
    expect(a[1]).toBe(0);
  });

  it('descriptions state the direction of the mapping', () => {
    expect(describeOpacity('uncertainty', 8)).toMatch(/more transparent/i);
    expect(describeOpacity('constant', 8)).toMatch(/NOT encoded/);
  });
});
