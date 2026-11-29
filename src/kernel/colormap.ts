/**
 * Colour and opacity mapping. The point of this module is that every visual
 * channel has a *stated* data basis, is invertible enough to be explained in a
 * legend, and never silently encodes something it was not asked to encode.
 *
 * Two independent choices are made by the user:
 *
 *  - COLOUR encodes the scalar statistic (quantile value or threshold fraction).
 *    It is a function of the statistic only.
 *  - OPACITY encodes a separate, explicitly named quantity:
 *      'coverage'      -> alpha = support fraction (default; missing data reads as transparent)
 *      'confidence'    -> alpha = closeness to full support, a monotone re-encoding of coverage
 *      'uncertainty'   -> alpha = normalised interval width (WIDE = transparent),
 *                         i.e. high-variance regions are *less* opaque, not more
 *      'constant'      -> alpha = 1 (opaque), for a clean isosurface read
 *
 * "High variance means more opaque" is deliberately NOT a hidden default. If a
 * user selects 'uncertainty' they get the opposite, and the legend says so.
 */

export type OpacityMode = 'coverage' | 'confidence' | 'uncertainty' | 'constant';

export interface OpacityInput {
  /** Support fraction in [0,1]. */
  coverage: Float32Array;
  /** Interval width per voxel (high - low); non-finite where undefined. */
  intervalWidth: Float32Array;
  /** Width at or above which uncertainty-opacity reaches its floor. */
  widthScale: number;
}

/** Alpha in [0,1] per voxel for the chosen mode. */
export function computeAlpha(mode: OpacityMode, input: OpacityInput): Float32Array {
  const n = input.coverage.length;
  const out = new Float32Array(n);
  switch (mode) {
    case 'constant':
      out.fill(1);
      return out;
    case 'coverage': {
      for (let i = 0; i < n; i++) out[i] = clamp01(input.coverage[i]);
      return out;
    }
    case 'confidence': {
      // Map [0.5,1] coverage to [0,1]; below half support is effectively invisible.
      for (let i = 0; i < n; i++) {
        const c = clamp01(input.coverage[i]);
        out[i] = clamp01((c - 0.5) / 0.5);
      }
      return out;
    }
    case 'uncertainty': {
      const scale = input.widthScale > 0 ? input.widthScale : 1;
      for (let i = 0; i < n; i++) {
        const w = input.intervalWidth[i];
        if (!Number.isFinite(w)) {
          out[i] = 0; // no interval -> fully transparent, never spuriously opaque
          continue;
        }
        // Narrow interval -> 1; wide interval -> 0.4 floor so a wide band is still
        // faintly visible rather than vanishing.
        out[i] = 0.4 + 0.6 * clamp01(1 - w / scale);
      }
      return out;
    }
  }
}

function clamp01(x: number): number {
  if (!Number.isFinite(x)) return 0;
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

/** Human-readable description of the active opacity mapping, for the legend. */
export function describeOpacity(mode: OpacityMode, widthScale: number): string {
  switch (mode) {
    case 'coverage':
      return 'opacity = coverage (fraction of members with data). Missing support is transparent.';
    case 'confidence':
      return 'opacity = (coverage - 0.5) / 0.5, clamped. Below 50% support is invisible.';
    case 'uncertainty':
      return `opacity = 0.4 + 0.6 * (1 - interval width / ${widthScale.toFixed(2)}). Wide intervals are more transparent.`;
    case 'constant':
      return 'opacity = 1. Higher variance is NOT encoded as opacity in this mode.';
  }
}
