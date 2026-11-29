/**
 * Grünwald–Patiño inferno approximation, matching the GLSL used in the volume
 * shader so the legend, the 2D slice and the 3D volume agree exactly.
 */
const C0 = [0.0002189403691192265, 0.001651004631001012, -0.01948089843709187];
const C1 = [0.1065134194856116, 0.5639564367884091, 3.932712388889277];
const C2 = [11.60249308247187, -3.972853965665698, -15.9423941062914];
const C3 = [-41.70399613139459, 17.43639888205313, 44.35414519872813];
const C4 = [77.162935699427, -33.40235894210092, -81.80730925738993];
const C5 = [-71.31942824499214, 32.62606426397723, 73.20951985803202];
const C6 = [25.13112622477341, -12.24266895238567, -23.07032500287172];

function poly(t: number): [number, number, number] {
  const out: [number, number, number] = [0, 0, 0];
  for (let a = 0; a < 3; a++) {
    out[a] = C0[a] + t * (C1[a] + t * (C2[a] + t * (C3[a] + t * (C4[a] + t * (C5[a] + t * C6[a])))));
  }
  return out;
}

/** Inferno RGB in [0,1]^3 for t in [0,1]. */
export function inferno(t: number): [number, number, number] {
  const tt = t < 0 ? 0 : t > 1 ? 1 : t;
  const c = poly(tt);
  return [clamp01(c[0]), clamp01(c[1]), clamp01(c[2])];
}

export function infernoCss(t: number, alpha = 1): string {
  const [r, g, b] = inferno(t);
  return `rgba(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)},${alpha})`;
}

function clamp01(x: number): number {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

/** A CSS linear-gradient string sampling inferno at n stops. */
export function infernoGradientCss(n = 12): string {
  const stops: string[] = [];
  for (let i = 0; i < n; i++) {
    const t = i / (n - 1);
    stops.push(`${infernoCss(t)} ${(t * 100).toFixed(1)}%`);
  }
  return `linear-gradient(to right, ${stops.join(', ')})`;
}
