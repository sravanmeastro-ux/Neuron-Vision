/**
 * The score for the landing intro.
 *
 * The WebGL scene and the DOM copy are animated by two completely different
 * clocks - a requestAnimationFrame loop and a CSS `animation-delay` - so the
 * only thing keeping them in sync is that both read these numbers. Duplicating
 * a beat as a magic number in a shader and again as a hardcoded `3300ms` is how
 * the headline ends up landing before the book finishes assembling.
 *
 * All values are seconds from the first rendered frame.
 */

export type Beat = { readonly start: number; readonly end: number };

export const INTRO = {
  /** A single nucleus fades up at the origin. */
  nucleus: { start: 0.0, end: 0.45 },
  /** Three rings expand out of it and the electrons start running. */
  orbits: { start: 0.3, end: 1.5 },
  /** The atom divides: the rest fly out to their places on the book. */
  multiply: { start: 1.5, end: 2.6 },
  /** Each atom blooms its own cluster of particles into the open book. */
  morph: { start: 2.0, end: 3.6 },
  /** Nearest-neighbour links stitch the landed points together. */
  links: { start: 3.3, end: 4.4 },
  /** The headline starts here, deliberately overlapping the tail of `morph`
   *  so the two reads as one continuous motion rather than a slideshow. */
  copy: { start: 3.3, stagger: 0.14 },
} as const;

/** Past this the scene is fully settled and only idles. */
export const INTRO_END = INTRO.links.end + 0.6;

/** CSS `animation-delay` for the nth block of hero copy, in ms. */
export function copyDelayMs(index: number): number {
  return Math.round((INTRO.copy.start + index * INTRO.copy.stagger) * 1000);
}

export function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/** Normalised 0..1 position of `t` within a window, clamped at both ends. */
export function progress(t: number, start: number, end: number): number {
  return clamp01((t - start) / Math.max(end - start, 1e-4));
}

export function beat(t: number, b: Beat): number {
  return progress(t, b.start, b.end);
}

export function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = progress(x, edge0, edge1);
  return t * t * (3 - 2 * t);
}

export function easeOutCubic(t: number): number {
  const u = 1 - t;
  return 1 - u * u * u;
}

export function easeInOutCubic(t: number): number {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}
