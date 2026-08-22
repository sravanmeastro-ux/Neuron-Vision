/**
 * An open book, as an analytic surface.
 *
 * Split out of `AtomAssembly.tsx` so the landing shape is pure arithmetic with
 * no imports: the same numbers the GPU draws can be sampled offline, and the
 * book cannot drift from a copy of itself.
 *
 * Everything is in book units, then multiplied by `BOOK_SCALE`. The spine sits
 * on the origin, pages open toward +Z (the camera), Y is up. Each page is a
 * slightly cupped rectangle hinged at the gutter; the covers wrap the backs;
 * the fore-edges show a thin stack of paper. That is the whole silhouette -
 * an open book reads as two pages and a spine, and anything else is decoration
 * on those three.
 */

export const BOOK_SCALE = 1.22;

export type Vec3 = { x: number; y: number; z: number };

/**
 * Shading masks packed onto the same channels the particle shaders already
 * read. The names are historical (they used to describe a face); the values
 * are not.
 *
 *   feature  ridges: page edges, text, spine
 *   eye      unused (kept so the attribute layout does not change)
 *   eyeU/V   page UV, spine → edge and bottom → top
 *   hair     1 on the cover and binding, 0 on paper
 *   crease   gutter and binding occlusion
 *   tech     glowing script on the page, foil on the cover
 */
export type Surface = {
  feature: number;
  eye: number;
  eyeU: number;
  eyeV: number;
  hair: number;
  crease: number;
  tech: number;
};

export type BookCoord = {
  /** 0 at the spine, 1 at the fore-edge (or 0..1 across the stack / gutter). */
  u: number;
  /** 0 at the bottom of the page, 1 at the top. */
  v: number;
  /** -1 left page, +1 right page. */
  side: number;
  /** 0 page, 1 cover, 2 fore-edge, 3 spine. */
  layer: number;
};

export const LAYER_PAGE = 0;
export const LAYER_COVER = 1;
export const LAYER_EDGE = 2;
export const LAYER_SPINE = 3;

const clamp01 = (v: number): number => (v < 0 ? 0 : v > 1 ? 1 : v);
const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;

function gate(t: number): number {
  const u = clamp01(t);
  return u * u * (3 - 2 * u);
}

/** Half-width of one page, and half-height of the book, in book units.
 *  Landscape on purpose: a tall rectangle reads as a tablet or a face oval;
 *  a wide spread reads as an open book. */
const PAGE_W = 1.14;
const PAGE_H = 0.78;
/** How far each page tilts out of the XY plane toward the camera.
 *  Large enough that the two pages form a V, not a flat card. */
const OPEN = 0.64;
const COS_OPEN = Math.cos(OPEN);
const SIN_OPEN = Math.sin(OPEN);
/** Outer-edge lift, and the drop into the gutter. */
const CURL = 0.2;
const GUTTER = 0.18;
const COVER_THICK = 0.07;
const PAGE_STACK = 0.11;
const SPINE_R = 0.08;

const GOLDEN = 0.5 * (Math.sqrt(5) - 1);

const PAGE_FRACTION = 0.8;
const COVER_FRACTION = 0.08;
const EDGE_FRACTION = 0.07;

const layerCounts = (count: number): [number, number, number, number] => {
  const page = Math.round(count * PAGE_FRACTION);
  const cover = Math.round(count * COVER_FRACTION);
  const edge = Math.round(count * EDGE_FRACTION);
  return [page, cover, edge, count - page - cover - edge];
};

/** World-space area of the two reading surfaces, used to convert counts to spacing. */
function pageArea(): number {
  return 2 * PAGE_W * 2 * PAGE_H * BOOK_SCALE * BOOK_SCALE;
}

function fill2d(j: number, n: number): [number, number] {
  const denom = Math.max(n, 1);
  return [((j + 0.5) * GOLDEN) % 1, (j + 0.5) / denom];
}

function pagePoint(u: number, v: number, side: number, out: Vec3): void {
  const uu = clamp01(u);
  const vv = clamp01(v);
  const s = uu * PAGE_W;
  const cup = CURL * uu * uu * (0.55 + 0.45 * (2 * vv - 1) * (2 * vv - 1));
  const gutter = GUTTER * (1 - uu) * (1 - uu);
  const wave = 0.022 * Math.sin(vv * Math.PI) * uu;
  // Ruled lines pressed into the paper, so the spread reads as a book even
  // before the shader paints ink.
  const ruled =
    0.007 *
    Math.sin(vv * Math.PI * 22) *
    gate((uu - 0.12) / 0.06) *
    gate((0.9 - uu) / 0.06) *
    gate((vv - 0.1) / 0.06) *
    gate((0.9 - vv) / 0.06);
  out.x = side * s * COS_OPEN * BOOK_SCALE;
  out.y = (vv - 0.5) * 2 * PAGE_H * BOOK_SCALE;
  out.z = (s * SIN_OPEN + cup - gutter + wave - ruled) * BOOK_SCALE;
}

function pageNormalHint(side: number, out: Vec3): void {
  out.x = -side * SIN_OPEN;
  out.y = 0;
  out.z = COS_OPEN;
}

/**
 * Sample `i` of `count` across the four layers. Pages take most of the budget:
 * that is the surface that has to read as paper, and the covers and edges only
 * have to exist as a silhouette.
 */
export function bookSampleCoord(i: number, count: number, out: BookCoord): void {
  const [page, cover, edge] = layerCounts(count);

  if (i < page) {
    const half = Math.ceil(page / 2);
    const left = i < half;
    const j = left ? i : i - half;
    const n = left ? half : page - half;
    const [u, v] = fill2d(j, n);
    out.u = u;
    out.v = v;
    out.side = left ? -1 : 1;
    out.layer = LAYER_PAGE;
    return;
  }

  if (i < page + cover) {
    const k = i - page;
    const half = Math.ceil(cover / 2);
    const left = k < half;
    const j = left ? k : k - half;
    const n = left ? half : cover - half;
    const [u, v] = fill2d(j, n);
    out.u = u;
    out.v = v;
    out.side = left ? -1 : 1;
    out.layer = LAYER_COVER;
    return;
  }

  if (i < page + cover + edge) {
    const k = i - page - cover;
    const half = Math.ceil(edge / 2);
    const left = k < half;
    const j = left ? k : k - half;
    const n = left ? half : edge - half;
    const [u, v] = fill2d(j, n);
    out.u = u;
    out.v = v;
    out.side = left ? -1 : 1;
    out.layer = LAYER_EDGE;
    return;
  }

  const k = i - page - cover - edge;
  const spine = Math.max(count - page - cover - edge, 1);
  const [u, v] = fill2d(k, spine);
  out.u = u;
  out.v = v;
  out.side = u < 0.5 ? -1 : 1;
  out.layer = LAYER_SPINE;
}

export function bookSampleWeight(coord: BookCoord, count: number): number {
  const [page, cover, edge, spine] = layerCounts(count);
  const pageDensity = page / pageArea();
  const coverArea = pageArea() * 1.08;
  const edgeArea = 2 * 2 * PAGE_H * PAGE_STACK * BOOK_SCALE * BOOK_SCALE;
  const spineArea = 2 * PAGE_H * Math.PI * SPINE_R * BOOK_SCALE * BOOK_SCALE;
  const local =
    coord.layer === LAYER_PAGE
      ? pageDensity
      : coord.layer === LAYER_COVER
        ? cover / Math.max(coverArea, 1e-6)
        : coord.layer === LAYER_EDGE
          ? edge / Math.max(edgeArea, 1e-6)
          : spine / Math.max(spineArea, 1e-6);
  return pageDensity / Math.max(local, 1e-8);
}

export function bookSampleCoverage(coord: BookCoord, count: number): number {
  return bookSampleWeight(coord, count);
}

export function bookSampleSpacing(weight: number, count: number): number {
  const [page] = layerCounts(count);
  const density = page / pageArea();
  return Math.sqrt(weight / Math.max(density, 1e-8));
}

/** Scatter a sample in UV so the lattice does not print through the paper. */
export function bookScatterCoord(
  coord: BookCoord,
  spacing: number,
  randA: number,
  randB: number,
): void {
  const radius = spacing * 0.45 * Math.sqrt(randA);
  const angle = randB * Math.PI * 2;
  const du = (Math.cos(angle) * radius) / (PAGE_W * BOOK_SCALE);
  const dv = (Math.sin(angle) * radius) / (2 * PAGE_H * BOOK_SCALE);
  coord.u = clamp01(coord.u + du);
  coord.v = clamp01(coord.v + dv);
}

function scriptMask(u: number, v: number): number {
  const line = 1 - gate(Math.abs(((v * 26) % 1) - 0.5) / 0.09);
  const margin = gate((u - 0.11) / 0.05) * gate((0.9 - u) / 0.05);
  const block = gate((v - 0.12) / 0.06) * gate((0.88 - v) / 0.06);
  const row = Math.floor(v * 26);
  const ragged = ((Math.sin(row * 17.13) * 43758.5453) % 1) + 1;
  const frac = ragged - Math.floor(ragged);
  return line * margin * block * (frac > 0.2 ? 1 : 0);
}

function coverFoil(u: number, v: number): number {
  const dx = Math.abs(u - 0.52) / 0.16;
  const dy = Math.abs(v - 0.56) / 0.22;
  return (1 - gate(dx)) * (1 - gate(dy)) * 0.85;
}

export function bookSurface(coord: BookCoord, out: Vec3, surf: Surface): void {
  const u = clamp01(coord.u);
  const v = clamp01(coord.v);
  const side = coord.side < 0 ? -1 : 1;
  const n = scratchN;

  if (coord.layer === LAYER_COVER) {
    const eu = -0.035 + u * 1.07;
    const ev = -0.04 + v * 1.08;
    pagePoint(eu, ev, side, out);
    pageNormalHint(side, n);
    out.x -= n.x * COVER_THICK * BOOK_SCALE;
    out.y -= n.y * COVER_THICK * BOOK_SCALE;
    out.z -= n.z * COVER_THICK * BOOK_SCALE;
    const foil = coverFoil(u, v);
    surf.feature = 0.22 + foil * 0.4;
    surf.eye = 0;
    surf.eyeU = u;
    surf.eyeV = v;
    surf.hair = 1;
    surf.crease = 0.18;
    surf.tech = foil;
    return;
  }

  if (coord.layer === LAYER_EDGE) {
    pagePoint(1, v, side, out);
    pageNormalHint(side, n);
    const depth = u * PAGE_STACK * BOOK_SCALE;
    out.x -= n.x * depth;
    out.y -= n.y * depth;
    out.z -= n.z * depth;
    // Nudge onto the cut, so the stack reads as thickness rather than as a
    // second page sitting on the first.
    out.x += side * 0.012 * BOOK_SCALE;
    surf.feature = 0.55;
    surf.eye = 0;
    surf.eyeU = 1;
    surf.eyeV = v;
    surf.hair = 0.08;
    surf.crease = 0.12;
    surf.tech = 0;
    return;
  }

  if (coord.layer === LAYER_SPINE) {
    const phi = lerp(-OPEN - 0.15, OPEN + 0.15, u);
    const y = (v - 0.5) * 2 * PAGE_H;
    out.x = Math.sin(phi) * SPINE_R * BOOK_SCALE;
    out.y = y * BOOK_SCALE;
    out.z = (-GUTTER - SPINE_R + Math.cos(phi) * SPINE_R * 0.35) * BOOK_SCALE;
    surf.feature = 0.35;
    surf.eye = 0;
    surf.eyeU = 0;
    surf.eyeV = v;
    surf.hair = 0.92;
    surf.crease = 0.72;
    surf.tech = 0.08 * gate(1 - Math.abs(v - 0.55) / 0.2);
    return;
  }

  pagePoint(u, v, side, out);
  const script = scriptMask(u, v);
  const edge =
    gate((u - 0.93) / 0.04) +
    gate((0.025 - v) / 0.03) +
    gate((v - 0.975) / 0.03);
  const gutter = (1 - u) * (1 - u);
  surf.feature = script * 0.45 + Math.min(edge, 1) * 0.5;
  surf.eye = 0;
  surf.eyeU = u;
  surf.eyeV = v;
  surf.hair = 0;
  surf.crease = gutter * 0.85;
  surf.tech = script * 0.9;
}

const scratchN: Vec3 = { x: 0, y: 0, z: 0 };
const probeA: Vec3 = { x: 0, y: 0, z: 0 };
const probeB: Vec3 = { x: 0, y: 0, z: 0 };
const probeSurf: Surface = {
  feature: 0,
  eye: 0,
  eyeU: 0,
  eyeV: 0,
  hair: 0,
  crease: 0,
  tech: 0,
};
const probeCoord: BookCoord = { u: 0, v: 0, side: 1, layer: 0 };

export function bookNormal(
  coord: BookCoord,
  base: Vec3,
  out: Vec3,
  eps: number,
): void {
  const e = Math.max(eps, 0.004);
  const du = e / Math.max(PAGE_W * BOOK_SCALE, 1e-4);
  const dv = e / Math.max(2 * PAGE_H * BOOK_SCALE, 1e-4);

  probeCoord.u = coord.u + du;
  probeCoord.v = coord.v;
  probeCoord.side = coord.side;
  probeCoord.layer = coord.layer;
  bookSurface(probeCoord, probeA, probeSurf);

  probeCoord.u = coord.u;
  probeCoord.v = coord.v + dv;
  bookSurface(probeCoord, probeB, probeSurf);

  const ax = probeA.x - base.x;
  const ay = probeA.y - base.y;
  const az = probeA.z - base.z;
  const bx = probeB.x - base.x;
  const by = probeB.y - base.y;
  const bz = probeB.z - base.z;

  let nx = ay * bz - az * by;
  let ny = az * bx - ax * bz;
  let nz = ax * by - ay * bx;
  const nl = Math.hypot(nx, ny, nz);

  if (nl < 1e-12) {
    pageNormalHint(coord.side, out);
    if (coord.layer === LAYER_COVER) {
      out.x = -out.x;
      out.y = -out.y;
      out.z = -out.z;
    }
    return;
  }

  nx /= nl;
  ny /= nl;
  nz /= nl;

  // Pages and edges face the reader. Covers face outward, away from the paper.
  const want = coord.layer === LAYER_COVER ? -1 : 1;
  pageNormalHint(coord.side, scratchN);
  if ((nx * scratchN.x + ny * scratchN.y + nz * scratchN.z) * want < 0) {
    nx = -nx;
    ny = -ny;
    nz = -nz;
  }

  out.x = nx;
  out.y = ny;
  out.z = nz;
}
