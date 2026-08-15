/**
 * The head, as an analytic displacement of the unit sphere.
 *
 * Split out of `AtomAssembly.tsx` for one reason: it is pure arithmetic with no
 * imports, so it can be evaluated outside a browser. A face is the one thing in
 * this scene that cannot be tuned by reading the code - it has to be looked at -
 * and this module is what lets an offline rasteriser look at exactly the
 * surface the GPU will draw, rather than at a copy of it that drifts.
 *
 * Everything is in head units: the crown sits at y = +0.96, the chin around
 * y = -0.75, and the head faces +Z. `HEAD_SCALE` converts to world units.
 *
 * Proportions follow the standard vertical canon, measured from the crown as a
 * fraction of crown-to-chin height (~1.72 here):
 *
 *     brow 0.38   eye line 0.47   nose base 0.65   mouth 0.76   chin 1.00
 *
 * They are not decoration. A face whose features are individually correct but
 * whose thirds are wrong does not read as a stylised face, it reads as a wrong
 * one, and every attempt to fix it by making the features stronger makes it
 * worse.
 */

export const HEAD_SCALE = 1.5;

/**
 * Which anatomical layers to build. Every flag is 1, and production never
 * touches them - the shipped head is always the full one.
 *
 * They exist so the head can be inspected in stages offline: the bare skull
 * with no face on it, then the orbits and eyes alone, then the nose, and so on.
 * If the skull alone does not read as a human head, no amount of feature work
 * on top of it will, and it is worth being able to prove which layer a problem
 * lives in rather than guessing from the finished render.
 */
export const STAGE = {
  eyes: 1,
  nose: 1,
  mouth: 1,
  cheeks: 1,
  hair: 1,
  /**
   * Subdermal implants. Off, and the only flag here that is not simply a
   * debugging aid.
   *
   * The chrome was built when the brief was Cyberpunk 2077; the brief is now a
   * realistic face, and the two do not both fit. The optical implant in
   * particular sat directly over one eye and replaced it with a glowing lens,
   * which is most of what made the eyes read as broken. It is kept rather than
   * deleted because it works and is a flag away from returning.
   */
  chrome: 0,
};

export type Vec3 = { x: number; y: number; z: number };

/** Shading masks that come back alongside the surface point. */
export type Surface = {
  /** Signed structural weight: >0 on ridges, <0 in hollows. Drives point size
   *  and a small contrast lift, not the shading - the normals do that. */
  feature: number;
  /** Exposed eye: 0 where the lids cover the globe, 1 across everything the
   *  aperture leaves open. A presence mask and nothing else.
   *
   *  It used to carry the radial position inside the aperture as well, packed
   *  into the same number - 0.5 for sclera rising to 1 at the pupil - so that
   *  one channel could drive all three regions. That is why the eyes never
   *  looked like eyes. The bands had to be recovered in the shader by
   *  thresholding a value that also encoded *whether there was an eye there*,
   *  so the lid margin, the limbus and the pupil edge were all the same kind of
   *  gradient, and there was no way to draw a dark ring at the edge of the iris
   *  without also darkening the lid. See `iris`. */
  eye: number;
  /** Position within the iris, in units of its radius: the origin is the centre
   *  of the pupil, length 1 is exactly the limbus, and the sclera runs out past
   *  it. Meaningless where `eye` is 0.
   *
   *  Separating this from `eye` is what lets the shader place hard, correctly
   *  ordered bands - pupil, iris, limbal ring, sclera - at exact radii instead
   *  of guessing at thresholds on a value that also encoded whether there was
   *  an eye there at all. The limbal ring especially: a real iris is bounded by
   *  a distinctly darker annulus, and it is the detail that most reads as a
   *  living eye rather than a painted disc.
   *
   *  Two components rather than a radius because the catchlight needs an angle
   *  as well - and it has to be the *same* angle in both eyes, so `eyeU` is
   *  measured toward +x in world space rather than outward from each eye. Two
   *  catchlights that disagree read as wrong immediately, in a way none of this
   *  face's other asymmetries do. */
  eyeU: number;
  eyeV: number;
  /** Hair: eyebrows and lash lines. Drives a dark matte material rather than
   *  displacement, because at this point spacing individual hairs are far below
   *  what can be resolved - what reads is the mass and its edge. */
  hair: number;
  /** How deep in a crease this point sits. Used as an ambient-occlusion proxy,
   *  which is what stops the lip line and the nostrils being filled in by the
   *  fill light and vanishing. */
  crease: number;
  /** Chrome: 0 is skin, 1 is implant. Drives the material rather than the
   *  displacement - subdermal plate sits nearly flush with the face, so what
   *  makes it read is that it is metal, not that it sticks out. */
  tech: number;
};

const clamp01 = (v: number): number => (v < 0 ? 0 : v > 1 ? 1 : v);
const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;

/** Unnormalised gaussian falloff - 1 at the centre of a feature, ~0 past `r`. */
function gauss(distance: number, r: number): number {
  return Math.exp(-(distance * distance) / (2 * r * r));
}

/** Smoothstep over 0..1, with zero derivative at both ends.
 *
 *  Every gate below goes through this rather than a bare clamp. A clamped
 *  linear ramp is continuous in position but not in slope, and the normals here
 *  are finite-differenced from position - so a kink that is invisible in the
 *  geometry shows up as a hard shading seam across the head. */
function gate(t: number): number {
  const u = clamp01(t);
  return u * u * (3 - 2 * u);
}

// --- Landmarks ---------------------------------------------------------------
// Named rather than inlined because half of them are referenced by two or three
// features that have to agree: the ala sits on the nose base, the nostril sits
// under the ala, the philtrum runs from the nose base to the bow of the lip. A
// nose moved by editing one number and not the others comes apart.

/** The cheekbone line - the widest point of the head, and the axis the whole
 *  diamond silhouette is built around. */
const CHEEK_Y = 0.02;

const EYE_Y = 0.15;
/** Half the interpupillary distance. Against a half-width of ~0.62 at eye level
 *  the canon is "face is five eyes wide", putting the centres one eye-width off
 *  the midline; this sits a shade outside that, because wide-set eyes are half
 *  of what the reference reads as. Set too narrow and the features cluster in a
 *  column down the middle, which does not read as small features - it reads as
 *  a face with too much cheek either side of them. */
const EYE_X = 0.252;
/** Raised. A high brow sitting well clear of the lid is one of the two or three
 *  things that carry this face. */
const BROW_Y = 0.325;
/** Slightly up-tilted, and shorter than the male nose it replaces. */
const NOSE_TIP_Y = -0.115;
const NOSE_BASE_Y = -0.172;
// Both raised. The canon puts brow-to-nose-base and nose-base-to-chin at the
// same height; this face had the lower third running about 20% longer than the
// middle one, which is exactly the elongation that reads as a mask rather than
// a young man - the features sit in the top half and a long blank plate of jaw
// hangs underneath them.
const MOUTH_Y = -0.335;
const CHIN_Y = -0.545;

/**
 * Surface point for the unit direction `dir`.
 *
 * Stage one is the skull: an ellipsoid, flattened at the crown, pinched at the
 * temples, tapered along the mandible, shallower across the face than around
 * the back, and drawn in to a neck stub underneath.
 *
 * Stage two is the anatomy, as a sum of anisotropic gaussians displaced along
 * the radial normal. The sockets and the mouth line are worth more than
 * everything else combined: a viewer resolves a face by its holes, and here
 * they are real geometry that turns away from the key light rather than
 * painted-on darkness.
 */
export function headSurface(dir: Vec3, out: Vec3, surf: Surface): void {
  const dx = dir.x;
  const dy = dir.y;
  const dz = dir.z;

  // --- Skull ---------------------------------------------------------------
  // The vertical map is blended toward a sine so the crown flattens into a dome
  // instead of closing to the point an ellipsoid gives, and is shorter below
  // the equator than above it: a plain ellipsoid puts a quarter of the head's
  // height below the chin, which reads as a long blank jaw no amount of feature
  // work recovers from.
  const yShape = lerp(dy, Math.sin(dy * Math.PI * 0.5), 0.55);
  // Shorter below the equator than above, and shorter than it was: the head
  // ends sooner under the jaw, which compacts the lower third without moving
  // the cranium and takes the width-to-height ratio back toward a young adult's.
  let y = yShape * lerp(0.74, 0.96, gate((dy + 0.45) / 0.9));
  // Width and depth against height. A head is markedly deeper than it is wide -
  // roughly 195mm front-to-back against 150mm across - and at 0.68 depth to
  // 0.60 width this one was nearly circular in plan, which is most of why the
  // side view read as a ball.
  let x = dx * 0.6;
  let z = dz * 0.71;

  // Break the mirror.
  //
  // Every feature below is placed against |x|, which makes both halves of the
  // face identical to the last decimal - and a face with no asymmetry at all is
  // one of the strongest tells that something is a mannequin rather than a
  // person. Two slow sines of height shift the centre line by a millimetre or
  // so, varying as you go down, so the halves disagree slightly the way a real
  // face does. Smooth by construction, because the normals are finite
  // differences of this surface and a kink here becomes a shading seam.
  x += Math.sin(y * 2.3 + 0.9) * 0.009 + Math.sin(y * 4.3 - 0.5) * 0.004;

  // A last touch of taper right at the crown.
  if (y > 0.45) {
    const t = (y - 0.45) / 0.51;
    const k = 1 - t * t * 0.06;
    x *= k;
    z *= k;
  }

  // The braincase.
  //
  // An ellipsoid narrows steadily above its equator, which leaves the skull a
  // straight-sided column much narrower than the cheekbones - a head that reads
  // as small-skulled however good the face on the front of it is. So the width
  // is put back as a swell above the brow.
  //
  // Broad and shallow, though. A tight swell restores the width but does it as
  // a ball: the cranium reads as a sphere with a face applied to the front,
  // which is the "digital skull" look. Spread over twice the height at half the
  // amplitude the same width arrives as part of a continuous curve from crown
  // to jaw, and the skull becomes a human oval - taller than it is wide, and
  // anatomically joined to the face rather than sitting on top of it.
  const braincase = gauss(y - 0.66, 0.32);
  x *= 1 + 0.085 * braincase;
  z *= 1 + 0.05 * braincase;

  // --- The oval -----------------------------------------------------------
  // One continuous curve from crown to chin, widest at the cheekbone and
  // narrowing gently in both directions, with no vertex anywhere on it.
  //
  // The temptation with a face shape is to build it out of landmarks - a corner
  // here, a waist there - but a stack of tight gaussians reads as exactly that:
  // separate geometric sections butted together, a forehead band over a cheek
  // band over a jaw band. Every term here is therefore deliberately wider than
  // the feature it is named after, so they overlap into one silhouette.

  // Temples taper gently in toward the cheekbones. A sixth of what the diamond
  // used, and spread wider, so it is a soft narrowing rather than a pinch.
  // Barely a pinch. A heart-shaped face is wide across the temples and brow -
  // narrowing them is what turned the last head male - so the taper that makes
  // the shape happens below the cheekbone instead, in the mandible.
  x *= 1 - 0.035 * gauss(y - 0.34, 0.28);
  // The cheekbone carries a little extra width, as the top of a long curve.
  x *= 1 + 0.025 * gauss(y - CHEEK_Y, 0.3);
  // The mandible runs in from under the cheekbone to the chin. Gentler than the
  // diamond's, and starting lower, so the lower third is clearly narrower than
  // the mid-face without the jaw coming to a point.
  // Starting just below the cheekbone rather than well under it: left later the
  // width holds within a few percent of its maximum from the cheek all the way
  // down to the jaw angle, which is a full, soft mid-face - and a young man's
  // is not full, it begins narrowing more or less as soon as the cheekbone has
  // passed.
  // A harder run in than the male jaw, starting higher. The wide brow above and
  // this taper below are between them the heart shape: the width is lost in the
  // lower third rather than the upper one.
  // Eased back. Pushing the taper to 0.52 and starting it right under the
  // cheekbone made the heart shape at the cost of the jaw: the lower face came
  // to a wedge, which reads as a caricature of the shape rather than the shape.
  // The width still leaves in the lower third, just less of it.
  const mandible = gate((CHEEK_Y - 0.13 - y) / 0.58);
  x *= 1 - mandible * 0.42;
  z *= 1 - mandible * 0.2;
  // A face is a much flatter plane than the back of the skull, and the occiput
  // carries further back than the forehead comes forward. Blended rather than
  // branched on the sign of z: a step here is a shading seam straight over the
  // crown and down past both ears.
  z *= lerp(1.06, 0.9, gate((dz + 0.35) / 0.7));
  // The occiput: the bulge low at the back of the cranium. Weighted to the back
  // by a tanh of the incoming direction, which is smooth through the sides, and
  // to the middle of the skull's height, so the nape still tucks in underneath
  // it. Without this the profile is a circle with a face applied to one edge -
  // the single clearest tell of a procedural head.
  z *= 1 + 0.1 * (0.5 - 0.5 * Math.tanh(dz * 2.5)) * gauss(y - 0.1, 0.42);
  // The forehead slopes back above the brow.
  z *= 1 - gate((y - 0.38) / 0.55) * 0.24 * gate((z + 0.1) / 0.4);

  // Neck. Short on purpose - enough that the jaw has something to end against,
  // not so much that the head reads as mounted on a post. Radius is clamped
  // rather than projected so the degenerate direction at the pole, where x and
  // z are both ~0 and the projection is undefined, stays where it is.
  const neck = gate((-0.63 - y) / 0.18);
  if (neck > 0) {
    const cz = z + 0.1;
    const r = Math.hypot(x, cz);
    if (r > 1e-5) {
      // A soft saturation, not `Math.min`. Clamping the radius puts a kink in
      // the surface exactly where the clamp engages, and it runs right around
      // the underside of the jaw - a hard faceted edge that the finished shaded
      // renders hid but the plain-clay base geometry showed immediately.
      // `tanh` returns r for small r and eases into the limit, so the jaw
      // rounds under instead of being cut off.
      const target = 0.22 * Math.tanh(r / 0.22);
      x = lerp(x, (x / r) * target, neck);
      z = lerp(z, (cz / r) * target - 0.1, neck);
    }
  }

  // --- Anatomy -------------------------------------------------------------
  // Only the front of the head carries features; the back stays a plain shell.
  const front = gate((z + 0.06) / 0.34);
  const ax = Math.abs(x);

  // Frontal eminences - the two soft bulges that keep a forehead from being a
  // section of sphere - and the hollow of the temple beside them.
  const forehead = gauss(Math.hypot((ax - 0.15) / 1.1, (y - 0.52) / 1.2), 0.15) * front;
  const temple = gauss(Math.hypot((ax - 0.44) / 0.95, (y - 0.31) / 1.3), 0.11) * front;

  // Brow ridge: an arch, wide in x and tight in y, with a dip at the glabella
  // so the two brows read as two rather than as one bar across the face.
  // A high, strongly arched brow: the peak moves out toward the outer third and
  // the tail drops away, rather than the near-flat bar a male brow ridge makes.
  const browY = BROW_Y + 0.36 * ax - 1.15 * ax * ax;
  const brow =
    gauss(ax - 0.21, 0.15) *
    gauss(y - browY, 0.042) *
    front *
    (1 - 0.45 * gauss(ax, 0.06));

  // --- Eye -----------------------------------------------------------------
  // Eye-local coordinates, so the aperture, the lids and the socket are all
  // placed against the same origin.
  const ex = (ax - EYE_X) / 1.35;
  // One eye sits a hair higher than the other. `tanh` rather than a sign test:
  // it reaches full effect by the time it gets anywhere near an eye but passes
  // smoothly through zero at the centre line, so the nose bridge between them
  // is not torn by a step.
  const ey = y - EYE_Y - 0.002 * Math.tanh(x * 10);

  // Orbital socket: recessed, wider than it is tall, and offset a little up so
  // the shadow sits under the brow rather than on the cheek.
  // Wider and shallower than it was. The socket wall meeting the underside of
  // the brow ridge is the fastest normal transition anywhere on the head, and
  // it is where the last of the stippling lived: gentler walls resolve at this
  // point spacing, a steep one never will.
  // Asymmetric, and that is the whole point. A symmetric one is a crater: it
  // cuts as deeply into the cheek below the eye as into the brow above it, and
  // the result is a dark ring right around the orbit that reads as a bruise, or
  // as a skull. Anatomically the recess is above and behind the eye, under the
  // brow, and below it the soft tissue of the lower lid comes back out almost
  // flush with the cheek.
  //
  // Blended through `gate` rather than branched on the sign of the offset - a
  // branch is continuous in value but not in slope, and these normals are
  // finite differences, so the kink would draw a hard line across both eyes.
  const socketY = ey - 0.015;
  const socketSpread = lerp(0.5, 0.92, gate((socketY + 0.055) / 0.11));
  const socket = gauss(Math.hypot(ex / 1.15, socketY / socketSpread), 0.108) * front;

  // The globe. A smooth dome filling the whole orbit, and *only* geometry - it
  // is never drawn. What the eye looks like is the aperture below.
  //
  // Keeping those two apart is the point. Previously one paraboloid was both
  // the shape of the eyeball and the mask that coloured it, so the entire dome
  // came out white: a glowing sphere sitting in a hole, with lids that could
  // only be gaussian ridges laid over the top of it. Here the globe is a
  // continuous surface under the lids, and the lids are simply the part of it
  // the aperture does not expose.
  const globeR = Math.hypot(ex / 1.1, ey / 0.92) / 0.128;
  const globe = globeR < 1 ? 1 - globeR * globeR : 0;

  // The lid margins - the two curves where upper and lower lid meet. Both bow,
  // and they cross at the corners, so what is exposed is an almond that closes
  // to a point at each end rather than a circle. Solved so they meet at
  // ex = +-0.092, which is one eye-width across: the same horizontal module the
  // nose and mouth are built from.
  // Bigger, and taller relative to their width. Solved so the margins now meet
  // at ex = +-0.105 instead of +-0.092, with a 0.114 opening instead of 0.09.
  // Large eyes are the single most identifying thing here, and they have to be
  // large in *both* axes: widened alone they read as a squint, and a face reads
  // eye size from the height of the opening more than from its length.
  const lidTop = 0.062 - 5.62 * ex * ex;
  const lidBot = -0.052 + 4.72 * ex * ex;
  const aperture =
    gate((ey - lidBot) / 0.022) * gate((lidTop - ey) / 0.022) * front;

  // Lid tissue: the globe, minus what the aperture shows. This is what makes
  // the lids wrap - they are the same surface as the eyeball underneath, so
  // there is no seam between them, and the upper lid genuinely covers the top
  // of the globe rather than being a ridge parked above it.
  const lids = globe * (1 - aperture);
  // The fold above the upper lid.
  const lidCrease = gauss(ey - 0.098, 0.026) * gauss(ex, 0.08) * front;

  // The lash lines. Not hairs - at this spacing a hair is far below one point -
  // but the dark margin the lashes make where they leave the lid, which is what
  // is actually visible at any distance and is the difference between an eye
  // and a hole with a white in it.
  //
  // The upper is much the heavier of the two, and both are cut off outside the
  // opening so they end at the corners with it rather than running on across
  // the socket. Placed on the same `lidTop`/`lidBot` curves as the aperture, so
  // they track the margins exactly however those are retuned.
  //
  // Wider than a lash line really is, deliberately. The margin sits exactly
  // where the lid crease and the socket wall are both at their steepest, so a
  // gaussian tight enough to be anatomically right is resolved by only one or
  // two points across - and a one-point-wide dark feature laid over the two
  // steepest gradients on the head does not render as a line, it renders as
  // scattered black dots along one.
  const lidSpan = 1 - gate((Math.abs(ex) - 0.075) / 0.05);
  const lashUpper = gauss(ey - lidTop, 0.017) * lidSpan * front;
  const lashLower = gauss(ey - lidBot, 0.012) * lidSpan * front;

  // The caruncle: the pink wedge at the inner corner. Small, and worth having
  // because the inner corner is otherwise where the aperture closes to a
  // geometric point - which is the one part of the eye that looks obviously
  // constructed.
  // Negative `ex` is toward the midline, so this sits at the inner corner of
  // both eyes without needing a side test.
  const caruncle = gauss(Math.hypot((ex + 0.1) / 0.9, ey / 1.1), 0.024) * front;

  // --- Eyebrow --------------------------------------------------------------
  // The single largest thing missing from this face, and it is not close.
  //
  // A head with correct proportions, a good nose and no brows does not read as
  // a person with thin eyebrows - it reads as a mannequin, because brows are
  // most of the contrast in the upper face and all of its expression. Every
  // attempt to compensate by deepening the socket or strengthening the brow
  // ridge made it worse, for the same reason strengthening any feature on a
  // face missing a different one always does.
  //
  // Built as a mass sitting on the ridge, not as hairs. It follows the same
  // arch the ridge does, offset up onto it, so brow and bone agree; a brow
  // drawn on its own curve slides off the ridge in three-quarter view.
  const browHairY = browY + 0.052;
  // Head, body, tail. The head is the blunt inner end, the body carries the
  // arch, and the tail thins away toward the temple - so the amplitude is
  // shaped along the brow rather than being a bar of constant weight, which is
  // what a single gaussian in `ax` would give.
  const browRun = gate((ax - 0.055) / 0.075) * (1 - gate((ax - 0.285) / 0.135));
  // Thinner above than below: the underside of a brow is a hard line against
  // the lid, the top edge is soft where it feathers into the forehead.
  const browAbove = gate((browHairY + 0.02 - y) / 0.035);
  const brows =
    browRun * browAbove * gauss(y - browHairY, 0.028) * front * (1 - 0.35 * gate((ax - 0.2) / 0.1));

  // --- Nose ----------------------------------------------------------------
  // Root, ridge, tip ball, alae, and the nostrils cut back in underneath.
  const root = gauss(x, 0.05) * gauss(y - 0.19, 0.05) * front;
  // A narrow bridge. Most of what makes a nose read as small is its width
  // across the bone, not how far it projects.
  const dorsum = gauss(x, 0.029) * gauss(y - (NOSE_TIP_Y + 0.16), 0.115) * front;
  // The sides of the nose. A ridge with no groove either side of it has no
  // width, and a nose with no width is a bump on the middle of the face.
  const noseSide =
    gauss(ax - 0.062, 0.023) * gauss(y - (NOSE_TIP_Y + 0.13), 0.1) * front;
  const tip = gauss(Math.hypot(x / 1.1, (y - NOSE_TIP_Y) / 0.85), 0.042) * front;
  // The alae sit one eye-width apart, like the rest of the face's horizontals.
  const ala =
    gauss(Math.hypot((ax - 0.086) / 1.05, (y - NOSE_BASE_Y + 0.01) / 0.9), 0.033) *
    front;
  const nostril =
    gauss(Math.hypot((ax - 0.055) / 1.2, (y - NOSE_BASE_Y + 0.022) / 0.62), 0.028) *
    front;

  // --- Mouth ---------------------------------------------------------------
  // The muzzle carries the whole region forward off the jaw; the lips sit on
  // it, split by a crease narrow enough to stay a line at this point density.
  const muzzle = gauss(Math.hypot(x / 1.4, (y - MOUTH_Y) / 1.1), 0.15) * front;
  // The mouth line drops at the corners, which is most of what stops a mouth
  // reading as a slot cut in the face.
  const mouthY = MOUTH_Y - 0.55 * x * x;
  // A mouth about as wide as the gap between the pupils, which is where a real
  // one sits. Narrower than that and the lower face reads as blank either side.
  const lipUpper =
    gauss(Math.hypot(x / 1.9, (y - (mouthY + 0.05)) / 0.72), 0.046) * front;
  const lipLower =
    gauss(Math.hypot(x / 1.8, (y - (mouthY - 0.058)) / 0.78), 0.049) * front;
  // The vermilion border: the raised rim where lip meets skin, and the reason
  // a mouth has an edge you can see rather than fading into the muzzle. Two
  // thin ridges, above the upper lip and below the lower, each following the
  // same dropped corner curve the lips do.
  //
  // Without them the lips are two soft mounds that blend into the face at every
  // boundary, which under a low-contrast key is indistinguishable from no lips
  // at all - which is exactly what the render showed.
  const vermilionTop =
    gauss(y - (mouthY + 0.088), 0.013) * gauss(x, 0.115) * front;
  const vermilionBot =
    gauss(y - (mouthY - 0.108), 0.014) * gauss(x, 0.1) * front;
  // The cupid's bow: the double peak of the upper lip, either side of the
  // philtrum. One of the few details that is unmistakably a mouth, and one that
  // has to stay very small - it is a *pair* of convex bumps, and a pair of
  // bright symmetric specks on the upper lip reads as two front teeth showing.
  // The particle pass finds them first, since it bends each sprite's normal
  // hard and then sums additively.
  const bow = gauss(Math.hypot((ax - 0.042) / 1.0, (y - (mouthY + 0.072)) / 0.9), 0.024) * front;
  // Widened from 0.011. At that sigma the lip line was a near-vertical wall
  // 0.026 deep, which is a slot cut into the face rather than the seam where
  // two lips meet - and the steepest gradient anywhere on the head.
  const mouthLine = gauss(y - mouthY, 0.016) * gauss(x, 0.135) * front;
  const philtrum = gauss(x, 0.022) * gauss(y - (NOSE_BASE_Y - 0.07), 0.032) * front;
  // The little pits at the corners of the mouth.
  const corner =
    gauss(Math.hypot((ax - 0.2) / 0.9, (y - mouthY) / 1.0), 0.03) * front;

  // --- Cheek, chin, jaw ----------------------------------------------------
  // The zygomatic arch. Broad and low-amplitude: a cheekbone that reads as a
  // discrete lump is worse than none, and this one has to run smoothly into the
  // nose on one side and the jaw on the other.
  // Tighter and stronger than the soft youthful version: the look wants bone
  // you can see, so the zygomatic reads as an edge catching the rim light
  // rather than as general fullness.
  const cheek =
    gauss(Math.hypot((ax - 0.355) / 1.25, (y - CHEEK_Y) / 1.0), 0.1) * front;
  // The hollow under it. On a diamond this earns more depth than it would
  // otherwise: it is the shadow that makes the cheekbone above it read as the
  // corner of the silhouette rather than as general width.
  const hollow =
    gauss(Math.hypot((ax - 0.315) / 1.05, (y + 0.25) / 1.1), 0.08) * front;
  // The apple of the cheek: soft tissue sitting under the outer half of the
  // eye, forward of the bone. It is what separates a young face from a lean
  // one, and its absence is why the previous head needed hard cheekbones to
  // have any cheek structure at all.
  const apple =
    gauss(Math.hypot((ax - 0.27) / 1.25, (y + 0.06) / 0.95), 0.115) * front;
  // Nasolabial fold, running from the ala down and out to the mouth corner.
  const fold =
    gauss(Math.hypot((ax - 0.15) / 0.85, (y + 0.29) / 1.3), 0.034) * front;

  // The chin: moderately narrow and softly rounded. Wider and lower than the
  // diamond's, which came to a point - the lower third should read as narrower
  // than the mid-face because the jaw tapers into it, not because the chin
  // itself is a wedge.
  // The point of the heart, but a soft one: broad enough to carry the mouth
  // above it, and rounded rather than wedged.
  const chin = gauss(Math.hypot(x / 1.75, (y - CHIN_Y) / 1.0), 0.1) * front;
  const sulcus = gauss(y - (CHIN_Y + 0.16), 0.024) * gauss(x, 0.095) * front;
  // Gonion: the corner of the jaw. Small and tucked well in - a diamond has a
  // jaw that runs straight from cheekbone to chin, so a strong angle here is
  // the one thing that would turn it back into a square.
  const gonion =
    gauss(Math.hypot((ax - 0.26) / 1.0, (y + 0.34) / 1.1), 0.07) *
    gate((z + 0.26) / 0.4);

  // --- Chrome --------------------------------------------------------------
  // A subdermal plate over one temple and cheekbone, two ports along the jaw
  // under it, and an optical implant in the eye on that side.
  //
  // Placed against `x` rather than `ax`, so it exists on one side of the face
  // only. That asymmetry is the point: a matched pair either side reads as a
  // mask or a pair of headphones, where one side reads as something installed
  // in a person. The face's own left-right variation is measured in
  // millimetres; this is the one deliberate exception to it.
  //
  // The displacement is deliberately tiny. A plate sits nearly flush - what
  // makes it read is that it is metal under a neon rim, not that it protrudes,
  // and a hard raised edge here would only reintroduce the steep-gradient
  // stippling that the rest of this file spends its time avoiding.
  const plateU = Math.hypot((x - 0.4) / 1.45, (y - 0.17) / 0.62);
  const plate = 1 - gate((plateU - 0.085) / 0.045);
  const portA = gauss(Math.hypot((x - 0.35) / 1.0, (y + 0.06) / 1.0), 0.026);
  const portB = gauss(Math.hypot((x - 0.305) / 1.0, (y + 0.15) / 1.0), 0.022);
  // The optic covers the eye on the chrome side; the shader picks it out by
  // looking for tech and exposed eye at the same point.
  const optic =
    gauss(Math.hypot((x - EYE_X) / 1.3, (y - EYE_Y) / 0.95), 0.075) *
    gate((x - 0.08) / 0.08);

  // Ears: narrow in x, tall in y, set back off the cheek. They span brow to
  // nose base, which is where a real one sits and is easy to get wrong.
  const earR = Math.hypot((ax - 0.55) / 0.44, (y - 0.055) / 1.6, (z + 0.12) / 0.7);
  const ear = gauss(earR, 0.1);
  const concha = gauss(earR, 0.04);

  // Two displacement directions, and the difference between them matters more
  // than any single amplitude here.
  //
  // Skull-scale masses grow along the radius, which is correct: an ear or a
  // brow ridge is the skull being thicker in the direction it already faces.
  //
  // Facial features cannot use the radius. Low on the face the radius points
  // almost straight *down* - so a chin displaced along it grows a longer jaw
  // rather than a projecting chin, a mouth slides down instead of forward, and
  // in profile the whole lower face falls away behind the nose. Biasing their
  // direction toward the way the face is looking is what gives the profile a
  // chin, a mouth that sits on a muzzle, and a nose with a bridge under it.
  const skull =
    forehead * 0.01 -
    temple * 0.022 +
    // A jaw angle you can find. Doubled - the oval face wanted this almost
    // absent, but a visible mandible corner is half of what makes a male head
    // read as hard rather than soft.
    gonion * 0.011 +
    ear * 0.034 -
    concha * 0.022;

  // Grouped by region, and each group scaled by its stage flag. The flags are
  // all 1 in production - see STAGE - so this costs nothing and reads the same;
  // what it buys is the ability to render the skull with no face on it, then
  // the eyes alone, and check each stage is right before the next is added.
  const eyes =
    // A brow a man has, not a brow ridge. At 0.05 it was the second largest
    // positive displacement on the face after the nose tip, which is a
    // Neanderthal shelf rather than a young adult's supraorbital line.
    // Softer again. The brow ridge meeting the socket wall is the steepest
    // normal change on the head, and it is where both the last of the stipple
    // and the heavy dark band above the eyes were coming from - not from the
    // shading, but from a gradient too abrupt for the point spacing to resolve.
    brow * 0.016 -
    socket * 0.034 +
    // The globe sits inside its socket rather than filling it: the socket takes
    // out more than the globe puts back, so the exposed eye ends up a little
    // under the surrounding skin. The lids then sit proud of the globe, which
    // is the relationship that reads as an eye set into a head.
    // Shallower than the socket that holds it, which is the relationship the
    // whole eye hangs on. Making the socket anisotropic - so it stopped ringing
    // the orbit like a bruise - also made it shallower, and at the old 0.05 the
    // globe then stood proud of the skin around it: a ball sitting on the face
    // rather than an eye set into it. The exposed cornea now finishes a hair
    // *under* the surrounding lid, with the lids themselves proud of both.
    globe * 0.036 +
    lids * 0.026 -
    lidCrease * 0.01 +
    // The lid margins stand barely proud. A lid does have a thickness, and at
    // 0.008 you could see it - but what you could see was a near-vertical wall
    // about one point wide, whose underside faces down and away from the key
    // while the point beside it faces the light. That is not a lid edge at this
    // sampling density, it is a row of black dots along one, and it was the
    // last of the stipple on the whole face.
    //
    // Same rule as the brow above it: hair and lid margins read by being dark
    // and matte, not by being raised.
    lashUpper * 0.0025 +
    lashLower * 0.002 +
    caruncle * 0.01;

  // Brow hair sits *on* the skin, so it displaces, but barely: what makes it
  // read is that it is dark and matte, not that it is raised. Raised far enough
  // to see is a ridge of clay, which is what the brow ridge already is.
  const hair = brows * 0.009 * STAGE.hair;

  const nose =
    -root * 0.014 +
    dorsum * 0.058 -
    // Barely a groove. These were cutting the nose away from the cheeks, which
    // is what made it read as a separate extrusion stuck on the front.
    noseSide * 0.016 +
    tip * 0.092 +
    ala * 0.044 -
    nostril * 0.036;

  const mouth =
    muzzle * 0.026 +
    lipUpper * 0.052 +
    lipLower * 0.064 +
    bow * 0.006 +
    vermilionTop * 0.009 +
    vermilionBot * 0.008 -
    mouthLine * 0.016 -
    philtrum * 0.014 -
    corner * 0.012;

  const cheeks =
    cheek * 0.03 +
    apple * 0.026 -
    // Back down to almost nothing. A hollow under the bone is what made the
    // last head read as lean and male; this one carries soft tissue there.
    hollow * 0.006 -
    fold * 0.009 +
    chin * 0.05 -
    sulcus * 0.02;

  // Chrome barely moves the surface: the plate is flush, the ports stand a
  // fraction proud of it.
  const chrome = (plate * 0.004 + portA * 0.012 + portB * 0.01) * STAGE.chrome;

  const face =
    eyes * STAGE.eyes +
    nose * STAGE.nose +
    mouth * STAGE.mouth +
    cheeks * STAGE.cheeks +
    hair +
    chrome;

  const length = Math.hypot(x, y, z) || 1;
  const rx = x / length;
  const ry = y / length;
  const rz = z / length;

  // The face direction: the radius rotated toward +Z. Normalised, so features
  // keep the depth they were given rather than being scaled by how far off the
  // centre line they sit.
  const FACE_BIAS = 0.5;
  let fx = rx * (1 - FACE_BIAS);
  let fy = ry * (1 - FACE_BIAS);
  let fz = rz * (1 - FACE_BIAS) + FACE_BIAS;
  const fl = Math.hypot(fx, fy, fz) || 1;
  fx /= fl;
  fy /= fl;
  fz /= fl;

  x += rx * skull + fx * face;
  y += ry * skull + fy * face;
  z += rz * skull + fz * face;

  out.x = x * HEAD_SCALE;
  out.y = y * HEAD_SCALE;
  out.z = z * HEAD_SCALE;

  surf.feature = Math.max(
    -1,
    Math.min(
      1,
      brow * 0.7 +
        dorsum * 0.6 +
        tip * 0.85 +
        ala * 0.45 +
        lipUpper * 0.75 +
        lipLower * 0.75 +
        vermilionTop * 0.5 +
        vermilionBot * 0.5 +
        bow * 0.18 +
        cheek * 0.4 +
        chin * 0.5 +
        gonion * 0.4 +
        lids * 0.35 +
        apple * 0.3 +
        ear * 0.4 +
        brows * 0.5 -
        socket * 1.3 -
        mouthLine * 1.3 -
        nostril * 1.2 -
        noseSide * 0.6 -
        philtrum * 0.5 -
        sulcus * 0.6 -
        lidCrease * 0.9 -
        concha * 0.8 -
        hollow * 0.4 -
        fold * 0.4 -
        corner * 0.5,
    ),
  );
  // What gets coloured as an eye: only what the lids leave open, never the
  // whole globe.
  surf.eye = aperture;
  // Iris frame, in units of the iris radius, so length 1 is exactly the limbus
  // wherever the shader looks. Circular in the *eye's* own frame rather than in
  // ex/ey, whose scales differ - an iris that comes out elliptical on screen is
  // one of those errors nobody can name and everybody sees.
  //
  // A large iris. A big opening with a small iris in it reads as startled
  // rather than large-eyed, and the ratio of iris to sclera is most of what an
  // eye is judged on. Sitting a touch high, because the upper lid covers the
  // top of a real iris and one fully clear of the lid is the doll's stare.
  //
  // `ex` is built from |x| and so points outward on each side; multiplying by
  // the sign of x turns it back into a world-space direction, which is what
  // keeps the catchlight on the same side of both eyes.
  const IRIS_R = 0.072;
  surf.eyeU = ((x < 0 ? -ex : ex) / 1.02 / IRIS_R) * 1.0;
  surf.eyeV = (ey - 0.004) / 0.98 / IRIS_R;
  surf.hair = clamp01(brows * 1.3 + lashUpper * 0.62 + lashLower * 0.26) * STAGE.hair;
  surf.tech =
    clamp01(plate * 0.9 + portA * 2.4 + portB * 2.4 + optic * 1.2) *
    front *
    STAGE.chrome;
  surf.crease = clamp01(
    // The lip line darkens, but it is a seam between two lips, not a slot. At
    // 1.2 it came out as a drawn black bar across the lower face.
    mouthLine * 0.85 +
      nostril * 1.1 +
      lidCrease * 1.1 +
      concha * 0.9 +
      sulcus * 0.7 +
      fold * 0.45 +
      corner * 0.6 +
      noseSide * 0.4 +
      hollow * 0.25 +
      // Well down from 0.5. The socket is the largest crease on the face, and
      // at full strength it darkens the whole orbit into a hollow ring - which
      // reads as an exaggerated socket, or as illness, rather than as an eye
      // set naturally into a young face.
      // Almost nothing. Any real weight here draws a dark ring right round the
      // orbit, which is the single thing that made the eyes read as balls
      // dropped into holes rather than as eyes in a face.
      socket * 0.08 +
      philtrum * 0.5 +
      // The shadow the upper lashes cast onto the eye directly under them. It
      // is a small thing and it does a lot: without it the sclera runs to the
      // lid margin at full brightness, and the top of the eye reads as cut out
      // rather than as shaded by something overhanging it.
      lashUpper * 0.2 +
      caruncle * 0.3,
  );
}

/**
 * Where the points go.
 *
 * A uniform Fibonacci sphere spends as many points on the back of the skull -
 * which is a plain curved shell - as on the eyes and mouth, and the features
 * end up sampled too coarsely to read while the occiput is over-resolved. So
 * the cloud is drawn from three overlapping distributions: the whole head, a
 * cap over the face, and a tight cap over the eye-nose-mouth triangle.
 *
 * The caps do not sample uniformly. A uniform cap ends at a hard edge, and even
 * with the exposure divided back out exactly - so that the *brightness* is
 * continuous across it - the change in point spacing is not, and the boundary
 * reads as the rim of a mask laid over the face. So each cap instead falls
 * linearly from a peak on its axis to exactly zero at its rim, which is what
 * `sqrt` in the sampler and the `1 - m / mMax` term in the weight are between
 * them doing. See `capRadius` for the derivation.
 *
 * The density that results is a known closed form, and `headSampleWeight`
 * divides it back out. Without that the face would simply be ten times brighter
 * than the skull, which is a worse problem than the one this solves.
 */
const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));

// Rebalanced toward the face. The back of the skull is a plain curved shell
// that reads correctly at almost any density, and it was taking 55% of the
// budget; the eyes, nose and mouth are what the resolution is *for*. Moving
// fifteen points in a hundred from the shell to the two face caps buys roughly
// twice the linear detail where it is looked at, and costs nothing anywhere,
// because the exposure correction takes the extra brightness back out.
const SHELL_FRACTION = 0.4;
const FACE_FRACTION = 0.34;

/** Both caps point at the face, tilted down off +Z: the eye-nose-mouth triangle
 *  sits below the head's equator, and a cap centred on +Z spends a third of its
 *  budget on forehead. */
const FACE_TILT = 0.0997; // atan(0.10)
const DETAIL_TILT = 0.1586; // atan(0.16)
const FACE_CAP_COS = Math.cos(1.15); // ~66 degrees
const DETAIL_CAP_COS = Math.cos(0.56); // ~32 degrees

const tierCounts = (count: number): [number, number, number] => {
  const shell = Math.round(count * SHELL_FRACTION);
  const face = Math.round(count * FACE_FRACTION);
  return [shell, face, count - shell - face];
};

/**
 * Angular radius of cap sample `u`, as `1 - cos(theta)`.
 *
 * Write the cap's solid angle as `2 * pi * m` with `m = 1 - cos(theta)`, so `m`
 * is linear in area and `mMax = 1 - cos(cap)`. Samples are evenly stepped in
 * `u`, so placing them at `m = mMax * (1 - sqrt(1 - u))` gives
 *
 *     density(m) = (n / (pi * mMax)) * (1 - m / mMax)
 *
 * - twice the uniform density on the axis, falling linearly to nothing at the
 * rim, and integrating back to exactly `n` points. Zero density at the rim is
 * the whole point: it is what lets a cap be dropped on top of the shell without
 * leaving a visible edge where it stops.
 */
function capRadius(u: number, mMax: number): number {
  return mMax * (1 - Math.sqrt(Math.max(0, 1 - u)));
}

/** Rotate about X so that +Z lands on the cap axis, which is `tilt` below it. */
function tiltZ(x: number, y: number, z: number, tilt: number, out: Vec3): void {
  const c = Math.cos(tilt);
  const s = Math.sin(tilt);
  out.x = x;
  out.y = y * c - z * s;
  out.z = y * s + z * c;
}

/** Direction of sample `i` of `count`, across all three tiers. */
export function headSampleDirection(i: number, count: number, out: Vec3): void {
  const [shell, face, detail] = tierCounts(count);

  if (i < shell) {
    // Fibonacci sphere: even angular coverage with no polar clustering.
    const y = 1 - ((i + 0.5) / shell) * 2;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = GOLDEN_ANGLE * i;
    out.x = Math.cos(theta) * r;
    out.y = y;
    out.z = Math.sin(theta) * r;
    return;
  }

  const inFace = i < shell + face;
  const j = inFace ? i - shell : i - shell - face;
  const n = inFace ? face : detail;
  const capCos = inFace ? FACE_CAP_COS : DETAIL_CAP_COS;

  const u = (j + 0.5) / n;
  const cosT = 1 - capRadius(u, 1 - capCos);
  const sinT = Math.sqrt(Math.max(0, 1 - cosT * cosT));
  const phi = GOLDEN_ANGLE * j;
  tiltZ(
    Math.cos(phi) * sinT,
    Math.sin(phi) * sinT,
    cosT,
    inFace ? FACE_TILT : DETAIL_TILT,
    out,
  );
}

/**
 * How much of a normal point's light this point should carry.
 *
 * Exactly `shellDensity / localDensity`, so points-per-steradian times
 * weight-per-point is constant over the whole head: the face gains resolution
 * without gaining exposure. Both terms are the closed form the sampler above
 * produces, not an approximation of it, which is what keeps the caps invisible.
 */
export function headSampleWeight(dir: Vec3, count: number): number {
  const [shell, face, detail] = tierCounts(count);
  const shellDensity = shell / (4 * Math.PI);

  const capDensity = (n: number, tilt: number, capCos: number): number => {
    const mMax = 1 - capCos;
    const m = 1 - (-dir.y * Math.sin(tilt) + dir.z * Math.cos(tilt));
    if (m >= mMax) return 0;
    return (n / (Math.PI * mMax)) * (1 - m / mMax);
  };

  const density =
    shellDensity +
    capDensity(face, FACE_TILT, FACE_CAP_COS) +
    capDensity(detail, DETAIL_TILT, DETAIL_CAP_COS);

  return shellDensity / density;
}

/**
 * How large a disc this point must draw to leave no holes, as a weight in the
 * same units as `headSampleWeight`.
 *
 * These are two different questions and they have different answers, which is
 * not obvious and cost a face covered in black pinholes to find out.
 *
 * `headSampleWeight` asks how much *light* a point carries, and the answer is
 * the reciprocal of the total local density - three tiers contributing density
 * each contribute brightness, and all of it has to come back out.
 *
 * Coverage asks how far it is to the nearest neighbour in the worst direction,
 * and there the tiers do not add up like that. Each tier is its own Fibonacci
 * spiral, and superposing two spirals of similar density does not give the neat
 * point pattern of one spiral at twice the density: the two are incommensurate,
 * so they interleave into close pairs separated by voids much larger than the
 * mean spacing suggests. The voids are governed by the *sparsest* lattice
 * present, not by the sum.
 *
 * So coverage is sized against the densest single tier rather than the total.
 * Where one tier dominates - the middle of the detail cap, or the back of the
 * skull - that is the total, and this returns what `headSampleWeight` does.
 * Where two are comparable, which is the mid-face, it returns up to twice as
 * much, and the discs grow by the root of that to span the gap. Measured worst
 * case before this was 1.45 disc radii across the forehead and brow; the
 * correction is a factor of sqrt(2), which covers it.
 */
export function headSampleCoverage(dir: Vec3, count: number): number {
  const [shell, face, detail] = tierCounts(count);
  const shellDensity = shell / (4 * Math.PI);

  const capDensity = (n: number, tilt: number, capCos: number): number => {
    const mMax = 1 - capCos;
    const m = 1 - (-dir.y * Math.sin(tilt) + dir.z * Math.cos(tilt));
    if (m >= mMax) return 0;
    return (n / (Math.PI * mMax)) * (1 - m / mMax);
  };

  const densest = Math.max(
    shellDensity,
    capDensity(face, FACE_TILT, FACE_CAP_COS),
    capDensity(detail, DETAIL_TILT, DETAIL_CAP_COS),
  );

  return shellDensity / densest;
}

/**
 * Mean angular distance to a neighbouring sample, for a point of this weight.
 *
 * Which is what the scatter that breaks up the lattice has to be measured in.
 * The scatter used to be a fixed fraction of a constant, so it was roughly a
 * third of a spacing on the shell and a much larger multiple of one on the face
 * caps, where the points sit ten times closer together. A third of a spacing is
 * not enough to destroy a lattice - the Fibonacci spiral's arms survive it and
 * show through the finished skin as the fine diagonal weave that reads as a
 * half-tone screen rather than as pores.
 *
 * `weight` is exactly `shellDensity / localDensity`, so local density is
 * `shell / (4 pi weight)` and the spacing is the square root of its reciprocal.
 */
export function headSampleSpacing(weight: number, count: number): number {
  const [shell] = tierCounts(count);
  return Math.sqrt((4 * Math.PI * weight) / shell);
}

/**
 * Surface normal at `dir`, by finite difference on the sphere.
 *
 * There is no closed form for the normal of the sum above, and there does not
 * need to be: two extra surface evaluations per particle costs tens of
 * milliseconds once, at build time, and it is the entire reason the head can be
 * lit at all.
 *
 * `eps` is the width of the difference, and it is a filter setting rather than
 * a precision one. A normal differenced over a distance much smaller than the
 * gap to the next point describes a patch of surface no point is responsible
 * for: neighbouring samples pick up genuinely different normals from the same
 * smooth wall, and the steepest walls on the head - the socket rim under the
 * brow, the side of the nose - come out stippled with dark pixels. That is
 * aliasing, and it does not improve with more resolution because the sampling
 * and the shading get finer together.
 *
 * So the caller passes roughly the local point spacing, and each point then
 * carries the average normal over about the patch it actually draws. The
 * default is the old fixed value, small enough to resolve the mouth line at
 * sigma 0.016 and large enough to stay out of float noise.
 */
const NORMAL_EPS = 0.004;

const probe: Vec3 = { x: 0, y: 0, z: 0 };
const probeA: Vec3 = { x: 0, y: 0, z: 0 };
const probeB: Vec3 = { x: 0, y: 0, z: 0 };
const probeSurf: Surface = {
  feature: 0,
  eye: 0,
  eyeU: 0,
  eyeV: 0,
  crease: 0,
  tech: 0,
  hair: 0,
};

export function headNormal(
  dir: Vec3,
  base: Vec3,
  out: Vec3,
  eps: number = NORMAL_EPS,
): void {
  // Any tangent pair will do; cross against the axis least parallel to `dir` so
  // the product never collapses.
  let t1x: number;
  let t1y: number;
  let t1z: number;
  if (Math.abs(dir.y) < 0.9) {
    // (0,1,0) x dir
    t1x = dir.z;
    t1y = 0;
    t1z = -dir.x;
  } else {
    // (1,0,0) x dir
    t1x = 0;
    t1y = -dir.z;
    t1z = dir.y;
  }
  let l = Math.hypot(t1x, t1y, t1z) || 1;
  t1x /= l;
  t1y /= l;
  t1z /= l;

  // dir x t1
  let t2x = dir.y * t1z - dir.z * t1y;
  let t2y = dir.z * t1x - dir.x * t1z;
  let t2z = dir.x * t1y - dir.y * t1x;
  l = Math.hypot(t2x, t2y, t2z) || 1;
  t2x /= l;
  t2y /= l;
  t2z /= l;

  sampleOffset(dir, t1x, t1y, t1z, eps, probeA);
  sampleOffset(dir, t2x, t2y, t2z, eps, probeB);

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
    const bl = Math.hypot(base.x, base.y, base.z) || 1;
    out.x = base.x / bl;
    out.y = base.y / bl;
    out.z = base.z / bl;
    return;
  }

  nx /= nl;
  ny /= nl;
  nz /= nl;
  // The tangent pair's handedness flips with `dir`, so fix the sign against the
  // outward direction rather than trusting the cross order.
  if (nx * base.x + ny * base.y + nz * base.z < 0) {
    nx = -nx;
    ny = -ny;
    nz = -nz;
  }
  out.x = nx;
  out.y = ny;
  out.z = nz;
}

function sampleOffset(
  dir: Vec3,
  tx: number,
  ty: number,
  tz: number,
  eps: number,
  out: Vec3,
): void {
  const px = dir.x + tx * eps;
  const py = dir.y + ty * eps;
  const pz = dir.z + tz * eps;
  const l = Math.hypot(px, py, pz) || 1;
  probe.x = px / l;
  probe.y = py / l;
  probe.z = pz / l;
  headSurface(probe, out, probeSurf);
}
