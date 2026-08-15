"use client";

import { useEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import {
  headNormal,
  headSampleCoverage,
  headSampleDirection,
  headSampleSpacing,
  headSampleWeight,
  headSurface,
  type Surface,
} from "./headGeometry";
import {
  INTRO,
  beat,
  easeInOutCubic,
  easeOutCubic,
  lerp,
  progress,
  smoothstep,
} from "./introTimeline";

/**
 * The landing intro: one atom becomes many, and the many resolve into a face.
 *
 * Three layers share a single timeline (see `introTimeline.ts`):
 *
 *   1. `ATOM_COUNT` Bohr-model atoms - plasma nucleus, containment lattice,
 *      three orbital tracks, one electron per track. Atom 0 is alone on screen
 *      for the first beat, then the rest divide out of it and travel to anchor
 *      points on the head.
 *   2. `PARTICLE_COUNT` points, each assigned to its nearest atom. They start
 *      collapsed inside their atom and bloom outward into their slot on the
 *      head, which is what actually draws the face.
 *   3. Nearest-neighbour links between landed points, faded in last.
 *
 * The face is not a bumpy sphere with a lighting-free glow. It is the analytic
 * head surface in `headGeometry.ts`, sampled with real normals and shaded by a
 * three-point studio rig with specular, fresnel rim, subsurface transmission
 * and a crease-driven occlusion term. That shading model is what separates a
 * sculpted head from a cloud of dots arranged in the shape of one.
 *
 * Everything in layers 1 and 3 is instanced or a single draw call, and layer 2
 * animates entirely in the vertex shader - the CPU writes ~100 instance
 * matrices and a handful of uniforms per frame, never a 26000-vertex buffer.
 */

// A face needs resolution: at 4k the features are only a few dozen points each
// and read as noise. This is still a single draw call with no per-frame CPU
// work, and the points are not spread evenly - `headSampleDirection` puts an
// order of magnitude more of them on the eyes, nose and mouth than on the back
// of the skull, and `headSampleWeight` takes the extra brightness back out.
//
// The ceiling here is not the GPU, which does not care, but the *build*: three
// evaluations of `headSurface` per point - one for the position and two for the
// finite-differenced normal - at around 4us each, on the main thread, before
// the hero can start. 52000 cost 210ms; this costs about 590ms, and much past
// it the stall becomes the thing people notice instead of the face.
//
// So the rest of the detail was bought rather than paid for: `SHELL_FRACTION`
// moved fifteen points in a hundred off the back of the skull and onto the two
// face caps, which raises density where it is looked at without raising the
// count. Face-region spacing ends up roughly half what it was.
const PARTICLE_COUNT = 132000;

/** Diameter of a flesh disc at shell density, before the per-point sqrt(weight)
 *  correction, in the same arbitrary units as the particle sizes.
 *
 *  Derived from the actual sample spacing rather than from the total count,
 *  which is what it used to scale by. Those are not the same thing, and the
 *  difference is a bug that has already happened once: spacing depends on the
 *  *shell* count, so moving points off the shell and onto the face caps made
 *  the discs 17% too small for the surface they had to cover, and the face came
 *  out peppered with black pinholes where they no longer met.
 *
 *  The constant is what the old hand-tuned figure worked out to when expressed
 *  this way, so this reproduces the known-good overlap of ~1.97 disc diameters
 *  per spacing at any count and any tier split. Below about 1.6 the surface
 *  opens up; the margin is there because three superimposed Fibonacci spirals
 *  plus scatter are lumpier than a uniform distribution of the same density. */
const FLESH_DISC = 249.6 * headSampleSpacing(1, PARTICLE_COUNT);

/**
 * Converts the point sizes below into world units.
 *
 * They are all written in a unit where 1.0 was one device pixel on the viewport
 * this scene was first tuned against. That was the bug: `gl_PointSize` is in
 * device pixels, so sizing a point by the device-pixel-ratio alone leaves it
 * fixed while the *head* grows with the drawing buffer. On a large or
 * low-DPR display the projected head gets bigger, the discs do not, they stop
 * overlapping, and the surface visibly comes apart into separate dots - which
 * looks like broken, detached geometry and is really just under-sized sprites.
 *
 * Multiplying by the projection scale instead ties the discs to the geometry:
 * a point covers the same patch of face at every viewport size and pixel ratio.
 */
const POINT_UNIT = 1 / 107.8;
const ATOM_COUNT = 26;
const RING_COUNT = 3;
const LINK_COUNT = 1500;
/** Longest link the nearest-neighbour sampler will accept, squared. Scaled off
 *  the point count for the same reason `FLESH_DISC` is: spacing goes as
 *  1/sqrt(count), so a constant tuned at one count means something else at
 *  another. 0.06 was the figure at 52000. */
const LINK_MAX_DIST_SQ = 0.06 * (52000 / PARTICLE_COUNT);
const DUST_COUNT = 900;

/** World radius of a ring on an atom drawn at scale 1. */
const RING_RADIUS = 1;
/** Nucleus, containment cage, and electron radii as a fraction of the ring. */
const NUCLEUS_RATIO = 0.15;
const CAGE_RATIO = 0.27;
const ELECTRON_RATIO = 0.055;

/** Angular speed of the electron on ring `r`.
 *
 *  Shared rather than inlined because two places need the identical number: the
 *  CPU that positions the electron, and the ring shader that draws the comet
 *  trail behind it. Drift between them puts the bright arc somewhere the
 *  electron is not, which is the one artefact that gives the whole effect away.
 */
function electronSpeed(ringIndex: number): number {
  return 1.1 + ringIndex * 0.42;
}

/** Scale of the hero atom during its solo beat, and of every atom once landed.
 *  At 1.0 the rings run past the edge of a 16:10 viewport. */
const HERO_SCALE = 0.82;
const SPAWN_SCALE = 0.6;
const LANDED_SCALE = 0.15;

/** Exported so the Canvas can be born at the right distance - starting at the
 *  default and correcting on frame one shows up as a visible snap. */
export const CAMERA_NEAR_Z = 2.7;
const CAMERA_FAR_Z = 4.9;

/**
 * The materialisation front.
 *
 * A band that sweeps down the head and back up again. Everything the front has
 * passed on its way *down* is flesh - a solid, opaque, warm-skinned face -
 * and everything it has passed on its way back *up* has dissolved to glowing
 * particles again. So the rule is the same in both directions and needs no
 * state: above the line is flesh, below it is atoms, and the line moves.
 *
 * A cosine anchored to the end of the assembly, not a sine anchored to t = 0.
 * That matters more than it looks: it puts the front exactly above the crown at
 * the instant the effect switches on, so the sweep starts the moment the head
 * has finished arriving and runs straight down it. Anchored to t = 0 the phase
 * at switch-on is an accident of how long the intro happens to be, and this one
 * landed such that a first-time visitor waited nine seconds to see a face.
 *
 * With these numbers the front crosses the head in about 2.9s, holds each end
 * for a couple of seconds with the head fully one thing or fully the other, and
 * comes round every 10.5s.
 *
 * Every shader that has to agree about which half is which - both particle
 * passes, the links, and the atom nuclei - reads this one function rather than
 * recomputing the curve, because a front in two places at once is exactly the
 * kind of artefact that gives the whole effect away.
 */
const SCAN_RATE = 0.6;
const SCAN_SPAN = 1.7;
/** The sweep starts just after the particles finish landing. */
const SCAN_START = INTRO.morph.end + 0.3;

function scanHeight(t: number): number {
  return Math.cos((t - SCAN_START) * SCAN_RATE) * SCAN_SPAN;
}

/** Half-width of the dissolve band at the front, in world units. */
const SCAN_BAND = 0.12;

/**
 * The lighting rig, in world space, as unit vectors pointing *at* each light.
 *
 * Fixed in the world rather than parented to the head, so the turn of the head
 * moves the key across the face instead of dragging it along - which is the
 * difference between a lit object and a flat one with a gradient painted on.
 */
const LIGHT_KEY = new THREE.Vector3(-0.42, 0.58, 0.7).normalize();
const LIGHT_FILL = new THREE.Vector3(0.78, -0.22, 0.42).normalize();
const LIGHT_RIM = new THREE.Vector3(0.52, 0.34, -0.78).normalize();

/**
 * Seeded PRNG (mulberry32).
 *
 * Deliberately not Math.random: the geometry is built during render, so an
 * impure source would produce a different scene on every re-render and break
 * React's purity rules. A fixed seed also means the intro is frame-identical on
 * every load, which is what you want from a piece of branding.
 */
function makeRandom(seed: number): () => number {
  let state = seed;
  return () => {
    state |= 0;
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));
const TAU = Math.PI * 2;

type SceneData = {
  /** Final head positions, used directly as the `position` attribute. */
  targets: Float32Array;
  /** Outward surface normals, which is what makes the head lightable. */
  normals: Float32Array;
  /** The anchor of the atom each particle belongs to. */
  sources: Float32Array;
  /** Per-particle tangential vector that bows its flight path outward. */
  drifts: Float32Array;
  /** Per-particle colour/breathing variation. */
  seeds: Float32Array;
  /** Disc-size weight. Deliberately not `shapes.w` - see headSampleCoverage. */
  covers: Float32Array;
  /** Per-particle bloom delay, ordered by atom so clusters open in turn. */
  delays: Float32Array;
  /** (feature, eye, crease, density weight), packed to stay inside the varying
   *  and attribute budget of older WebGL hardware. */
  shapes: Float32Array;
  /** (chrome mask, hair mask, iris u, iris v). The second half of `shapes`,
   *  split off only because a vec4 is the widest attribute worth relying on. */
  tissue: Float32Array;
  links: Float32Array;
  dust: Float32Array;
  dustSeeds: Float32Array;
  anchors: THREE.Vector3[];
  atomDrifts: THREE.Vector3[];
  atomSpin: { axis: THREE.Vector3; rate: number; phase: number }[];
  atomTilt: THREE.Quaternion[];
  electronPhase: Float32Array;
};

function useSceneData(): SceneData {
  return useMemo(() => {
    const random = makeRandom(0x4e56); // "NV"

    const dir = new THREE.Vector3();
    const surf: Surface = {
      feature: 0,
      eye: 0,
      eyeU: 0,
      eyeV: 0,
      hair: 0,
      crease: 0,
      tech: 0,
    };

    // --- Atom anchors -------------------------------------------------------
    // Pushed marginally off the shell so the nuclei read as sitting proud of
    // the particle skin rather than buried inside it.
    const anchors: THREE.Vector3[] = [];
    for (let a = 0; a < ATOM_COUNT; a += 1) {
      const y = 1 - ((a + 0.5) / ATOM_COUNT) * 2;
      const r = Math.sqrt(Math.max(0, 1 - y * y));
      const theta = GOLDEN_ANGLE * a;
      dir.set(Math.cos(theta) * r, y, Math.sin(theta) * r).normalize();
      const anchor = new THREE.Vector3();
      headSurface(dir, anchor, surf);
      anchors.push(anchor.multiplyScalar(1.02));
    }

    const atomDrifts: THREE.Vector3[] = [];
    const atomSpin: SceneData["atomSpin"] = [];
    const atomTilt: THREE.Quaternion[] = [];
    for (let a = 0; a < ATOM_COUNT; a += 1) {
      atomDrifts.push(
        new THREE.Vector3(
          random() - 0.5,
          random() - 0.5,
          random() - 0.5,
        ).normalize(),
      );
      atomSpin.push({
        axis: new THREE.Vector3(
          random() - 0.5,
          random() - 0.5,
          random() - 0.5,
        ).normalize(),
        rate: 0.25 + random() * 0.5,
        phase: random() * TAU,
      });
      // Atom 0 keeps the identity orientation: it is the one held on screen
      // alone, and the textbook symbol only reads as one when it is upright.
      atomTilt.push(
        a === 0
          ? new THREE.Quaternion()
          : new THREE.Quaternion().setFromEuler(
              new THREE.Euler(
                (random() - 0.5) * Math.PI,
                (random() - 0.5) * Math.PI,
                (random() - 0.5) * Math.PI,
              ),
            ),
      );
    }

    const electronPhase = new Float32Array(ATOM_COUNT * RING_COUNT);
    for (let i = 0; i < electronPhase.length; i += 1) {
      electronPhase[i] = random() * TAU;
    }

    // --- Particles ----------------------------------------------------------
    const targets = new Float32Array(PARTICLE_COUNT * 3);
    const normals = new Float32Array(PARTICLE_COUNT * 3);
    const sources = new Float32Array(PARTICLE_COUNT * 3);
    const drifts = new Float32Array(PARTICLE_COUNT * 3);
    const covers = new Float32Array(PARTICLE_COUNT);
    const seeds = new Float32Array(PARTICLE_COUNT);
    const delays = new Float32Array(PARTICLE_COUNT);
    const shapes = new Float32Array(PARTICLE_COUNT * 4);
    const tissue = new Float32Array(PARTICLE_COUNT * 4);
    // Feature strength per point, kept only so the link sampler below can
    // reject endpoints that sit on one. The positions it also needs are read
    // straight out of `targets`: at this count a parallel array of 132000
    // Vector3 objects is several megabytes of garbage to build a fifteen
    // hundred line mesh from.
    const pointFeature = new Float32Array(PARTICLE_COUNT);

    const jitterAxis = new THREE.Vector3();
    const drift = new THREE.Vector3();
    const normal = new THREE.Vector3();
    const p = new THREE.Vector3();

    for (let i = 0; i < PARTICLE_COUNT; i += 1) {
      headSampleDirection(i, PARTICLE_COUNT, dir);
      dir.normalize();

      // Density weight comes off the *sampling* direction, before the scatter
      // below moves it: the exposure correction has to describe the
      // distribution the points were drawn from, not where they ended up.
      const weight = headSampleWeight(dir, PARTICLE_COUNT);
      covers[i] = headSampleCoverage(dir, PARTICLE_COUNT);

      // Scatter, to break up the Fibonacci lattice - applied to the direction,
      // before the surface is evaluated, rather than sliding the finished point
      // sideways afterwards.
      //
      // That ordering is the whole point. Displacing the position after the
      // fact leaves every point carrying the normal of somewhere it no longer
      // is. On a flat cheek nobody could tell, but wherever the normal turns
      // quickly - the underside of the brow, the rim of a socket, the side of
      // the nose - neighbouring points end up shaded from surfaces pointing
      // meaningfully different ways, and the result is the salt-and-pepper of
      // dark pixels that reads as grazed or torn skin. Move the direction first
      // and position and normal are the same place by construction.
      // Measured in local spacings rather than as a fixed angle - see
      // `headSampleSpacing`. At a third of a spacing, which is what the old
      // constant worked out to on the shell, the Fibonacci spiral survives the
      // scatter and its arms show through the finished skin as a fine diagonal
      // weave. That weave is the single most artificial thing about the flesh
      // pass: it is a regular pattern, and skin has none.
      //
      // Just under half a spacing destroys it while keeping coverage even.
      // Much past that and the scatter starts clumping points together and
      // opening gaps between them, which trades a visible lattice for visible
      // holes - and holes are the worse of the two, because a hole in an opaque
      // surface shows the black background through the middle of a cheek.
      const spacing = headSampleSpacing(weight, PARTICLE_COUNT);
      const jitter = spacing * 0.45;
      // Uniform over a tangent disc, not along one random axis: a single axis
      // scatters along a line through each point, which leaves the lattice
      // smeared rather than broken. sqrt on the radius is what makes the disc
      // uniform by area instead of crowded at its centre.
      jitterAxis.set(random() - 0.5, random() - 0.5, random() - 0.5);
      jitterAxis.addScaledVector(dir, -jitterAxis.dot(dir));
      if (jitterAxis.lengthSq() > 1e-8) {
        dir
          .addScaledVector(jitterAxis.normalize(), Math.sqrt(random()) * jitter)
          .normalize();
      }

      headSurface(dir, p, surf);
      // The normal is filtered to the local point spacing rather than
      // differenced as tightly as floats allow - see headNormal. This is what
      // stops the socket rim and the sides of the nose coming out stippled.
      headNormal(dir, p, normal, Math.max(0.004, spacing * 1.15));

      normals[i * 3] = normal.x;
      normals[i * 3 + 1] = normal.y;
      normals[i * 3 + 2] = normal.z;

      shapes[i * 4] = surf.feature;
      shapes[i * 4 + 1] = surf.eye;
      shapes[i * 4 + 2] = surf.crease;
      shapes[i * 4 + 3] = weight;
      tissue[i * 4] = surf.tech;
      tissue[i * 4 + 1] = surf.hair;
      tissue[i * 4 + 2] = surf.eyeU;
      tissue[i * 4 + 3] = surf.eyeV;

      targets[i * 3] = p.x;
      targets[i * 3 + 1] = p.y;
      targets[i * 3 + 2] = p.z;
      pointFeature[i] = surf.feature;
      seeds[i] = random();

      // Nearest anchor, brute force. 26000 x 26 comparisons is a few
      // milliseconds, and it buys visibly coherent clusters that `i %
      // ATOM_COUNT` does not.
      let nearest = 0;
      let nearestDist = Infinity;
      for (let a = 0; a < ATOM_COUNT; a += 1) {
        const d = p.distanceToSquared(anchors[a]);
        if (d < nearestDist) {
          nearestDist = d;
          nearest = a;
        }
      }

      const anchor = anchors[nearest];
      sources[i * 3] = anchor.x;
      sources[i * 3 + 1] = anchor.y;
      sources[i * 3 + 2] = anchor.z;

      // A tangential drift makes each particle swing around its atom on the way
      // out. Straight lines from anchor to slot look like a transform; an arc
      // looks like something being emitted.
      jitterAxis.set(random() - 0.5, random() - 0.5, random() - 0.5).normalize();
      drift.crossVectors(anchor, jitterAxis);
      if (drift.lengthSq() < 1e-4) drift.set(0, 1, 0);
      drift.normalize();
      drifts[i * 3] = drift.x;
      drifts[i * 3 + 1] = drift.y;
      drifts[i * 3 + 2] = drift.z;

      // Ordered by atom index, matching the order the atoms arrive in, plus a
      // little jitter so each cluster opens raggedly instead of as a shell.
      delays[i] = (nearest / ATOM_COUNT) * 0.5 + random() * 0.18;
    }

    // --- Links --------------------------------------------------------------
    // Sampling candidates rather than a true k-NN keeps this O(LINK_COUNT * 24)
    // instead of O(n^2). Endpoints on strong features are rejected: a wire mesh
    // drawn across an eye socket fills the one hollow the face is read by.
    const linkPositions: number[] = [];
    const distanceBetween = (i: number, j: number): number => {
      const dxx = targets[i * 3] - targets[j * 3];
      const dyy = targets[i * 3 + 1] - targets[j * 3 + 1];
      const dzz = targets[i * 3 + 2] - targets[j * 3 + 2];
      return dxx * dxx + dyy * dyy + dzz * dzz;
    };

    for (let i = 0; i < LINK_COUNT; i += 1) {
      const ai = Math.floor(random() * PARTICLE_COUNT);
      if (Math.abs(pointFeature[ai]) > 0.3) continue;
      let best = -1;
      let bestDist = Infinity;

      for (let s = 0; s < 24; s += 1) {
        const ci = Math.floor(random() * PARTICLE_COUNT);
        if (ci === ai || Math.abs(pointFeature[ci]) > 0.3) continue;
        const dist = distanceBetween(ai, ci);
        if (dist < bestDist && dist > 0.0001) {
          bestDist = dist;
          best = ci;
        }
      }

      // Denser points sit closer together, so a threshold tuned at one count
      // silently stops matching at another: at 132000 a fixed 0.06 accepts
      // almost every candidate and the mesh stops being nearest-neighbour.
      if (best >= 0 && bestDist < LINK_MAX_DIST_SQ) {
        linkPositions.push(
          targets[ai * 3], targets[ai * 3 + 1], targets[ai * 3 + 2],
          targets[best * 3], targets[best * 3 + 1], targets[best * 3 + 2],
        );
      }
    }

    // --- Atmosphere ---------------------------------------------------------
    // Motes drifting through the volume the head sits in. They do nothing on
    // their own; what they buy is parallax, and therefore a sense that the head
    // is somewhere rather than pasted on a black rectangle.
    const dust = new Float32Array(DUST_COUNT * 3);
    const dustSeeds = new Float32Array(DUST_COUNT);
    // Kept entirely behind the head. A mote nearer the camera than the face is
    // is drawn large and, with no depth buffer to sit behind, lands on top of
    // it - so the parallax it buys costs a bright blob over an eye.
    for (let i = 0; i < DUST_COUNT; i += 1) {
      dust[i * 3] = (random() - 0.5) * 15;
      dust[i * 3 + 1] = (random() - 0.5) * 9.5;
      dust[i * 3 + 2] = -9 + random() * 8.5;
      dustSeeds[i] = random();
    }

    return {
      targets,
      normals,
      sources,
      drifts,
      seeds,
      covers,
      delays,
      shapes,
      tissue,
      links: new Float32Array(linkPositions),
      dust,
      dustSeeds,
      anchors,
      atomDrifts,
      atomSpin,
      atomTilt,
      electronPhase,
    };
  }, []);
}

/**
 * One vertex stage, two passes.
 *
 * The head is drawn twice from the same buffer: once as flesh and once as
 * particles, with `uFlesh` selecting which. Every particle belongs to exactly
 * one of them - see the threshold in the two fragment shaders - so nothing is
 * drawn twice and the two passes cannot disagree about the total.
 *
 * They have to be separate draws because the difference between them is not a
 * colour, it is the blend state. Flesh needs opaque, depth-writing, occluding
 * geometry; particles need additive geometry with no depth at all. That is
 * per-material, so it is per-pass.
 */
const particleVertexShader = /* glsl */ `
  uniform float uTime;
  uniform float uMorph;
  uniform float uSpread;
  uniform float uScanY;
  uniform float uSolid;
  uniform float uFlesh;
  uniform float uFleshDisc;
  uniform float uProjScale;

  attribute vec3 aSource;
  attribute vec3 aDrift;
  attribute vec3 aNormal;
  attribute vec4 aShape;
  attribute vec4 aTissue; // tech, hair, iris u, iris v
  attribute float aCover;
  attribute float aSeed;
  attribute float aDelay;

  varying vec3 vNormalV;
  varying vec3 vViewDir;
  varying vec4 vShape;
  varying vec4 vMisc; // seed, travel, front, local y
  varying float vSolid;
  varying float vFresnel;
  varying vec4 vTissue;

  const float PI = 3.141592653589793;
  const float SCAN_BAND = ${SCAN_BAND};

  void main() {
    // Stagger the bloom per particle so the cloud assembles as a wave.
    float m = clamp((uMorph - aDelay) / max(1.0 - aDelay, 0.001), 0.0, 1.0);
    m = 1.0 - pow(1.0 - m, 3.0);
    float travel = 1.0 - m;

    // The particle starts wherever its atom currently is - the atoms are still
    // travelling outward when the first clusters open, so the source has to
    // follow them rather than sit at the final anchor.
    vec3 source = aSource * uSpread;
    vec3 pos = mix(source, position, m);
    pos += aDrift * sin(m * PI) * 0.42;

    // Idle motion along the surface normal, scaled by m so it never fights the
    // assembly. Along the normal rather than radially: on a nose or in a socket
    // those differ by enough that the radial version visibly slides the
    // features around as the head breathes.
    float breathe = sin(uTime * 0.8 + aSeed * 6.2831) * 0.5 + 0.5;
    pos += aNormal * breathe * 0.022 * m;

    // Which side of the front this point is on. 1 = flesh, 0 = still a mote.
    float solid = smoothstep(uScanY - SCAN_BAND, uScanY + SCAN_BAND, pos.y)
                * uSolid * m;
    // A narrow bright zone at the front itself, where the conversion is
    // actually happening. Particles lift off the surface as they are taken.
    float front = smoothstep(0.26, 0.0, abs(pos.y - uScanY)) * uSolid * m;
    pos += aNormal * front * 0.05 * (1.0 - uFlesh);
    vSolid = solid;

    vec4 mv = modelViewMatrix * vec4(pos, 1.0);
    gl_Position = projectionMatrix * mv;

    vViewDir = normalize(-mv.xyz);
    // Mid-flight there is no surface to have a normal on, so the normal is bent
    // toward the viewer and the point shades as a plain glowing mote until it
    // lands. Shading it as skin while it is still in the air gives the shape
    // away a beat early.
    vNormalV = normalize(mix(vViewDir, normalize(normalMatrix * aNormal), m));

    // Fresnel, from the head's *radial* direction rather than its surface
    // normal, and computed here rather than per fragment.
    //
    // Fresnel is standing in for "near the silhouette", and the surface normal
    // is a bad witness for that: a brow ridge, the side of a nose and the wall
    // of an eye socket are all steep, all pass the test, and all light up. The
    // radius does not have that problem - the head is convex at the scale that
    // matters, so the radius only grazes the camera at the actual edge - and
    // being free of every feature bump it also cannot speckle.
    vec3 radial = normalize(normalMatrix * normalize(position));
    vFresnel = pow(1.0 - max(dot(radial, vViewDir), 0.0), 3.2);

    // The features only exist once the point has landed.
    vShape = vec4(aShape.xyz * m, aShape.w);
    vTissue = vec4(aTissue.xy * m, aTissue.zw);
    vMisc = vec4(aSeed, travel, front, pos.y);

    // Denser tiers draw smaller points, and give back exactly the exposure the
    // extra size would have cost (alpha scales as weight / shrink^2 in the
    // fragment stage). Sized so the face reads as a scan of separate samples
    // rather than as a solid mask - much larger and the points merge, and the
    // whole thing may as well have been a mesh.
    float shrink = mix(0.6, 1.0, aShape.w);
    float glowSize =
      (2.3 + travel * 3.2 + front * 2.4 + max(aShape.x, 0.0) * 1.5 * m) * shrink;

    // Flesh points have the opposite job: they must touch, or the face is a
    // colander. Local spacing goes as sqrt(weight) - weight is the shell
    // density over the local density, and spacing is one over the root of
    // density - so this is one constant, tuned once so that discs overlap by
    // ~40% at every tier, from the sparse cranium to the dense mouth. The
    // constant tracks the point count - see FLESH_DISC.
    // Sized by coverage, not by the exposure weight - see headSampleCoverage.
    // They agree wherever one sampling tier dominates, and differ by up to
    // sqrt(2) across the mid-face where two of them overlap, which is exactly
    // where the surface used to open up into pinholes.
    float fleshSize = uFleshDisc * sqrt(aCover);

    // Sized against the projection, not the pixel ratio - see POINT_UNIT. The
    // floor keeps a point from collapsing below a pixel on small viewports,
    // where a sub-pixel sprite aliases into grain.
    float size = mix(glowSize, fleshSize, uFlesh);
    gl_PointSize = max(size * uProjScale / -mv.z, 1.0);
  }
`;

/**
 * The shared lighting stage, textually included by both fragment passes.
 *
 * Kept as one string rather than copied twice because the two passes have to
 * agree exactly: the front sweeps across the head over four seconds with flesh
 * on one side of it and particles on the other, and any difference in how the
 * two shade the same normal shows up as a step in brightness travelling with
 * the line - which is the one thing that would make it read as two effects
 * rather than one material changing state.
 */
const lightingChunk = /* glsl */ `
  uniform vec3 uKeyDir;
  uniform vec3 uFillDir;
  uniform vec3 uRimDir;
  uniform vec3 uKeyColor;
  uniform vec3 uFillColor;
  uniform vec3 uRimColor;
  uniform vec3 uAmbient;
  uniform vec3 uSkin;
  uniform vec3 uDeep;
  uniform vec3 uIris;
  uniform vec3 uHair;
  uniform float uGrain;
  uniform float uCatch;
  uniform float uWrap;
  uniform float uExposure;
  uniform float uRimGain;
  uniform float uFacet;
  uniform float uRough;
  uniform vec3 uChrome;
  uniform vec3 uTechGlow;
  uniform float uTechGain;

  varying vec3 vNormalV;
  varying vec3 vViewDir;
  varying vec4 vShape;
  varying vec4 vMisc;
  varying float vSolid;
  varying float vFresnel;
  varying vec4 vTissue;

  // Returns the lit colour, and hands back how much the point's own surface
  // normal faces the camera - which the particle pass needs for its fake
  // occlusion and the flesh pass does not, having a real depth buffer.
  vec3 shadePoint(vec2 c, out float facingOut) {
    float feature = vShape.x;
    float eye = vShape.y;
    float crease = vShape.z;
    float seed = vMisc.x;

    // The unperturbed normal. Not named the obvious thing because "flat" is a
    // reserved word in GLSL ES.
    vec3 nSurf = normalize(vNormalV);
    vec3 V = normalize(vViewDir);

    // Each sprite can be shaded as a micro-facet of the surface rather than as
    // a flat disc: the normal is bent across the point in screen space (x is
    // right and y is up in view space, so no basis is needed) and roughened by
    // the particle's own seed.
    //
    // The two passes want opposite amounts of this. For particles it is most of
    // the effect - it is what stops 26000 dots reading as a half-tone screen
    // and starts them reading as matter. For flesh it is a defect: bending each
    // disc that hard turns a fraction of every sprite away from the camera, the
    // fresnel fires on those fragments, and the eye sockets fill up with cyan
    // speckle. So flesh keeps a trace of it, as skin texture, and no more.
    vec3 N = normalize(
      nSurf
      + vec3(c, 0.0) * uFacet
      + (vec3(
          fract(seed * 71.3),
          fract(seed * 113.7),
          fract(seed * 197.1)
        ) - 0.5) * uRough
    );

    // Creases are the only occlusion this scene can afford - there is no depth
    // pre-pass to sample and no shadow map. Folding it into the ambient and
    // fill terms is enough: without it the fill light climbs straight into the
    // lip line and the nostrils and erases both.
    float ao = 1.0 - crease * 0.78;

    // Key, wrapped well past the terminator.
    //
    // This is the term the socket stipple was in, and the exponent was making
    // it: at 0.85 the curve is steepest exactly where the light dies, so the
    // ordinary point-to-point variation in the normal - which is invisible on a
    // lit cheek - was being amplified into salt-and-pepper right across the
    // orbit, the one part of the face where the surface turns fast enough for
    // that variation to be large.
    //
    // Wrapping the light around by uWrap moves the steep part of the curve
    // off the terminator entirely, and the exponent above 1 puts the midtone
    // contrast back that the wrap costs. It is also the better model: skin
    // scatters, so its terminator genuinely is soft, and a hard Lambert edge is
    // one of the standard tells of untreated CG skin.
    float key = pow(max((dot(N, uKeyDir) + uWrap) / (1.0 + uWrap), 0.0), 1.35);
    // Fill is hemispheric, not directional - it stands in for bounce and only
    // has to keep the shadow side from going to pure black.
    float fill = 0.5 + 0.5 * dot(N, uFillDir);

    // Rim: how much the silhouette faces the back light, occluded by the
    // creases, and using the smooth radial fresnel the vertex stage worked out.
    // Everything about this term is deliberately low-frequency - it is the edge
    // of a head, not a property of any one of 26000 points.
    float rim = max(dot(nSurf, uRimDir), 0.0) * vFresnel * ao * ao;

    // Specular, off the smooth normal for the same reason as the rim, and more
    // urgently: a lobe this tight fired from a normal that varies per sprite
    // lights a random scatter of individual discs, and a blue-white speck on
    // warm skin reads as cyan. That was the entire cause of the teal stipple
    // that used to sit in the brows and either side of the nose.
    //
    // The eyeball runs a far tighter lobe than skin. It no longer runs a
    // brighter one: the catchlight below is now placed geometrically, and
    // leaving this at 1.1 as well put a second, much broader highlight on the
    // globe wherever the key happened to line up with it - which is a different
    // place in each eye, because the eyes face slightly apart. One eye came out
    // with a white smear across most of its opening and the other did not,
    // which reads as damage rather than as asymmetry.
    float shine = mix(30.0, 190.0, eye);
    vec3 H = normalize(uKeyDir + V);
    float spec = pow(max(dot(nSurf, H), 0.0), shine) * mix(0.18, 0.30, eye);
    // Hair is the one part of a face with no sheen. Killing the specular over
    // the brows is what makes them read as hair rather than as a dark painted
    // stripe on a glossy forehead, and it does more work than their colour.
    spec *= 1.0 - vTissue.y * 0.92;

    // Transmission through the thin parts, warm, which is the one cue that says
    // flesh rather than plastic.
    float sss = pow(max(0.5 + 0.5 * dot(-N, uKeyDir), 0.0), 2.6)
              * (1.0 - crease * 0.5);

    vec3 albedo = mix(uSkin, uDeep, clamp(crease * 1.15, 0.0, 1.0));

    // Skin is not one colour, and a single flat albedo is most of what reads as
    // clay. Three things are layered on before anything else touches it:
    // a low-frequency blotch that varies tone across the face, a warm flush
    // through the mid-face where the vasculature actually is, and a per-point
    // grain standing in for pores.
    //
    // The grain comes off the point's own seed rather than a position hash on
    // purpose: it is stable per particle, so it does not crawl while the head
    // breathes, and it lands at exactly the frequency of the point cloud, which
    // is the frequency the lattice regularity lives at. Noise at that scale is
    // what breaks it up - a smoother texture would leave the grid showing
    // through underneath.
    float grain = fract(sin(seed * 12.9898) * 43758.5453) - 0.5;
    float blotch = sin(vMisc.w * 9.1 + 1.7) * sin(vMisc.w * 3.3 - 0.4);
    albedo *= 1.0 + grain * uGrain + blotch * 0.035;
    // The flush across nose, cheeks and ears. Warm, and strongest where a real
    // face is reddest rather than uniformly.
    albedo = mix(albedo, albedo * vec3(1.10, 0.93, 0.90),
                 smoothstep(0.34, -0.20, vMisc.w) * 0.55);

    // --- The eye ------------------------------------------------------------
    // Bands at exact radii, which is only possible because the iris channel is a
    // real radial coordinate rather than a number that also encodes whether
    // there is an eye here at all. Order matters: each band is laid over the last, from
    // the outside in.
    vec2 irisUV = vTissue.zw;
    float iris = length(irisUV);
    float open = smoothstep(0.05, 0.55, eye);

    // Sclera. Warm and well short of white - a real one is a damp off-white
    // sitting in shadow under a brow, and taking it to blue-white is what made
    // these read as inserted lamps. It also darkens toward the corners, where
    // the lids and the socket genuinely do shade it.
    // Darkening hard toward the corners. A sclera rendered at one brightness
    // right out to the lid margins is the "googly eye" - the white reads as a
    // painted ball rather than as a wet surface sitting inside a socket, and
    // the eye pops forward off the face. Real sclera is shaded by the lids and
    // the orbit either side of the iris and is only bright in a small band.
    vec3 white = vec3(0.78, 0.755, 0.725) * (1.0 - 0.45 * smoothstep(1.25, 3.0, iris));
    albedo = mix(albedo, white, open * 0.86);

    // Iris, with a radial fibre pattern. The fibres are what stop it being a
    // flat disc of colour; they are subtle by design, since at this point
    // spacing anything stronger aliases into spokes.
    float fibre = 0.86 + 0.14 * sin(atan(irisUV.y, irisUV.x) * 18.0 + iris * 9.0);
    // Darker at the rim, lighter toward the pupil, which is how an iris is lit
    // from in front through a lens.
    vec3 irisCol = uIris * fibre * mix(1.25, 0.72, smoothstep(0.15, 1.0, iris));
    albedo = mix(albedo, irisCol, open * (1.0 - smoothstep(0.88, 1.02, iris)));

    // The limbal ring: the distinctly darker annulus bounding the iris. Small,
    // and worth more to the face than anything else in this block - it is the
    // detail that separates a living eye from a painted circle.
    albedo *= 1.0 - open * 0.55
            * smoothstep(0.72, 0.96, iris) * (1.0 - smoothstep(0.96, 1.12, iris));

    // Pupil. Actually black, not merely dark: the pupil is a hole, and it is
    // the one place on a face that should reach zero.
    albedo *= 1.0 - open * 0.97 * (1.0 - smoothstep(0.30, 0.42, iris));

    // Brow and lash. Dark, desaturated and *matte* - hair at this scale reads
    // by being the one part of the face with no sheen on it, so the specular
    // is taken back out below rather than this being only a colour change.
    albedo = mix(albedo, uHair, vTissue.y);

    vec3 lit =
        uAmbient * ao
      + uKeyColor * key * (0.35 + 0.65 * ao)
      + uFillColor * fill * 0.34 * ao
      + vec3(1.0, 0.45, 0.32) * sss * 0.16;

    // Chrome. Implant is dark, near-colourless metal: almost no diffuse, so it
    // goes black wherever it is not catching something, and a hard narrow
    // specular that snaps to a highlight when it is. That contrast against skin
    // - which is the opposite, all diffuse and no gloss - is what reads as
    // metal set into a face, rather than as a differently painted patch of it.
    float tech = vTissue.x * uTechGain;
    vec3 chromeSpec =
      uKeyColor * pow(max(dot(nSurf, H), 0.0), 120.0) * 2.4
      + uRimColor * pow(1.0 - max(dot(nSurf, V), 0.0), 2.0) * 0.9;
    albedo = mix(albedo, uChrome, tech);

    vec3 color = albedo * mix(lit, lit * 0.35, tech);
    color += uRimColor * rim * uRimGain;
    color += uKeyColor * spec * (1.0 - tech);
    color += chromeSpec * tech;
    // The live parts: port rings and the optical implant. The optic is simply
    // where chrome and an exposed eye coincide, which needs no extra channel.
    float optic = tech * smoothstep(0.35, 0.75, eye);
    color += uTechGlow * (tech * 0.16 + optic * 2.2);

    // The catchlight: the reflection of the key in the wet front of the eye.
    //
    // Placed geometrically rather than left to the specular lobe above. The
    // lobe fires wherever the normal happens to line up, which on a dome
    // sampled by scattered points means it lands somewhere slightly different
    // in each eye and sometimes on the sclera - and two catchlights that
    // disagree read instantly as wrong, in a way that no other asymmetry on
    // this face does. Fixed at the upper-left of the iris, on the key's side,
    // it is the same in both eyes and always where a real one would be.
    //
    // It is also, pixel for pixel, the thing that makes an eye look alive. A
    // face with no catchlight reads as blind however good the iris under it is.
    float glint = smoothstep(0.34, 0.0, length(irisUV - vec2(-0.42, 0.44)));
    color += vec3(1.0, 0.985, 0.96) * open * uCatch * glint;
    // Ridges get a small contrast lift and hollows a small cut, on top of what
    // the lighting already does. Purely a legibility aid at small point sizes.
    //
    // Suppressed under hair, and that is not cosmetic. Brow and lash sit in the
    // deepest part of the orbit, so those points were being darkened three
    // separate times - by the hair colour, by this cut at feature = -0.85, and
    // by crease occlusion - which drove them to near black while the point
    // beside them, half a lash-width away, took only two of the three. The
    // brow stopped reading as a brow and started reading as soot.
    color *= 1.0 + feature * 0.35 * (1.0 - vTissue.y);

    // Exposure. The rig above is written in comfortable units where a fully
    // key-lit patch of skin comes out near 1.0. That is right for the flesh
    // pass, which is opaque; the particle pass sums 26000 of them additively
    // and then blooms, so it needs a stop or two off or it is a white blob with
    // a face somewhere inside it.
    color *= uExposure;

    facingOut = dot(nSurf, V);
    return color;
  }
`;

/**
 * The particle half: the head as it was, additive and weightless.
 *
 * A particle is drawn here only while the front has not yet claimed it. The
 * test is against the point's own random seed rather than a fixed half, which
 * does two things: it turns the boundary into a dissolve rather than a cut, and
 * it guarantees that every particle is drawn by exactly one of the two passes,
 * so the head never doubles up or thins out as the front goes by.
 */
const glowFragmentShader =
  lightingChunk +
  /* glsl */ `
  uniform vec3 uFlight;
  uniform float uDim;
  uniform float uMorph;
  uniform float uTime;

  void main() {
    // Round out the square point sprite.
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(c, c);
    if (r2 > 1.0) discard;

    float seed = vMisc.x;
    if (vSolid >= seed) discard;

    float travel = vMisc.y;
    float front = vMisc.z;
    float weight = vShape.w;

    float facing;
    vec3 color = shadePoint(c, facing);

    // In flight the particles are energy, not skin - hot, bigger, and colour
    // graded away from the lit palette entirely. The conversion front gets the
    // same treatment, because that is what it is: matter going back to energy.
    color = mix(color, uFlight, clamp(travel * 0.85 + front * 0.55, 0.0, 1.0));

    // Holographic contour bands. Very low amplitude on purpose: enough that the
    // surface reads as scanned rather than painted, not enough to be stripes.
    float iso = abs(fract(vMisc.w * 9.0 - uTime * 0.06) - 0.5) * 2.0;
    color += uRimColor * smoothstep(0.86, 1.0, iso) * 0.07 * (1.0 - travel);

    // This half is hollow, additively blended, and writes no depth, so the far
    // side of the head draws straight through the near side. Fading points
    // whose normal turns away from the camera is what gives it volume and lets
    // the sockets stay dark instead of being filled in by the back of the skull
    // behind them.
    float depth = mix(0.045, 1.0, smoothstep(-0.12, 0.3, facing));

    // Hold the cloud off screen entirely until the atoms start emitting.
    float born = smoothstep(0.0, 0.06, uMorph);

    // Coverage, then the density normalisation: shrinking the sprite already
    // cut its area by shrink^2, so the alpha has to give that back for the
    // dense tiers to carry the same total light as the sparse ones.
    float shrink = mix(0.6, 1.0, weight);
    float coverage = pow(1.0 - r2, 1.35) * (weight / (shrink * shrink));

    gl_FragColor = vec4(color, coverage * depth * uDim * born * (1.0 + front));
  }
`;

/**
 * The flesh half: the same head, as an opaque surface.
 *
 * Everything that makes this read as a real face rather than a brighter cloud
 * is in the material state rather than in the shading, which is shared: it
 * blends normally instead of additively, so black stays black and a pupil is a
 * hole rather than a dim glow; it writes depth, so the back of the skull is
 * genuinely hidden instead of being faded out by a fudge factor; and its points
 * are sized to overlap, so the surface is continuous.
 *
 * The discard is written out by hand and the pass is fully opaque, and both
 * halves of that matter. A depth-writing sprite that *blends* its fringe leaves
 * a hole wherever two fringes meet - the fringe contributes almost no colour
 * but still claims the depth, so whatever is behind it is rejected and the
 * background shows through. Discarding the fringe outright and writing alpha 1
 * is the standard alpha-tested-foliage trick, and at 40% overlap the hard disc
 * edges are invisible.
 *
 * Note that `material.alphaTest` cannot do this for us. three.js only injects
 * its alpha-test chunk into its own built-in shaders; on a ShaderMaterial the
 * flag sets a #define that nothing reads, so the fringe would be blended, the
 * holes would appear, and nothing in the build would complain.
 */
const fleshFragmentShader =
  lightingChunk +
  /* glsl */ `
  uniform float uDim;

  void main() {
    // A hard disc, slightly inset from the sprite's corner. Everything outside
    // it is gone rather than faded - see the note above on depth and fringes.
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    if (dot(c, c) > 0.72) discard;

    // The complement of the particle pass's test, so the two partition the
    // cloud exactly.
    if (vSolid < vMisc.x) discard;

    float facing;
    vec3 color = shadePoint(c, facing);

    gl_FragColor = vec4(color * uDim, 1.0);
  }
`;


type AtomMesh<M extends THREE.Material> = THREE.InstancedMesh<
  THREE.BufferGeometry,
  M
>;

/**
 * Shared vertex stage for the nucleus, the containment lattice, and the
 * electrons.
 *
 * `instanceMatrix` is declared for us: three.js prepends it to every non-raw
 * vertex shader when the material is on an InstancedMesh. Redeclaring it here
 * is a compile error, which is a confusing one to hit.
 */
const plasmaVertexShader = /* glsl */ `
  varying vec3 vNormalV;
  varying vec3 vViewDir;
  varying vec3 vLocal;

  void main() {
    mat3 instanceRotation = mat3(instanceMatrix);
    vec4 mv = modelViewMatrix * instanceMatrix * vec4(position, 1.0);

    // Uniform scale throughout, so the plain rotation is a correct normal
    // matrix - no inverse-transpose needed.
    vNormalV = normalize(mat3(modelViewMatrix) * instanceRotation * normal);
    vViewDir = normalize(-mv.xyz);
    // Object space, so the noise and the energy pulse below are carried by the
    // atom as it spins rather than swimming across its surface.
    vLocal = position;

    gl_Position = projectionMatrix * mv;
  }
`;

/**
 * The nucleus, as contained plasma rather than as a sphere.
 *
 * A flat additive ball is what made the old atom read as a diagram: it has no
 * silhouette and no interior, so at any size it is just a white dot. What fixes
 * it, all in the fragment stage because the geometry is instanced and must stay
 * that way:
 *
 *   - a Fresnel rim, so the body has an edge and therefore a volume;
 *   - four octaves of value noise, animated on two different time bases, so the
 *     interior churns and the surface carries filaments;
 *   - a cellular term at higher frequency, which reads as nucleons packed
 *     inside the envelope rather than as a smooth gas;
 *   - a chromatic shift from white core to cyan body to violet rim, which is
 *     the single cheapest thing that makes emissive geometry look expensive;
 *   - a pulse, so it is alive when nothing else on screen is moving.
 */
const plasmaFragmentShader = /* glsl */ `
  uniform float uTime;
  uniform float uOpacity;
  uniform float uChurn;
  uniform float uPulseRate;
  uniform vec3 uCoreColor;
  uniform vec3 uMidColor;
  uniform vec3 uRimColor;

  varying vec3 vNormalV;
  varying vec3 vViewDir;
  varying vec3 vLocal;

  float hash13(vec3 p) {
    p = fract(p * 0.3183099 + vec3(0.71, 0.113, 0.419));
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
  }

  float vnoise(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(
        mix(hash13(i + vec3(0.0, 0.0, 0.0)), hash13(i + vec3(1.0, 0.0, 0.0)), f.x),
        mix(hash13(i + vec3(0.0, 1.0, 0.0)), hash13(i + vec3(1.0, 1.0, 0.0)), f.x),
        f.y),
      mix(
        mix(hash13(i + vec3(0.0, 0.0, 1.0)), hash13(i + vec3(1.0, 0.0, 1.0)), f.x),
        mix(hash13(i + vec3(0.0, 1.0, 1.0)), hash13(i + vec3(1.0, 1.0, 1.0)), f.x),
        f.y),
      f.z);
  }

  float fbm(vec3 p) {
    float sum = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 4; i++) {
      sum += amp * vnoise(p);
      p *= 2.03;
      amp *= 0.5;
    }
    return sum;
  }

  void main() {
    vec3 normal = normalize(vNormalV);
    float facing = clamp(dot(normal, normalize(vViewDir)), 0.0, 1.0);

    // Squared so the hot centre stays tight instead of washing to the edge.
    float core = facing * facing;
    // Fresnel. This is the term doing most of the work - it is what turns a
    // disc into a sphere under additive blending, where there is no lighting.
    float rim = pow(1.0 - facing, 2.6);

    vec3 q = vLocal * 3.4;
    // Two fields at different rates: the slow one is the body of the plasma,
    // the fast one the filaments crawling over it.
    float body = fbm(q + vec3(0.0, uTime * 0.35, 0.0));
    float filament = fbm(q * 2.6 - vec3(uTime * 0.7, 0.0, uTime * 0.5));
    filament = pow(abs(filament - 0.5) * 2.0, 3.0);

    // Nucleons: a high-frequency field thresholded into packed cells.
    float cells = smoothstep(0.46, 0.78, vnoise(vLocal * 7.5 + uTime * 0.15));

    float churn = (body * 0.7 + filament * 0.9 + cells * 0.45) * uChurn;
    float pulse = 0.86 + 0.14 * sin(uTime * uPulseRate);

    // White at the centre, through the body colour, to a cool rim - the
    // chromatic gradient is what reads as temperature rather than as paint.
    vec3 color = mix(uMidColor, uCoreColor, core * core);
    color = mix(color, uRimColor, rim);

    float energy = (core * 1.05 + rim * 1.7 + churn) * pulse;

    gl_FragColor = vec4(color, energy * uOpacity);
  }
`;

/**
 * The containment lattice: the same icosahedron, drawn as wireframe, but with a
 * charge running through it.
 *
 * A plain wireframe material draws every strut at one flat colour, front and
 * back alike, which reads as a ball of mesh. Fading the struts that face away
 * and running an energy wave along the local axis turns the same geometry into
 * a field with a near side and a far side - and it costs one more shader, not
 * one more draw call.
 */
const cageFragmentShader = /* glsl */ `
  uniform float uTime;
  uniform float uOpacity;
  uniform vec3 uColor;
  uniform vec3 uHotColor;

  varying vec3 vNormalV;
  varying vec3 vViewDir;
  varying vec3 vLocal;

  void main() {
    vec3 normal = normalize(vNormalV);
    float facing = clamp(dot(normal, normalize(vViewDir)), 0.0, 1.0);
    // Struts on the far side stay visible but drop well back, so the lattice
    // has a near and a far surface instead of being a flat tangle.
    float depth = mix(0.16, 1.0, facing);
    // Fresnel lift, so the silhouette of the cage is its brightest part.
    float edge = pow(1.0 - facing, 2.0);

    // A charge wave travelling up the lattice.
    float wave = sin(vLocal.y * 5.5 - uTime * 2.6) * 0.5 + 0.5;
    wave = pow(wave, 4.0);

    vec3 color = mix(uColor, uHotColor, wave);
    float energy = (0.5 + edge * 0.9 + wave * 1.3) * depth;

    gl_FragColor = vec4(color, energy * uOpacity);
  }
`;

/**
 * The orbits, as tracks an electron is running on rather than as drawn circles.
 *
 * A ring at one flat colour all the way round is exactly what a circle drawn in
 * a textbook looks like and carries no information: you cannot tell where the
 * electron is, which way it is going, or how fast. Here the ring is mostly dark
 * and lights up behind its own electron, so the brightness is the motion. The
 * electron's angle is recomputed from the same `electronSpeed()` the CPU uses,
 * passed in per instance.
 */
const ringVertexShader = /* glsl */ `
  uniform float uTime;

  attribute float aPhase;
  attribute float aSpeed;

  varying float vBehind;
  varying float vTheta;
  varying float vTube;
  varying float vFacing;

  const float TAU = 6.283185307179586;

  void main() {
    // TorusGeometry lays uv.x around the major circumference, and its vertices
    // are placed at angle uv.x * TAU in the tube's own XY plane - the same
    // plane, and the same zero, the CPU uses to place the electron. So the two
    // agree without passing a position across.
    vTheta = uv.x * TAU;
    vTube = uv.y;

    float electron = aPhase + uTime * aSpeed;
    // Angular distance *behind* the electron, wrapped. 0 at the electron and
    // growing the further back along the track you go.
    vBehind = mod(electron - vTheta, TAU);

    vec4 mv = modelViewMatrix * instanceMatrix * vec4(position, 1.0);
    vec3 n = normalize(mat3(modelViewMatrix) * mat3(instanceMatrix) * normal);
    vFacing = abs(dot(n, normalize(-mv.xyz)));

    gl_Position = projectionMatrix * mv;
  }
`;

const ringFragmentShader = /* glsl */ `
  uniform float uOpacity;
  uniform vec3 uTrackColor;
  uniform vec3 uCometColor;
  uniform vec3 uTailColor;

  varying float vBehind;
  varying float vTheta;
  varying float vTube;
  varying float vFacing;

  const float TAU = 6.283185307179586;

  void main() {
    // The trail. Decays going backwards from the electron, so roughly a third
    // of the ring is lit at any moment and the rest reads as unpowered track.
    float comet = exp(-vBehind * 2.4);
    // A much tighter spark just ahead of it, which is what makes the leading
    // edge look like it is arriving rather than fading in.
    float spark = exp(-(TAU - vBehind) * 16.0);
    // A second, slower charge running the other way, well below the comet. It
    // exists so the unlit two thirds of the track are not simply dead.
    float charge = pow(sin(vTheta * 3.0 - vBehind * 0.5) * 0.5 + 0.5, 12.0);

    // Ticks along the track. Kept shallow - at full depth the ring reads as a
    // dashed line, which is a different and much cheaper-looking thing.
    float ticks = mix(1.0, 0.5 + 0.5 * sin(vTheta * 72.0), 0.32);

    // Two bright rails running the length of the tube, at the tube angles that
    // face out of the ring's plane. This is what gives a 2px-wide torus an
    // apparent cross-section instead of looking like a stroked path.
    float rails = pow(abs(sin(vTube * TAU)), 6.0);
    // Grazing angles brighten, as a real tube's silhouette does.
    float edge = pow(1.0 - vFacing, 1.6);

    // The unlit track has to sit *well* below the comet or the ring reads as a
    // solid drawn circle with a bright spot on it - which is the diagram look
    // this shader exists to get away from. The gap between these two numbers is
    // the whole effect, so it is deliberately wide.
    float energy =
      0.055 * ticks + rails * 0.22 + edge * 0.28 + charge * 0.3
      + comet * 1.8 + spark * 2.6;

    // Cool violet in the tail, white-hot at the head. Colour temperature does
    // the same job here as brightness and survives the bloom pass better.
    vec3 color = mix(uTrackColor, uTailColor, clamp(comet * 2.2, 0.0, 1.0));
    color = mix(color, uCometColor, clamp(comet * comet * 1.6 + spark, 0.0, 1.0));

    gl_FragColor = vec4(color, energy * uOpacity);
  }
`;

/**
 * Links need the same facing falloff as the particles.
 *
 * A plain LineBasicMaterial draws every link at one opacity, so the mesh on the
 * back of the skull scribbles straight across the face in front of it - which
 * is exactly the clutter that stops the features reading.
 */
const linkVertexShader = /* glsl */ `
  uniform float uScanY;
  uniform float uSolid;

  varying float vFacing;
  varying float vSolid;

  const float SCAN_BAND = ${SCAN_BAND};

  void main() {
    vec3 worldNormal = normalize(mat3(modelMatrix) * normalize(position));
    vec3 worldPos = (modelMatrix * vec4(position, 1.0)).xyz;
    float facing = dot(worldNormal, normalize(cameraPosition - worldPos));
    vFacing = smoothstep(0.0, 0.55, facing);

    // Wireframe belongs to the particle reading of the head. Once the front has
    // turned a band of it to flesh, a mesh drawn over the skin is the single
    // fastest way to stop that skin looking like skin.
    vSolid = smoothstep(uScanY - SCAN_BAND, uScanY + SCAN_BAND, position.y)
           * uSolid;

    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const linkFragmentShader = /* glsl */ `
  uniform vec3 uColor;
  uniform float uOpacity;

  varying float vFacing;
  varying float vSolid;

  void main() {
    gl_FragColor =
      vec4(uColor, uOpacity * mix(0.02, 1.0, vFacing) * (1.0 - vSolid));
  }
`;

const dustVertexShader = /* glsl */ `
  uniform float uTime;
  uniform float uProjScale;

  attribute float aSeed;

  varying float vSeed;
  varying float vFade;

  void main() {
    vec3 p = position;
    p.x += cos(uTime * 0.09 + aSeed * 41.0) * 0.5;
    p.y += sin(uTime * 0.12 + aSeed * 31.0) * 0.4;

    vec4 mv = modelViewMatrix * vec4(p, 1.0);
    gl_Position = projectionMatrix * mv;

    // Nearer motes are the ones that sell parallax; the far wall of them would
    // just be a static grain over the whole frame, so it fades out.
    vFade = smoothstep(-15.0, -5.5, mv.z);
    vSeed = aSeed;
    // Against the projection, like the head - motes fixed in device pixels
    // would grow and shrink relative to everything else as the window resizes.
    gl_PointSize = max((0.9 + aSeed * 1.8) * uProjScale / -mv.z, 1.0);
  }
`;

const dustFragmentShader = /* glsl */ `
  uniform float uOpacity;
  uniform vec3 uColorA;
  uniform vec3 uColorB;
  uniform float uTime;

  varying float vSeed;
  varying float vFade;

  void main() {
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(c, c);
    if (r2 > 1.0) discard;

    float twinkle = 0.55 + 0.45 * sin(uTime * (0.6 + vSeed) + vSeed * 30.0);
    vec3 color = mix(uColorA, uColorB, vSeed);

    gl_FragColor = vec4(color, pow(1.0 - r2, 2.0) * vFade * twinkle * uOpacity);
  }
`;

/**
 * The intro plays for every visitor, including those with
 * `prefers-reduced-motion: reduce`. That is a deliberate product decision, not
 * an oversight - it overrides an explicit accessibility request, and the hero
 * copy in `app/page.tsx` is scheduled against the same choice. Revisit both
 * together, and note that a large share of Windows machines report this
 * preference simply because "Animation effects" is off in system settings.
 */
export function AtomAssembly() {
  const data = useSceneData();

  const groupRef = useRef<THREE.Group>(null);
  // Typed down to the concrete material so the per-frame opacity fades can go
  // through `mesh.material` - a ref - rather than mutating the memoised
  // material objects, which is a render-purity violation.
  const nucleiRef = useRef<AtomMesh<THREE.ShaderMaterial>>(null);
  const cagesRef = useRef<AtomMesh<THREE.ShaderMaterial>>(null);
  const ringsRef = useRef<AtomMesh<THREE.ShaderMaterial>>(null);
  const electronsRef = useRef<AtomMesh<THREE.ShaderMaterial>>(null);
  // The frame loop reaches the particle uniforms through this rather than
  // through the memo they were built in, for the same reason as the atom
  // materials above: mutating a value produced during render is a purity
  // violation the compiler will not let past. Writing to the glow material is
  // enough for both passes - they were built sharing the same uniform objects.
  const glowRef = useRef<
    THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>
  >(null);
  const linkMaterialRef = useRef<THREE.ShaderMaterial>(null);
  const dustMaterialRef = useRef<THREE.ShaderMaterial>(null);

  /** Accumulated idle spin, kept apart from the pointer offset so the two can
   *  be composed without the parallax being eaten by the accumulation. */
  const spinRef = useRef(0);
  const pointerTarget = useRef({ x: 0, y: 0 });
  const pointerCurrent = useRef({ x: 0, y: 0 });

  useEffect(() => {
    const onMove = (event: PointerEvent) => {
      pointerTarget.current.x = (event.clientX / window.innerWidth) * 2 - 1;
      pointerTarget.current.y = (event.clientY / window.innerHeight) * 2 - 1;
    };
    window.addEventListener("pointermove", onMove, { passive: true });
    return () => window.removeEventListener("pointermove", onMove);
  }, []);

  // --- Atom geometry and materials -----------------------------------------
  // Built imperatively rather than as JSX children because the instance count
  // has to go through `args`, and because the fades below mutate the materials
  // directly every frame.
  const atomGeometry = useMemo(() => {
    // A thicker tube than a diagram would use, because the ring shader paints
    // rails and ticks across the tube's width - at 0.013 there is no width to
    // paint on and the detail collapses to a line.
    const ring = new THREE.TorusGeometry(RING_RADIUS, 0.019, 10, 180);

    // Each ring instance carries its own electron's phase and speed, so the
    // comet is positioned entirely on the GPU. The alternative - a uniform per
    // ring - would mean 78 draw calls instead of one.
    const phases = new Float32Array(ATOM_COUNT * RING_COUNT);
    const speeds = new Float32Array(ATOM_COUNT * RING_COUNT);
    for (let a = 0; a < ATOM_COUNT; a += 1) {
      for (let r = 0; r < RING_COUNT; r += 1) {
        const index = a * RING_COUNT + r;
        phases[index] = data.electronPhase[index];
        speeds[index] = electronSpeed(r);
      }
    }
    ring.setAttribute("aPhase", new THREE.InstancedBufferAttribute(phases, 1));
    ring.setAttribute("aSpeed", new THREE.InstancedBufferAttribute(speeds, 1));

    return {
      nucleus: new THREE.IcosahedronGeometry(1, 4),
      // Deliberately low subdivision: the cage is drawn as wireframe, so the
      // subdivision level *is* the visible facet count. At detail 1 it reads as
      // a machined containment shell; higher and it turns back into a ball of
      // mesh.
      cage: new THREE.IcosahedronGeometry(1, 1),
      ring,
      electron: new THREE.IcosahedronGeometry(1, 2),
    };
  }, [data]);

  const atomMaterial = useMemo(
    () => ({
      nucleus: new THREE.ShaderMaterial({
        uniforms: {
          uTime: { value: 0 },
          uOpacity: { value: 0 },
          uChurn: { value: 0.5 },
          uPulseRate: { value: 3.1 },
          uCoreColor: { value: new THREE.Color("#ffffff") },
          uMidColor: { value: new THREE.Color("#4fe3ff") },
          uRimColor: { value: new THREE.Color("#7b6cff") },
        },
        vertexShader: plasmaVertexShader,
        fragmentShader: plasmaFragmentShader,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      }),
      cage: new THREE.ShaderMaterial({
        uniforms: {
          uTime: { value: 0 },
          uOpacity: { value: 0 },
          uColor: { value: new THREE.Color("#2ec8e6") },
          uHotColor: { value: new THREE.Color("#d8fbff") },
        },
        vertexShader: plasmaVertexShader,
        fragmentShader: cageFragmentShader,
        wireframe: true,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      }),
      ring: new THREE.ShaderMaterial({
        uniforms: {
          uTime: { value: 0 },
          uOpacity: { value: 0 },
          uTrackColor: { value: new THREE.Color("#12657a") },
          uTailColor: { value: new THREE.Color("#8b6cff") },
          uCometColor: { value: new THREE.Color("#e6feff") },
        },
        vertexShader: ringVertexShader,
        fragmentShader: ringFragmentShader,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        side: THREE.DoubleSide,
      }),
      // The same plasma shader as the nucleus, tuned down: no churn worth
      // resolving at this size, and a faster pulse so the electrons read as
      // the quick part of the mechanism.
      electron: new THREE.ShaderMaterial({
        uniforms: {
          uTime: { value: 0 },
          uOpacity: { value: 0 },
          uChurn: { value: 0 },
          uPulseRate: { value: 6.4 },
          uCoreColor: { value: new THREE.Color("#ffffff") },
          uMidColor: { value: new THREE.Color("#cfe0ff") },
          uRimColor: { value: new THREE.Color("#b9a5ff") },
        },
        vertexShader: plasmaVertexShader,
        fragmentShader: plasmaFragmentShader,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      }),
    }),
    [],
  );

  useEffect(
    () => () => {
      Object.values(atomGeometry).forEach((g) => g.dispose());
      Object.values(atomMaterial).forEach((m) => m.dispose());
    },
    [atomGeometry, atomMaterial],
  );

  /**
   * Orientation of ring `i`.
   *
   * The textbook atom mark is three ellipses whose long axes sit 60 degrees
   * apart in the picture plane. Each of those is a circle *tilted about* that
   * in-plane axis - not a circle whose normal points along it. Pointing the
   * normals into the picture plane instead renders all three rings edge-on, as
   * three straight lines.
   */
  const ringOrientation = useMemo(() => {
    // ~73 degrees: squashed enough to read as an orbit seen in perspective,
    // shallow enough not to collapse to a line.
    const TILT = 1.27;
    return Array.from({ length: RING_COUNT }, (_, i) => {
      const angle = (i * Math.PI) / RING_COUNT;
      const axis = new THREE.Vector3(Math.cos(angle), Math.sin(angle), 0);
      return new THREE.Quaternion().setFromAxisAngle(axis, TILT);
    });
  }, []);

  /**
   * Uniforms for the two particle passes.
   *
   * Everything both passes must agree on is one set of uniform objects shared
   * by reference, so the frame loop writes the time, the morph and the front's
   * height once and both materials see it. A second copy would be a second
   * chance for the two halves of the same head to disagree.
   *
   * What differs is only what the two halves *are*. The particle pass is a
   * cool-white ghost, exposed well down because it sums; the flesh pass is warm
   * skin at full exposure with the rim pulled back, because a hot cyan edge all
   * the way round a face is the look this is supposed to be leaving behind.
   */
  const particleUniforms = useMemo(() => {
    const shared = {
      uTime: { value: 0 },
      uMorph: { value: 0 },
      uSpread: { value: 0 },
      uDim: { value: 1 },
      uScanY: { value: SCAN_SPAN },
      uSolid: { value: 0 },
      uFleshDisc: { value: FLESH_DISC },
      uProjScale: { value: 14 },
      // Light directions live in view space so the fragment stage can shade
      // against gl_PointCoord without building a camera basis per pixel. They
      // are refreshed from the world-space rig every frame.
      uKeyDir: { value: new THREE.Vector3(0, 0, 1) },
      uFillDir: { value: new THREE.Vector3(0, 0, 1) },
      uRimDir: { value: new THREE.Vector3(0, 0, 1) },
    };

    // The rig's *directions* are shared - both halves of the same head must be
    // lit from the same places - but its colours are not. The particle half
    // wants the hard, contrasty key it has always had; skin wants a softer one,
    // with the fill and ambient brought up so the orbits read as sockets rather
    // than as holes. Two sets of colours, one set of directions.
    const keyLight = "#dff2ff";

    return {
      shared,
      glow: {
        ...shared,
        uFlesh: { value: 0 },
        uExposure: { value: 0.55 },
        uRimGain: { value: 1.55 },
        uFacet: { value: 0.38 },
        uRough: { value: 0.16 },
        uKeyColor: { value: new THREE.Color(keyLight).multiplyScalar(1.25) },
        uFillColor: { value: new THREE.Color("#6f7dff") },
        uAmbient: { value: new THREE.Color("#0b1c33") },
        uRimColor: { value: new THREE.Color("#22d3ee") },
        uChrome: { value: new THREE.Color("#20303a") },
        uTechGlow: { value: new THREE.Color("#39e6ff") },
        // The particle half predates the chrome and does not draw it: at this
        // size an implant is a handful of motes and reads as dirt.
        uTechGain: { value: 0 },
        // A cool near-white rather than a tinted skin: the colour in the
        // particle reading comes from the lights, and an already-cyan albedo
        // under a cyan rim collapses the whole head to one hue.
        uSkin: { value: new THREE.Color("#c8d8e6") },
        uDeep: { value: new THREE.Color("#2a1c2e") },
        uIris: { value: new THREE.Color("#0a2b3a") },
        uHair: { value: new THREE.Color("#20323f") },
        // The particle half is already grain: it is discrete motes summed
        // additively, so adding per-point tone variation on top only makes the
        // cloud noisier without making anything read as skin.
        uGrain: { value: 0 },
        // The particle half is additive and has no terminator to speak of.
        uWrap: { value: 0.05 },
        // A catchlight belongs on a wet surface. This half is not one.
        uCatch: { value: 0 },
        uFlight: { value: new THREE.Color("#bdf0ff") },
      },
      flesh: {
        ...shared,
        uFlesh: { value: 1 },
        // Opaque, so this is the final pixel rather than one of thousands
        // summed - it wants a normal exposure, with a little headroom left for
        // the specular to clip into.
        uExposure: { value: 0.92 },
        // Near zero, and this is the single biggest thing standing between
        // this pass and continuous skin.
        //
        // The flesh discs overlap about three and a half times over on the
        // face, so several land on every pixel and the depth test picks one
        // essentially at random. Bending each disc's normal by a tenth of a
        // radian across itself then gives neighbouring pixels visibly different
        // shading from the same smooth surface - which is the mottled, cracked,
        // sculpted-then-damaged texture, and why the features looked carved
        // rather than grown. Left at a trace, it is skin; at 0.13 it was rock.
        uFacet: { value: 0.022 },
        uRough: { value: 0.005 },
        // A softer key and a much stronger bounce than the particle half. The
        // orbits were going to near-black because a single hard key with a
        // token fill leaves anything turned away from it unlit, and on a face
        // the deepest such places are exactly the eye sockets.
        // The neon two-tone the look is built on: a cold key, the shadow side
        // filled with cyan rather than grey, and a hot magenta rim. Skin lit
        // this way stops being a portrait and becomes a face standing in a
        // street full of signs - and it is the lighting, not the geometry, that
        // does most of that work.
        // The key stays warm. A cold key over warm skin multiplies out to grey
        // and the face goes dead - the neon has to arrive as *edges*, from the
        // fill and the rim, with a practical warm source still doing the
        // modelling. That is how these scenes are actually lit: a sodium or
        // tungsten source on the face, and the signs behind it doing the rest.
        uKeyColor: { value: new THREE.Color("#ffddc4").multiplyScalar(1.05) },
        uFillColor: { value: new THREE.Color("#2f8fc4") },
        uAmbient: { value: new THREE.Color("#161a2e") },
        // Held low. Magenta is far brighter in the red channel than the cyan it
        // replaced, so the same gain that was invisible before speckles across
        // every steep patch of brow and nose.
        uRimColor: { value: new THREE.Color("#ff5a94") },
        uChrome: { value: new THREE.Color("#1b2730") },
        uTechGlow: { value: new THREE.Color("#3df0ff") },
        uTechGain: { value: 1 },
        // Almost off. The rim is a cyan light, and cyan added per-particle to
        // warm skin is the one artefact that kept this half from reading as
        // flesh - the fresnel that gates it is only a proxy for "at the edge",
        // and enough of the face passes it that the brows and the sides of the
        // nose came out stippled with teal. What is left is just enough to keep
        // the silhouette tied to the rest of the scene's palette.
        uRimGain: { value: 0.1 },
        // Real skin, warm, lit by a cool key. The warmth has to be in the
        // albedo: put it in the light instead and the eyes and the background
        // go warm with it.
        uSkin: { value: new THREE.Color("#c99a7e") },
        uDeep: { value: new THREE.Color("#4a2a24") },
        // A mid warm brown rather than the near-black it was. An iris only
        // reads as an iris if it is lighter than the pupil inside it, and at
        // #123846 it was not - which is why the eyes looked like two holes.
        uIris: { value: new THREE.Color("#6b4a33") },
        // Brow and lash. Never black: hair lit by anything at all is a dark
        // desaturated brown, and true black on a face reads as a hole in it.
        uHair: { value: new THREE.Color("#33221c") },
        // Per-point tone variation, standing in for pores. Enough to break the
        // lattice, not enough to read as noise - see the note at its use.
        uGrain: { value: 0.085 },
        uCatch: { value: 0.95 },
        uWrap: { value: 0.38 },
      },
    };
  }, []);

  /** One buffer, drawn twice. Built imperatively rather than as JSX children
   *  because both passes have to be the *same* geometry object - two
   *  declarative `<bufferGeometry>` blocks would upload 26000 points twice. */
  const particleGeometry = useMemo(() => {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      "position",
      new THREE.BufferAttribute(data.targets, 3),
    );
    geometry.setAttribute("aNormal", new THREE.BufferAttribute(data.normals, 3));
    geometry.setAttribute("aSource", new THREE.BufferAttribute(data.sources, 3));
    geometry.setAttribute("aDrift", new THREE.BufferAttribute(data.drifts, 3));
    geometry.setAttribute("aSeed", new THREE.BufferAttribute(data.seeds, 1));
    geometry.setAttribute("aCover", new THREE.BufferAttribute(data.covers, 1));
    geometry.setAttribute("aDelay", new THREE.BufferAttribute(data.delays, 1));
    geometry.setAttribute("aShape", new THREE.BufferAttribute(data.shapes, 4));
    geometry.setAttribute("aTissue", new THREE.BufferAttribute(data.tissue, 4));
    return geometry;
  }, [data]);

  const particleMaterial = useMemo(
    () => ({
      glow: new THREE.ShaderMaterial({
        uniforms: particleUniforms.glow,
        vertexShader: particleVertexShader,
        fragmentShader: glowFragmentShader,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      }),
      // Opaque and depth-writing: this is what makes the flesh half an actual
      // surface rather than a brighter cloud. Being opaque also puts it in the
      // renderer's opaque queue, which is drawn before every transparent
      // object - so it lays down the depth the motes are then tested against
      // without depending on render order at all.
      flesh: new THREE.ShaderMaterial({
        uniforms: particleUniforms.flesh,
        vertexShader: particleVertexShader,
        fragmentShader: fleshFragmentShader,
        transparent: false,
        depthWrite: true,
      }),
    }),
    [particleUniforms],
  );

  useEffect(
    () => () => {
      particleGeometry.dispose();
      particleMaterial.glow.dispose();
      particleMaterial.flesh.dispose();
    },
    [particleGeometry, particleMaterial],
  );

  const linkUniforms = useMemo(
    () => ({
      uColor: { value: new THREE.Color("#22d3ee") },
      uOpacity: { value: 0 },
      uScanY: { value: SCAN_SPAN },
      uSolid: { value: 0 },
    }),
    [],
  );

  const dustUniforms = useMemo(
    () => ({
      uTime: { value: 0 },
      uOpacity: { value: 0 },
      uProjScale: { value: 14 },
      uColorA: { value: new THREE.Color("#22d3ee") },
      uColorB: { value: new THREE.Color("#a78bfa") },
    }),
    [],
  );

  const scratch = useMemo(
    () => ({
      dummy: new THREE.Object3D(),
      position: new THREE.Vector3(),
      offset: new THREE.Vector3(),
      atomQuat: new THREE.Quaternion(),
      spinQuat: new THREE.Quaternion(),
      ringQuat: new THREE.Quaternion(),
      cageQuat: new THREE.Quaternion(),
      view: new THREE.Matrix4(),
      buffer: new THREE.Vector2(),
    }),
    [],
  );

  useFrame((state, delta) => {
    const t = state.clock.elapsedTime;

    const nuclei = nucleiRef.current;
    const cages = cagesRef.current;
    const rings = ringsRef.current;
    const electrons = electronsRef.current;
    const glow = glowRef.current;
    if (!nuclei || !cages || !rings || !electrons || !glow) return;

    const morph = beat(t, INTRO.morph);
    // Matches atom 0's flight, which is the one the earliest particles leave.
    const spread = easeOutCubic(
      progress(t, INTRO.multiply.start, INTRO.multiply.start + 0.75),
    );

    const {
      dummy,
      position,
      offset,
      atomQuat,
      spinQuat,
      ringQuat,
      cageQuat,
      view,
      buffer,
    } = scratch;

    // Point size against the projection. Read from the drawing buffer every
    // frame rather than at mount, so a window resize or a move to a display
    // with a different pixel ratio rescales the points with the head instead
    // of leaving them behind.
    state.gl.getDrawingBufferSize(buffer);
    const fov = (state.camera as THREE.PerspectiveCamera).fov ?? 45;
    const projScale =
      (POINT_UNIT * buffer.y) / (2 * Math.tan((fov * Math.PI) / 360));

    // The materialisation front, and how far it has been let loose. It stays
    // switched off until the intro has finished delivering the head - the
    // assembly is already one transformation, and two at once reads as neither.
    const scanY = scanHeight(t);
    const solid = smoothstep(SCAN_START, SCAN_START + 0.8, t);

    for (let a = 0; a < ATOM_COUNT; a += 1) {
      // Atom 0 leaves first and alone; the rest are fanned out behind it.
      const stagger = a === 0 ? 0 : 0.06 + (a / ATOM_COUNT) * 0.45;
      const flightRaw = progress(
        t,
        INTRO.multiply.start + stagger,
        INTRO.multiply.start + stagger + 0.75,
      );
      const flight = easeOutCubic(flightRaw);

      // Atom 0 fades up on its own beat. The others grow out of the division.
      const birth =
        a === 0 ? beat(t, INTRO.nucleus) : smoothstep(0, 0.22, flightRaw);

      const anchor = data.anchors[a];
      position.copy(anchor).multiplyScalar(flight);
      // Bow the flight path so the atoms burst apart rather than sliding out.
      position.addScaledVector(
        data.atomDrifts[a],
        Math.sin(flight * Math.PI) * 0.3,
      );

      const scale =
        birth * lerp(a === 0 ? HERO_SCALE : SPAWN_SCALE, LANDED_SCALE, flight);

      const spin = data.atomSpin[a];
      spinQuat.setFromAxisAngle(spin.axis, spin.phase + t * spin.rate);
      atomQuat.copy(data.atomTilt[a]).multiply(spinQuat);

      // A glowing node embedded in a real cheek is the fastest way to lose the
      // illusion, so each nucleus shrinks away as the front passes it. Done per
      // instance through the scale, which is already being written, rather than
      // through opacity, which is one uniform for all 26.
      const nucleusSolid = smoothstep(
        scanY - SCAN_BAND,
        scanY + SCAN_BAND,
        position.y,
      );

      dummy.position.copy(position);
      dummy.quaternion.copy(atomQuat);
      dummy.scale.setScalar(
        Math.max(scale * NUCLEUS_RATIO * (1 - nucleusSolid * solid), 1e-5),
      );
      dummy.updateMatrix();
      nuclei.setMatrixAt(a, dummy.matrix);

      // The cage counter-rotates against the atom's own spin. Two rotations in
      // opposite directions is what makes it read as a mechanism holding
      // something rather than as decoration glued to the nucleus.
      cageQuat.setFromAxisAngle(spin.axis, -(spin.phase + t * spin.rate) * 0.6);
      dummy.position.copy(position);
      dummy.quaternion.copy(cageQuat);
      dummy.scale.setScalar(Math.max(scale * CAGE_RATIO, 1e-5));
      dummy.updateMatrix();
      cages.setMatrixAt(a, dummy.matrix);

      for (let r = 0; r < RING_COUNT; r += 1) {
        const index = a * RING_COUNT + r;
        ringQuat.copy(atomQuat).multiply(ringOrientation[r]);

        dummy.position.copy(position);
        dummy.quaternion.copy(ringQuat);
        dummy.scale.setScalar(Math.max(scale, 1e-5));
        dummy.updateMatrix();
        rings.setMatrixAt(index, dummy.matrix);

        // The electron rides the ring it belongs to: a unit circle in the
        // torus's own XY plane, pushed through the same orientation. The ring
        // shader recomputes this same angle to place its comet, so the speed
        // comes from the shared helper rather than being written twice.
        const phi = data.electronPhase[index] + t * electronSpeed(r);
        offset
          .set(Math.cos(phi), Math.sin(phi), 0)
          .applyQuaternion(ringQuat)
          .multiplyScalar(scale * RING_RADIUS);

        dummy.position.copy(position).add(offset);
        dummy.quaternion.identity();
        dummy.scale.setScalar(Math.max(scale * ELECTRON_RATIO, 1e-5));
        dummy.updateMatrix();
        electrons.setMatrixAt(index, dummy.matrix);
      }
    }

    nuclei.instanceMatrix.needsUpdate = true;
    cages.instanceMatrix.needsUpdate = true;
    rings.instanceMatrix.needsUpdate = true;
    electrons.instanceMatrix.needsUpdate = true;

    // Rings draw in with the orbit beat and are gone shortly after the
    // particles take over the job of describing the shape.
    const ringIn = easeOutCubic(
      progress(t, INTRO.orbits.start, INTRO.orbits.start + 0.5),
    );
    const ringOut = 1 - progress(t, INTRO.morph.start, INTRO.morph.start + 0.9);

    rings.material.uniforms.uTime.value = t;
    rings.material.uniforms.uOpacity.value = ringIn * ringOut * 0.95;
    electrons.material.uniforms.uTime.value = t;
    electrons.material.uniforms.uOpacity.value = ringIn * ringOut;

    // The cage belongs to the single hero atom, not to the swarm. Twenty-six
    // wireframe shells scattered over the head is visual noise at 0.15 scale -
    // a mesh of facets over a mesh of points - so it leaves with the rings.
    cages.material.uniforms.uTime.value = t;
    cages.material.uniforms.uOpacity.value = ringIn * ringOut * 0.45;

    // Nuclei stay on as the hub nodes of the finished mesh, but drop well back:
    // 26 bright spheres scattered over a lit face out-shout the anatomy, and
    // the eye reads them as the subject instead of the face.
    nuclei.material.uniforms.uTime.value = t;
    nuclei.material.uniforms.uOpacity.value = lerp(1, 0.18, morph);

    // One write, both passes: the glow and flesh materials were built from the
    // same uniform objects for everything they have to agree on.
    const u = glow.material.uniforms;
    u.uTime.value = t;
    u.uMorph.value = morph;
    u.uSpread.value = spread;
    u.uScanY.value = scanY;
    u.uSolid.value = solid;
    u.uProjScale.value = projScale;
    // Recede once the copy lands so the headline has something to sit on.
    u.uDim.value = lerp(
      1,
      0.72,
      progress(t, INTRO.copy.start, INTRO.copy.start + 1),
    );

    if (linkMaterialRef.current) {
      const link = linkMaterialRef.current.uniforms;
      link.uOpacity.value = beat(t, INTRO.links) * 0.18;
      link.uScanY.value = scanY;
      link.uSolid.value = solid;
    }

    if (dustMaterialRef.current) {
      const u = dustMaterialRef.current.uniforms;
      u.uTime.value = t;
      u.uProjScale.value = projScale;
      // Held back until the atom has had the frame to itself.
      u.uOpacity.value = smoothstep(INTRO.orbits.start, INTRO.morph.end, t) * 0.5;
    }

    // Camera pushes out from the solo atom to frame the whole head. Taken off
    // the frame state rather than a captured `useThree` value so the loop is
    // not writing to anything it closed over during render.
    //
    // The pull-back leads the atoms rather than tracking them: it starts before
    // they divide and finishes as the last one lands. Timed to the morph
    // instead, the swarm reaches full spread while the camera is still close
    // and the outermost atoms sail off the top of the frame.
    const dolly = easeInOutCubic(
      progress(t, INTRO.multiply.start - 0.4, INTRO.multiply.end + 0.3),
    );
    state.camera.position.z = lerp(CAMERA_NEAR_Z, CAMERA_FAR_Z, dolly);
    state.camera.position.y = lerp(0, 0.08, dolly);
    state.camera.lookAt(0, 0, 0);

    // The rig, into view space, and only now that the camera has been moved.
    // `matrixWorldInverse` is refreshed by the renderer, not by us, so it is
    // rebuilt here rather than read - and this has to come after the dolly
    // above or the key light is always one frame behind the camera.
    state.camera.updateMatrixWorld();
    view.copy(state.camera.matrixWorld).invert();
    u.uKeyDir.value.copy(LIGHT_KEY).transformDirection(view);
    u.uFillDir.value.copy(LIGHT_FILL).transformDirection(view);
    u.uRimDir.value.copy(LIGHT_RIM).transformDirection(view);

    const group = groupRef.current;
    if (!group) return;

    // Ease the pointer rather than tracking it directly - raw pointer values
    // make the whole scene twitch.
    pointerCurrent.current.x = lerp(
      pointerCurrent.current.x,
      pointerTarget.current.x,
      1 - Math.pow(0.001, delta),
    );
    pointerCurrent.current.y = lerp(
      pointerCurrent.current.y,
      pointerTarget.current.y,
      1 - Math.pow(0.001, delta),
    );

    // An atom is a symbol and can spin freely. A face is a face: it has to keep
    // looking at the viewer, or the anatomy that was just so carefully cut
    // spends most of its time pointed at the back wall. So the free spin is
    // handed over to a slow left-right turn as the head resolves.
    spinRef.current += delta * 0.16 * (1 - morph);
    // Shallow on purpose: past about 15 degrees the features crowd into the
    // silhouette edge and stop reading as a face.
    const turn = lerp(spinRef.current, Math.sin(t * 0.16) * 0.24, morph);
    group.rotation.y = turn + pointerCurrent.current.x * 0.22;
    group.rotation.x =
      Math.sin(t * 0.3) * 0.07 * morph + pointerCurrent.current.y * 0.12;
  });

  return (
    <>
      <group ref={groupRef}>
        <instancedMesh
          ref={nucleiRef}
          args={[atomGeometry.nucleus, atomMaterial.nucleus, ATOM_COUNT]}
          frustumCulled={false}
        />
        <instancedMesh
          ref={cagesRef}
          args={[atomGeometry.cage, atomMaterial.cage, ATOM_COUNT]}
          frustumCulled={false}
        />
        <instancedMesh
          ref={ringsRef}
          args={[atomGeometry.ring, atomMaterial.ring, ATOM_COUNT * RING_COUNT]}
          frustumCulled={false}
        />
        <instancedMesh
          ref={electronsRef}
          args={[
            atomGeometry.electron,
            atomMaterial.electron,
            ATOM_COUNT * RING_COUNT,
          ]}
          frustumCulled={false}
        />

        {/* The flesh half first, so it lays down the depth the motes behind it
            are then tested against. */}
        <points
          args={[particleGeometry, particleMaterial.flesh]}
          renderOrder={0}
          frustumCulled={false}
        />
        <points
          ref={glowRef}
          args={[particleGeometry, particleMaterial.glow]}
          renderOrder={1}
          frustumCulled={false}
        />

        <lineSegments frustumCulled={false}>
          <bufferGeometry>
            <bufferAttribute
              attach="attributes-position"
              args={[data.links, 3]}
            />
          </bufferGeometry>
          <shaderMaterial
            ref={linkMaterialRef}
            uniforms={linkUniforms}
            vertexShader={linkVertexShader}
            fragmentShader={linkFragmentShader}
            transparent
            depthWrite={false}
            blending={THREE.AdditiveBlending}
          />
        </lineSegments>
      </group>

      {/* Outside the group: the motes are the volume the head turns inside, so
          they must not turn with it. */}
      <points frustumCulled={false}>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[data.dust, 3]} />
          <bufferAttribute
            attach="attributes-aSeed"
            args={[data.dustSeeds, 1]}
          />
        </bufferGeometry>
        <shaderMaterial
          ref={dustMaterialRef}
          uniforms={dustUniforms}
          vertexShader={dustVertexShader}
          fragmentShader={dustFragmentShader}
          transparent
          depthWrite={false}
          blending={THREE.AdditiveBlending}
        />
      </points>
    </>
  );
}
