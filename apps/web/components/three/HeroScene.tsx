"use client";

import { Suspense, useSyncExternalStore } from "react";
import { Canvas } from "@react-three/fiber";
import {
  Bloom,
  ChromaticAberration,
  EffectComposer,
  Noise,
  Vignette,
} from "@react-three/postprocessing";
import { AtomAssembly, CAMERA_NEAR_Z } from "./AtomAssembly";

/**
 * WebGL wrapper for the landing hero.
 *
 * The canvas must not exist during SSR (three.js touches `window` on init) and
 * must degrade rather than throw where WebGL is unavailable. Both conditions
 * are read through useSyncExternalStore instead of an effect + setState, which
 * keeps hydration in one pass rather than rendering, mounting, and re-rendering.
 */

const noopSubscribe = () => () => {};

/** False during SSR and the hydration pass, true afterwards. */
function useIsClient(): boolean {
  return useSyncExternalStore(
    noopSubscribe,
    () => true,
    () => false,
  );
}

// Probing for WebGL means creating a canvas, so the result is cached at module
// scope: the check runs once per page load no matter how often this re-renders.
let webglSupport: boolean | null = null;

function hasWebGL(): boolean {
  if (webglSupport !== null) return webglSupport;
  try {
    const canvas = document.createElement("canvas");
    webglSupport = Boolean(
      canvas.getContext("webgl2") ?? canvas.getContext("webgl"),
    );
  } catch {
    webglSupport = false;
  }
  return webglSupport;
}

function StaticBackdrop() {
  return (
    <div
      aria-hidden
      className="absolute inset-0 bg-[radial-gradient(circle_at_50%_45%,rgba(34,211,238,0.16),transparent_60%)]"
    />
  );
}

export function HeroScene() {
  const isClient = useIsClient();

  if (!isClient || !hasWebGL()) {
    return <StaticBackdrop />;
  }

  return (
    <div className="absolute inset-0" aria-hidden>
      <Canvas
        camera={{ position: [0, 0, CAMERA_NEAR_Z], fov: 45 }}
        // Cap DPR so Retina and 4K displays don't render several times the
        // pixels for what is a decorative background.
        dpr={[1, 2]}
        gl={{
          antialias: false, // The bloom pass resolves edges; MSAA on top is wasted fill.
          alpha: true,
          powerPreference: "high-performance",
        }}
        // Purely decorative: let clicks reach the copy and buttons above it.
        style={{ pointerEvents: "none" }}
      >
        <Suspense fallback={null}>
          <AtomAssembly />

          {/* The grade. Every pass here is load-bearing rather than a filter
              stack for its own sake, and the order matters: bloom before the
              lens artefacts, because a real lens fringes and grains the light
              it has already scattered.

              multisampling={0} because there is no MSAA buffer to resolve. */}
          <EffectComposer multisampling={0}>
            {/* Bloom does real work: the nuclei, electrons, and the specular
                catchlights on the eyes are sub-pixel bright geometry, and
                without a bleed pass they read as hard dots rather than as
                light. A low threshold and a wide mipmap blur also let the
                26000 separate face points fuse into something continuous,
                which is most of what makes the head read as a surface. */}
            <Bloom
              intensity={1.3}
              luminanceThreshold={0.08}
              luminanceSmoothing={0.4}
              radius={0.78}
              mipmapBlur
            />
            {/* Radial only: uniform fringing looks like a broken monitor,
                whereas fringing that grows toward the corners is what every
                real wide lens does and reads as a camera rather than a bug. */}
            <ChromaticAberration
              offset={[0.0006, 0.0009]}
              // `radialModulation` and `modulationOffset` are real settable
              // properties, but they are missing from this component's prop
              // type: the wrapper derives its props from the effect's options
              // object, and TypeScript collapses `Partial<Options | undefined>`
              // to `{}` because that constructor parameter is optional. So they
              // go on through the ref, which is typed as the effect itself.
              ref={(effect) => {
                if (!effect) return;
                effect.radialModulation = true;
                effect.modulationOffset = 0.35;
              }}
            />
            {/* Premultiplied, so the grain rides on lit pixels instead of
                lifting the black background into a grey haze. */}
            <Noise premultiply opacity={0.032} />
            <Vignette offset={0.24} darkness={0.72} />
          </EffectComposer>
        </Suspense>
      </Canvas>
    </div>
  );
}
