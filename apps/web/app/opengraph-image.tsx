import { ImageResponse } from "next/og";

/**
 * The social preview card.
 *
 * Drawn at request time by Next's OG renderer rather than shipped as a PNG, so
 * it stays in step with the brand without anyone having to remember to
 * re-export an image. It cannot use the 3D hero - the OG renderer has no WebGL -
 * so it uses the palette and the mark instead, which is what survives being
 * shown at thumbnail size in a chat window anyway.
 */

export const alt = "NeuronVision — AI video generation";
export const size = { width: 1200, height: 630 };
export const contentType = "image/png";

export default async function Image() {
  return new ImageResponse(
    (
      <div
        style={{
          width: "100%",
          height: "100%",
          display: "flex",
          flexDirection: "column",
          justifyContent: "space-between",
          background: "#05060a",
          padding: 72,
          // The hero's cyan-to-violet, as a soft off-centre glow rather than a
          // banded linear gradient - a hard gradient across 1200px is the most
          // recognisable "generated card" tell there is.
          backgroundImage:
            "radial-gradient(900px 500px at 78% 18%, rgba(34,211,238,0.20), transparent 62%), radial-gradient(700px 460px at 12% 92%, rgba(167,139,250,0.18), transparent 60%)",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 18 }}>
          <div
            style={{
              width: 52,
              height: 52,
              borderRadius: 14,
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              background: "linear-gradient(135deg, #22d3ee, #a78bfa)",
              color: "#05060a",
              fontSize: 30,
              fontWeight: 700,
            }}
          >
            N
          </div>
          <div style={{ color: "#e8eaf2", fontSize: 30, fontWeight: 600 }}>
            NeuronVision
          </div>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 22 }}>
          <div
            style={{
              color: "#e8eaf2",
              fontSize: 78,
              fontWeight: 700,
              lineHeight: 1.06,
              letterSpacing: -2.5,
              maxWidth: 900,
            }}
          >
            Describe it. Watch it happen.
          </div>
          <div style={{ color: "#8b93a7", fontSize: 30, maxWidth: 820 }}>
            Prompt-to-video on dedicated GPUs. Attach an image to set the
            opening frame, or generate from text alone.
          </div>
        </div>
      </div>
    ),
    size,
  );
}
