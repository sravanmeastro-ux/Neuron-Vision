import { NextResponse } from "next/server";
import { z } from "zod";
import { AssetKind } from "@prisma/client";
import { currentUser } from "@/lib/auth";
import { prisma } from "@/lib/db";
import { buildKey, presignUpload, UPLOAD_LIMITS } from "@/lib/storage";

const bodySchema = z.object({
  kind: z.enum(["video", "image"]),
  filename: z.string().min(1).max(255),
  contentType: z.string().min(1),
  sizeBytes: z.number().int().positive(),
});

/**
 * Issue a presigned PUT so the browser uploads directly to object storage.
 *
 * The Asset row is created here, before the bytes exist, so the client can
 * reference it by id when submitting the job. An upload the user abandons
 * leaves an orphan row pointing at a nonexistent object - the worker treats a
 * missing object as a permanent failure, and a cleanup job can sweep Assets
 * that are older than a day and unreferenced by any Job.
 */
export async function POST(request: Request) {
  const user = await currentUser();

  const parsed = bodySchema.safeParse(await request.json().catch(() => null));
  if (!parsed.success) {
    return NextResponse.json(
      { error: "Invalid request", issues: parsed.error.issues },
      { status: 400 },
    );
  }

  const { kind, filename, contentType, sizeBytes } = parsed.data;
  const limits = UPLOAD_LIMITS[kind];

  if (!(limits.mimeTypes as readonly string[]).includes(contentType)) {
    return NextResponse.json(
      {
        error: `Unsupported ${kind} format. Allowed: ${limits.mimeTypes.join(", ")}`,
      },
      { status: 415 },
    );
  }

  if (sizeBytes > limits.maxBytes) {
    return NextResponse.json(
      {
        error: `File too large. Max ${Math.round(limits.maxBytes / 1024 / 1024)} MB.`,
      },
      { status: 413 },
    );
  }

  const key = buildKey(user.id, "uploads", filename);

  const asset = await prisma.asset.create({
    data: {
      userId: user.id,
      kind: kind === "video" ? AssetKind.UPLOAD_VIDEO : AssetKind.UPLOAD_IMAGE,
      storageKey: key,
      mimeType: contentType,
      sizeBytes,
    },
  });

  const uploadUrl = await presignUpload(key, contentType);

  return NextResponse.json({ assetId: asset.id, uploadUrl });
}
