import { randomUUID } from "node:crypto";
import {
  DeleteObjectCommand,
  GetObjectCommand,
  PutObjectCommand,
  S3Client,
} from "@aws-sdk/client-s3";
import { getSignedUrl } from "@aws-sdk/s3-request-presigner";
import { env } from "./env";

let cached: S3Client | null = null;

function client(): S3Client {
  if (cached) return cached;
  const e = env();
  cached = new S3Client({
    region: e.S3_REGION,
    endpoint: e.S3_ENDPOINT,
    forcePathStyle: e.S3_FORCE_PATH_STYLE,
    credentials: {
      accessKeyId: e.S3_ACCESS_KEY_ID,
      secretAccessKey: e.S3_SECRET_ACCESS_KEY,
    },
  });
  return cached;
}

/**
 * Storage keys are namespaced by user then job-scope so that a user's whole
 * footprint can be deleted with a single prefix scan (GDPR erasure, abuse
 * takedown), and so the lifecycle rule that expires intermediates can target
 * the "intermediate" path segment without touching finished outputs.
 */
export function buildKey(
  userId: string,
  scope: "uploads" | "intermediate" | "outputs" | "thumbnails",
  filename: string,
): string {
  const safe = filename.replace(/[^a-zA-Z0-9._-]/g, "_").slice(-80);
  return `${userId}/${scope}/${randomUUID()}-${safe}`;
}

/** Presigned PUT so the browser uploads large videos straight to storage, never through Next.js. */
export async function presignUpload(
  key: string,
  contentType: string,
  expiresInSeconds = 900,
): Promise<string> {
  const command = new PutObjectCommand({
    Bucket: env().S3_BUCKET,
    Key: key,
    ContentType: contentType,
  });
  return getSignedUrl(client(), command, { expiresIn: expiresInSeconds });
}

/** Presigned GET for playback/download of a finished video. */
export async function presignDownload(
  key: string,
  expiresInSeconds = 3600,
): Promise<string> {
  const command = new GetObjectCommand({
    Bucket: env().S3_BUCKET,
    Key: key,
  });
  return getSignedUrl(client(), command, { expiresIn: expiresInSeconds });
}

export async function deleteObject(key: string): Promise<void> {
  await client().send(
    new DeleteObjectCommand({ Bucket: env().S3_BUCKET, Key: key }),
  );
}

export const UPLOAD_LIMITS = {
  video: {
    maxBytes: 200 * 1024 * 1024, // 200 MB
    mimeTypes: ["video/mp4", "video/quicktime", "video/webm", "video/x-matroska"],
  },
  image: {
    maxBytes: 15 * 1024 * 1024, // 15 MB
    mimeTypes: ["image/jpeg", "image/png", "image/webp"],
  },
} as const;
