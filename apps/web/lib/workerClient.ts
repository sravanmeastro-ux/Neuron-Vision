import { env } from "./env";

/**
 * The worker could not be reached at all - connection refused, DNS failure,
 * or the request timed out. There is no HTTP response to reason about; from
 * here the worker might as well not exist. Callers that fall back to handling
 * a job locally (see the cancel route) should only do that for this error.
 */
export class WorkerUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "WorkerUnavailableError";
  }
}

/**
 * The worker was reached and responded, but rejected the request - a 404, a
 * 409 because the job already finished, etc. This is the worker correctly
 * doing its job, not an outage. Conflating this with WorkerUnavailableError
 * was a real bug: a job that raced to DONE/FAILED between this app's status
 * check and the worker call would get its terminal status silently
 * overwritten back to CANCELLED by the "worker is down" fallback path.
 */
export class WorkerResponseError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
    this.name = "WorkerResponseError";
  }
}

interface EnqueueResponse {
  jobId: string;
  queuePosition: number;
}

async function workerFetch<T>(
  path: string,
  init: RequestInit & { timeoutMs?: number } = {},
): Promise<T> {
  const { timeoutMs = 10_000, ...rest } = init;
  const e = env();

  // The worker lives on a GPU box that may be busy or rebooting; without an
  // explicit abort a hung TCP connect would stall the whole request handler.
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  let res: Response;
  try {
    res = await fetch(`${e.WORKER_BASE_URL}${path}`, {
      ...rest,
      signal: controller.signal,
      headers: {
        "content-type": "application/json",
        authorization: `Bearer ${e.WORKER_INTERNAL_TOKEN}`,
        ...rest.headers,
      },
      cache: "no-store",
    });
  } catch (err) {
    // fetch() itself threw: no response was ever received. This is the only
    // branch that means "unreachable."
    throw new WorkerUnavailableError(
      err instanceof Error ? err.message : "Worker unreachable",
    );
  } finally {
    clearTimeout(timer);
  }

  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new WorkerResponseError(
      res.status,
      body.slice(0, 300) || `Worker responded ${res.status}`,
    );
  }

  return (await res.json()) as T;
}

/**
 * Hand a job to the GPU worker. The job row must already exist in Postgres in
 * QUEUED state - the worker only receives the id and reads everything else from
 * the database itself, so a lost enqueue call can be recovered by re-enqueuing
 * without any payload reconstruction.
 */
export async function enqueueJob(jobId: string): Promise<EnqueueResponse> {
  return workerFetch<EnqueueResponse>("/jobs", {
    method: "POST",
    body: JSON.stringify({ jobId }),
  });
}

export async function cancelJob(jobId: string): Promise<void> {
  await workerFetch(`/jobs/${jobId}/cancel`, { method: "POST" });
}

export interface WorkerHealth {
  status: "ok" | "degraded";
  gpu: {
    available: boolean;
    name: string | null;
    totalMemoryMb: number | null;
    usedMemoryMb: number | null;
  };
  queueDepth: number;
  loadedModel: string | null;
}

export async function workerHealth(): Promise<WorkerHealth> {
  return workerFetch<WorkerHealth>("/health", { timeoutMs: 4_000 });
}
