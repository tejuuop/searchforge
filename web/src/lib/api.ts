// Typed client for the SearchForge FastAPI service (api-py).
// Shapes mirror api-py/src/main.py, rag_graph.py, evals.py and engine-rs/src/index.rs.

/** `VITE_API_URL` with trailing slashes removed; empty = same origin. */
export const API_URL: string = (import.meta.env.VITE_API_URL ?? "").trim().replace(/\/+$/, "");

export type Mode = "bm25" | "vector" | "hybrid";

export interface Hit {
  id: string;
  title: string;
  category: string;
  tags: string[];
  year: number | null;
  score: number;
  bm25_score: number | null;
  bm25_rank: number | null;
  vector_score: number | null;
  vector_rank: number | null;
  rrf_score: number | null;
  matched_terms: string[];
  /** HTML-escaped excerpt with <mark> around matched words. */
  snippet: string;
}

export interface QueryExpansion {
  query_term: string;
  expansions: { term: string; distance: number }[];
}

export interface SearchResponse {
  query: string;
  mode: Mode;
  mode_used: Mode;
  alpha: number;
  category: string | null;
  total_hits: number;
  took_us: number;
  query_terms: string[];
  expanded_terms: QueryExpansion[];
  facets: Record<string, number>;
  hits: Hit[];
  timing: {
    total_ms: number;
    embed_ms: number;
    engine_roundtrip_ms: number;
    engine_took_us: number | null;
  };
}

export interface SearchParams {
  query: string;
  mode: Mode;
  alpha: number;
  top_k?: number;
  category?: string | null;
}

export interface Suggestion {
  text: string;
  term: string;
  doc_freq: number;
  /** 0 = prefix completion; 1-2 = Levenshtein typo correction. */
  distance: number;
}

export interface AutocompleteResponse {
  query: string;
  prefix: string;
  suggestions: Suggestion[];
  took_us: number;
}

export interface Health {
  status: "ok" | "degraded";
  engine: { status: "ok" | "unreachable"; docs?: number; error?: string };
  seed: { status: string; [k: string]: unknown };
  embedder_ready: boolean;
  llm_configured: boolean;
  user_docs: number;
}

export interface Stats {
  doc_count: number;
  vocab_size: number;
  autocomplete_words: number;
  vector_dims: number;
  vectors_stored: number;
  total_tokens: number;
  avg_doc_len: number;
  approx_memory_bytes: number;
  categories: Record<string, number>;
  max_docs: number;
  api: {
    user_docs: number;
    max_user_docs: number;
    embed_model: string;
    llm_configured: boolean;
    llm_model: string | null;
  };
}

export interface TraceStep {
  node: "retrieve" | "grade_relevance" | "rewrite_query" | "generate_cited_answer";
  duration_ms: number;
  detail: Record<string, unknown>;
}

export interface Citation {
  index: number;
  id: string;
  title: string;
  category: string;
  score: number | null;
  snippet: string;
  cited: boolean;
}

export interface RagResponse {
  question: string;
  answer: string;
  citations: Citation[];
  trace: TraceStep[];
  rewritten_query: string | null;
  mode: "llm" | "extractive" | "no_context";
  confidence: number | null;
  retrievals: number;
  total_ms: number;
}

export interface ModeMetrics {
  mrr: number;
  recall_at_5: number;
  precision_at_5: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  p95_engine_us: number;
}

export interface EvalReport {
  generated_at: string;
  num_queries: number;
  k: number;
  modes: Record<Mode, ModeMetrics>;
  by_kind: Record<string, Record<Mode, ModeMetrics>>;
  duration_ms: number;
  cached: boolean;
}

export interface IngestBody {
  title: string;
  content: string;
  category: string;
}

export interface IngestResponse {
  id: string;
  indexed: boolean;
  user_docs: number;
  max_user_docs: number;
  total_docs: number | null;
  embed_ms: number;
  engine_took_us: number | null;
}

export class ApiError extends Error {
  readonly status: number;
  readonly retryAfterS: number | null;
  constructor(message: string, status: number, retryAfterS: number | null = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.retryAfterS = retryAfterS;
  }
}

/** FastAPI errors are `{detail: string}` or `{detail: [{msg, loc}]}` for validation. */
function describeDetail(detail: unknown): string | null {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    const msgs = detail
      .map((d) => (d && typeof d === "object" && "msg" in d ? String((d as { msg: unknown }).msg) : null))
      .filter(Boolean);
    return msgs.length ? msgs.join("; ") : null;
  }
  return null;
}

async function request<T>(path: string, init: RequestInit & { timeoutMs?: number } = {}): Promise<T> {
  const { timeoutMs = 30_000, signal, ...rest } = init;
  const timeout = AbortSignal.timeout(timeoutMs);
  const combined = signal ? AbortSignal.any([signal, timeout]) : timeout;
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, {
      ...rest,
      signal: combined,
      headers: rest.body ? { "Content-Type": "application/json", ...rest.headers } : rest.headers,
    });
  } catch (e) {
    if (signal?.aborted) throw e; // caller cancelled: let it propagate untouched
    if (timeout.aborted) throw new ApiError("Request timed out", 0);
    throw new ApiError("Cannot reach the SearchForge API", 0);
  }
  if (!res.ok) {
    let message = `${res.status} ${res.statusText}`;
    try {
      const body: unknown = await res.json();
      const detail = body && typeof body === "object" ? describeDetail((body as { detail?: unknown }).detail) : null;
      if (detail) message = detail;
    } catch {
      /* non-JSON error body */
    }
    const ra = res.headers.get("Retry-After");
    throw new ApiError(message, res.status, ra ? Number(ra) || null : null);
  }
  return (await res.json()) as T;
}

export const api = {
  health: (signal?: AbortSignal) => request<Health>("/health", { signal, timeoutMs: 60_000 }),
  stats: () => request<Stats>("/api/stats"),
  categories: () => request<{ categories: string[] }>("/api/categories"),
  autocomplete: (q: string, signal?: AbortSignal) =>
    request<AutocompleteResponse>(`/api/autocomplete?q=${encodeURIComponent(q)}&limit=8`, { signal, timeoutMs: 5_000 }),
  search: (p: SearchParams, signal?: AbortSignal) =>
    request<SearchResponse>("/api/search", {
      method: "POST",
      signal,
      body: JSON.stringify({ top_k: 10, ...p, category: p.category || undefined }),
    }),
  rag: (question: string) =>
    request<RagResponse>("/api/rag", { method: "POST", body: JSON.stringify({ question }), timeoutMs: 90_000 }),
  evals: (refresh: boolean) => request<EvalReport>(`/api/evals/run?refresh=${refresh}`, { timeoutMs: 120_000 }),
  ingest: (body: IngestBody) =>
    request<IngestResponse>("/api/ingest", { method: "POST", body: JSON.stringify(body), timeoutMs: 60_000 }),
};

export function errorMessage(e: unknown): string {
  if (e instanceof ApiError) {
    if (e.status === 429) return `Rate limited — try again in ${e.retryAfterS ?? 60}s.`;
    return e.message;
  }
  return e instanceof Error ? e.message : String(e);
}

export const isAbort = (e: unknown): boolean => e instanceof DOMException && e.name === "AbortError";
