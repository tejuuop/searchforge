import type { Hit, SearchResponse } from "../lib/api";
import { fmtMs, fmtUs, RRF_MAX, SERIES } from "../lib/format";
import { highlightTerms, Snippet } from "../lib/highlight";
import { CategoryTag, cx } from "./ui";

/** Rust engine time vs. the whole server pipeline (embed + HTTP hop + engine) vs. browser RTT. */
export function LatencyBadge({ resp, clientMs }: { resp: SearchResponse; clientMs: number | null }) {
  const t = resp.timing;
  const engineUs = t.engine_took_us ?? resp.took_us;
  return (
    <div className="inline-flex items-stretch overflow-hidden rounded-lg border border-ink-700 text-xs" aria-label="Latency breakdown">
      <div className="flex items-center gap-1.5 bg-hybrid/10 px-2.5 py-1" title="Time spent inside engine-rs: tokenize, posting-list scan, BM25, cosine, RRF">
        <span className="font-semibold text-ink-200">Rust Engine</span>
        <span className="font-mono font-semibold text-ink-100 tabular-nums">{fmtUs(engineUs)}</span>
      </div>
      <div className="flex items-center gap-1.5 border-l border-ink-700 bg-ink-850 px-2.5 py-1" title="FastAPI end-to-end: query embedding (bge-small ONNX) + HTTP hop + engine">
        <span className="font-semibold text-ink-400">Total Pipeline</span>
        <span className="font-mono text-ink-100 tabular-nums">{fmtMs(t.total_ms)}</span>
      </div>
      {t.embed_ms > 0 && (
        <div className="hidden items-center gap-1.5 border-l border-ink-700 px-2.5 py-1 sm:flex" title="Query embedding time inside the pipeline">
          <span className="text-ink-500">embed</span>
          <span className="font-mono text-ink-400 tabular-nums">{fmtMs(t.embed_ms)}</span>
        </div>
      )}
      {clientMs != null && (
        <div className="hidden items-center gap-1.5 border-l border-ink-700 px-2.5 py-1 md:flex" title="Browser round trip including network">
          <span className="text-ink-500">RTT</span>
          <span className="font-mono text-ink-400 tabular-nums">{fmtMs(clientMs)}</span>
        </div>
      )}
    </div>
  );
}

function Bar({ label, color, frac, value, rank, absent }: {
  label: string;
  color: string;
  frac: number;
  value: string;
  rank?: number | null;
  absent?: boolean;
}) {
  const pct = Math.max(0, Math.min(1, frac)) * 100;
  return (
    <div className="grid grid-cols-[3.25rem_1fr_4.5rem] items-center gap-2 text-[11px]">
      <span className="flex items-center gap-1.5 font-medium text-ink-400">
        <span className="h-2 w-2 rounded-sm" style={{ background: color }} />
        {label}
      </span>
      <div className="h-1.5 overflow-hidden rounded-full bg-ink-800" role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(pct)}>
        {!absent && <div className="h-full rounded-full transition-[width] duration-300" style={{ width: `${pct}%`, background: color }} />}
      </div>
      <span className="text-right font-mono text-ink-200 tabular-nums">
        {absent ? <span className="text-ink-500">—</span> : value}
        {rank != null && <span className="ml-1 text-ink-500">#{rank}</span>}
      </span>
    </div>
  );
}

/**
 * Per-result score breakdown. BM25 is scaled to the best BM25 score in the
 * result set (BM25 is unbounded); cosine is already in [0,1]; RRF is scaled to
 * its theoretical max 1/(k+1) — rank #1 in every fused list.
 */
export function ScoreBars({ hit, maxBm25 }: { hit: Hit; maxBm25: number }) {
  return (
    <div className="space-y-1">
      <Bar label="BM25" color={SERIES.bm25} frac={hit.bm25_score != null && maxBm25 > 0 ? hit.bm25_score / maxBm25 : 0}
        value={hit.bm25_score?.toFixed(2) ?? ""} rank={hit.bm25_rank} absent={hit.bm25_score == null} />
      <Bar label="Vector" color={SERIES.vector} frac={hit.vector_score ?? 0}
        value={hit.vector_score?.toFixed(3) ?? ""} rank={hit.vector_rank} absent={hit.vector_score == null} />
      <Bar label="RRF" color={SERIES.hybrid} frac={hit.rrf_score != null ? hit.rrf_score / RRF_MAX : 0}
        value={hit.rrf_score != null ? (hit.rrf_score * 1000).toFixed(2) + "‰" : ""} absent={hit.rrf_score == null} />
    </div>
  );
}

export function ResultCard({ hit, rank, maxBm25, delta, compact }: {
  hit: Hit;
  rank: number;
  maxBm25: number;
  /** Rank movement vs. a baseline list: positive = moved up; "new" = absent from baseline. */
  delta?: number | "new" | null;
  compact?: boolean;
}) {
  return (
    <article className="group rounded-xl border border-ink-700 bg-ink-900 p-4 transition-colors hover:border-ink-500">
      <div className="flex items-start gap-3">
        <span className="mt-0.5 font-mono text-xs text-ink-500 tabular-nums">{String(rank).padStart(2, "0")}</span>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-sm font-semibold text-ink-100">{highlightTerms(hit.title, hit.matched_terms)}</h3>
            <CategoryTag category={hit.category} />
            {delta != null && <RankDelta delta={delta} />}
          </div>
          <p className={cx("mt-1.5 text-[13px] leading-relaxed text-ink-400", compact && "line-clamp-3")}>
            <Snippet html={hit.snippet} />
          </p>
          <div className={cx("mt-3 grid gap-3", !compact && "sm:grid-cols-[1fr_auto]")}>
            <ScoreBars hit={hit} maxBm25={maxBm25} />
            {!compact && hit.matched_terms.length > 0 && (
              <div className="flex flex-wrap content-start gap-1 sm:max-w-48 sm:justify-end">
                {hit.matched_terms.map((t) => (
                  <span key={t} className="rounded bg-warn/15 px-1.5 py-0.5 font-mono text-[10px] text-[#ffe2a8]">{t}</span>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </article>
  );
}

function RankDelta({ delta }: { delta: number | "new" }) {
  if (delta === "new")
    return <span className="rounded bg-hybrid/20 px-1.5 py-0.5 text-[10px] font-semibold text-ink-100" title="Not in BM25 top results — surfaced by semantic retrieval">NEW ★</span>;
  if (delta === 0) return <span className="text-[10px] text-ink-500" title="Same rank as BM25">= </span>;
  const up = delta > 0;
  return (
    <span className={cx("rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold", up ? "bg-good/15 text-ink-100" : "bg-bad/15 text-ink-200")}
      title={`${up ? "Up" : "Down"} ${Math.abs(delta)} vs. BM25`}>
      {up ? "▲" : "▼"} {Math.abs(delta)}
    </span>
  );
}
