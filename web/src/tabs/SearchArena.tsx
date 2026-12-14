import { useEffect, useMemo, useState } from "react";
import { api, errorMessage, isAbort, type Mode, type SearchResponse } from "../lib/api";
import { catLabel, MODE_LABEL, SERIES } from "../lib/format";
import { useDebounced } from "../lib/hooks";
import { SearchBox } from "../components/SearchBox";
import { LatencyBadge, ResultCard } from "../components/results";
import { Chip, cx, ErrorNote, Segmented, Toggle } from "../components/ui";

const SAMPLES: { q: string; kind: string; hint: string }[] = [
  { q: "raft leadr electon", kind: "typo", hint: "Levenshtein repairs leadr→leader, electon→election" },
  { q: "how can readers see a consistent view of rows without blocking concurrent writers", kind: "semantic", hint: "No keyword says MVCC — vectors find it anyway" },
  { q: "MVCC", kind: "acronym", hint: "Exact rare term: BM25's home turf" },
  { q: "tokio work stealng schedular", kind: "typo", hint: "Two typos in one query" },
  { q: "storage engine that turns random writes into sequential disk appends", kind: "semantic", hint: "Paraphrase of an LSM-tree" },
  { q: "reciprocal rank fusion", kind: "keyword", hint: "How this engine blends rankings" },
];

const KIND_STYLE: Record<string, string> = {
  typo: "text-warn",
  semantic: "text-vector",
  acronym: "text-bm25",
  keyword: "text-hybrid",
};

type Result = { primary: SearchResponse; baseline: SearchResponse | null; clientMs: number };

export function SearchArena({ query, setQuery, categories }: {
  query: string;
  setQuery: (q: string) => void;
  categories: string[];
}) {
  const [mode, setMode] = useState<Mode>("hybrid");
  const [alpha, setAlpha] = useState(0.5);
  const [category, setCategory] = useState<string | null>(null);
  const [compare, setCompare] = useState(false);
  const [result, setResult] = useState<Result | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const q = useDebounced(query.trim(), 220);
  const a = useDebounced(alpha, 120);

  useEffect(() => {
    if (!q) {
      setResult(null);
      setError(null);
      setLoading(false);
      return;
    }
    const ctrl = new AbortController();
    const started = performance.now();
    setLoading(true);
    // Compare mode always pits pure BM25 against Hybrid RRF at the current alpha.
    const primaryMode: Mode = compare ? "hybrid" : mode;
    Promise.all([
      api.search({ query: q, mode: primaryMode, alpha: a, category }, ctrl.signal),
      compare ? api.search({ query: q, mode: "bm25", alpha: 1, category }, ctrl.signal) : Promise.resolve(null),
    ])
      .then(([primary, baseline]) => {
        setResult({ primary, baseline, clientMs: performance.now() - started });
        setError(null);
      })
      .catch((e) => {
        if (!isAbort(e)) setError(errorMessage(e));
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoading(false);
      });
    return () => ctrl.abort();
  }, [q, mode, a, category, compare]);

  const facets = result?.primary.facets ?? {};
  const fuzzy = result?.primary.expanded_terms.filter((e) => e.expansions.length > 0) ?? [];
  const alphaActive = compare || mode === "hybrid";

  return (
    <div className="space-y-5">
      {/* Query + samples */}
      <div className="space-y-3">
        <SearchBox value={query} onChange={setQuery} busy={loading}
          placeholder="Search 5 technical domains — try a typo, an acronym, or a full question…" />
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-ink-500">Try</span>
          {SAMPLES.map((s) => (
            <button key={s.q} type="button" onClick={() => setQuery(s.q)} title={s.hint}
              className="group flex max-w-full items-center gap-1.5 rounded-lg border border-ink-700 bg-ink-900 px-2.5 py-1 text-xs text-ink-200 transition-colors hover:border-ink-500 hover:bg-ink-850">
              <span className={cx("font-mono text-[10px] uppercase", KIND_STYLE[s.kind])}>{s.kind}</span>
              <span className="truncate sm:max-w-72">{s.q}</span>
            </button>
          ))}
        </div>
      </div>

      {/* Controls */}
      <div className="grid gap-4 rounded-xl border border-ink-700 bg-ink-900 p-4 lg:grid-cols-[auto_1fr_auto] lg:items-center">
        <div className={cx(compare && "pointer-events-none opacity-40")} aria-disabled={compare}>
          <Segmented label="Ranking mode" value={mode} onChange={setMode} options={[
            { value: "bm25", label: "BM25", color: SERIES.bm25 },
            { value: "vector", label: "Vector", color: SERIES.vector },
            { value: "hybrid", label: "Hybrid RRF", color: SERIES.hybrid },
          ]} />
        </div>

        <div className={cx("flex items-center gap-3", !alphaActive && "opacity-40")}>
          <label htmlFor="alpha" className="shrink-0 text-xs font-medium text-ink-400">
            α <span className="font-mono text-ink-100 tabular-nums">{alpha.toFixed(2)}</span>
          </label>
          <span className="shrink-0 text-[10px] font-semibold uppercase text-vector">Vector</span>
          <input id="alpha" type="range" className="alpha w-full min-w-24" min={0} max={1} step={0.05}
            value={alpha} disabled={!alphaActive} onChange={(e) => setAlpha(Number(e.target.value))}
            aria-valuetext={`alpha ${alpha.toFixed(2)}: ${Math.round(alpha * 100)}% BM25, ${Math.round((1 - alpha) * 100)}% vector`} />
          <span className="shrink-0 text-[10px] font-semibold uppercase text-bm25">BM25</span>
        </div>

        <Toggle checked={compare} onChange={setCompare} label="Side-by-Side Compare (BM25 vs Hybrid)" />

        <div className="flex flex-wrap items-center gap-2 lg:col-span-3">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-ink-500">Category</span>
          <Chip active={category === null} onClick={() => setCategory(null)}>All</Chip>
          {categories.map((c) => (
            <Chip key={c} active={category === c} onClick={() => setCategory(category === c ? null : c)}
              count={result ? (facets[c] ?? 0) : undefined}>
              {catLabel(c)}
            </Chip>
          ))}
        </div>
      </div>

      {error && <ErrorNote>{error}</ErrorNote>}

      {/* Result meta */}
      {result && (
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2 text-xs text-ink-400">
            <span>
              <span className="font-mono text-ink-100 tabular-nums">{result.primary.total_hits}</span> hits for{" "}
              <span className="text-ink-100">“{result.primary.query}”</span>
            </span>
            {result.primary.mode_used !== result.primary.mode && (
              <span className="rounded bg-warn/15 px-1.5 py-0.5 text-[10px] text-ink-200"
                title="The engine fell back because no query vector or no lexical terms were available">
                fell back to {MODE_LABEL[result.primary.mode_used]}
              </span>
            )}
            {fuzzy.length > 0 && (
              <span className="flex flex-wrap items-center gap-1.5">
                <span className="text-ink-500">· fuzzy</span>
                {fuzzy.map((f) => (
                  <span key={f.query_term} className="rounded border border-warn/40 bg-warn/10 px-1.5 py-0.5 font-mono text-[10px] text-ink-200"
                    title={f.expansions.map((x) => `${x.term} (edit distance ${x.distance})`).join(", ")}>
                    <s className="text-ink-500">{f.query_term}</s> → {f.expansions[0]?.term}
                    <span className="text-ink-500"> d={f.expansions[0]?.distance}</span>
                  </span>
                ))}
              </span>
            )}
          </div>
          <LatencyBadge resp={result.primary} clientMs={result.clientMs} />
        </div>
      )}

      {/* Results */}
      {result && (compare && result.baseline ? (
        <CompareView bm25={result.baseline} hybrid={result.primary} />
      ) : (
        <ResultList resp={result.primary} />
      ))}

      {!result && !loading && !error && (
        <div className="rounded-xl border border-dashed border-ink-700 px-6 py-14 text-center text-sm text-ink-400">
          Type a query or pick a sample. Results update as you type: every keystroke round-trips through
          FastAPI → fastembed → the Rust engine.
        </div>
      )}
    </div>
  );
}

function maxBm25(resp: SearchResponse) {
  return Math.max(0, ...resp.hits.map((h) => h.bm25_score ?? 0));
}

function ResultList({ resp }: { resp: SearchResponse }) {
  const max = useMemo(() => maxBm25(resp), [resp]);
  if (!resp.hits.length) return <Empty />;
  return (
    <div className="space-y-2.5">
      {resp.hits.map((h, i) => <ResultCard key={h.id} hit={h} rank={i + 1} maxBm25={max} />)}
    </div>
  );
}

function CompareView({ bm25, hybrid }: { bm25: SearchResponse; hybrid: SearchResponse }) {
  const bmRank = useMemo(() => new Map(bm25.hits.map((h, i) => [h.id, i + 1])), [bm25]);
  const max = useMemo(() => Math.max(maxBm25(bm25), maxBm25(hybrid)), [bm25, hybrid]);
  const newcomers = hybrid.hits.filter((h) => !bmRank.has(h.id)).length;
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      {[
        { resp: bm25, label: "BM25 (lexical only)", color: SERIES.bm25, isHybrid: false },
        { resp: hybrid, label: `Hybrid RRF (α = ${hybrid.alpha.toFixed(2)})`, color: SERIES.hybrid, isHybrid: true },
      ].map(({ resp, label, color, isHybrid }) => (
        <div key={label} className="min-w-0 space-y-2.5">
          <div className="flex items-center justify-between rounded-lg border border-ink-700 bg-ink-900 px-3 py-2">
            <span className="flex items-center gap-2 text-xs font-semibold text-ink-100">
              <span className="h-2.5 w-2.5 rounded-sm" style={{ background: color }} />
              {label}
            </span>
            <span className="font-mono text-[11px] text-ink-400 tabular-nums">
              {isHybrid && newcomers > 0 && <span className="mr-2 text-ink-200">{newcomers} new</span>}
              engine {resp.took_us} µs
            </span>
          </div>
          {resp.hits.length === 0 ? <Empty /> : resp.hits.map((h, i) => {
            const prev = bmRank.get(h.id);
            return (
              <ResultCard key={h.id} hit={h} rank={i + 1} maxBm25={max} compact
                delta={isHybrid ? (prev == null ? "new" : prev - (i + 1)) : null} />
            );
          })}
        </div>
      ))}
    </div>
  );
}

function Empty() {
  return <div className="rounded-xl border border-dashed border-ink-700 px-6 py-10 text-center text-sm text-ink-400">No matching documents.</div>;
}
