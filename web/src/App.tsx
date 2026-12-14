import { lazy, Suspense, useCallback, useEffect, useState } from "react";
import { api, API_URL, type Health, type Stats } from "./lib/api";
import { fmtBytes, fmtInt } from "./lib/format";
import { SearchArena } from "./tabs/SearchArena";
import { RagStudio } from "./tabs/RagStudio";
import { cx, Spinner } from "./components/ui";

// Recharts is only needed on the benchmarks tab: keep it out of the first paint.
const BenchmarksIngest = lazy(() => import("./tabs/BenchmarksIngest").then((m) => ({ default: m.BenchmarksIngest })));

type Tab = "search" | "rag" | "bench";
const TABS: { id: Tab; label: string; sub: string }[] = [
  { id: "search", label: "Hybrid Search Arena", sub: "BM25 · Vector · RRF" },
  { id: "rag", label: "Agentic RAG Studio", sub: "LangGraph trace" },
  { id: "bench", label: "Benchmarks & Ingest", sub: "Evals · live index" },
];

const DEFAULT_CATEGORIES = ["rust", "python", "distributed-systems", "databases", "ai-ml"];
const COLD_START_BANNER_MS = 1500;
const HEALTH_RETRY_MS = 2500;
const HEALTH_GIVE_UP_MS = 180_000; // Render free tier can take ~1 min to wake

type Conn = { state: "checking" | "ready" | "degraded" | "offline"; health: Health | null; since: number };

export default function App() {
  const [tab, setTab] = useState<Tab>("search");
  const [query, setQuery] = useState("");
  const [stats, setStats] = useState<Stats | null>(null);
  const [categories, setCategories] = useState<string[]>(DEFAULT_CATEGORIES);
  const [conn, setConn] = useState<Conn>({ state: "checking", health: null, since: Date.now() });
  const [slow, setSlow] = useState(false);
  const [attempt, setAttempt] = useState(0);

  const refreshStats = useCallback(() => {
    api.stats().then(setStats).catch(() => { /* header just keeps the last value */ });
  }, []);

  // Health probe: show the cold-start banner only if /health is slow (>1.5 s),
  // then keep polling until the engine reports ok, or give up after ~3 min.
  useEffect(() => {
    const ctrl = new AbortController();
    const started = Date.now();
    let retry: ReturnType<typeof setTimeout> | undefined;
    setSlow(false);
    setConn({ state: "checking", health: null, since: started });
    const slowTimer = setTimeout(() => setSlow(true), COLD_START_BANNER_MS);

    const probe = async () => {
      try {
        const h = await api.health(ctrl.signal);
        if (h.engine.status === "ok") {
          clearTimeout(slowTimer);
          setConn({ state: "ready", health: h, since: started });
          setSlow(false);
          return;
        }
        setConn({ state: "degraded", health: h, since: started });
      } catch {
        if (ctrl.signal.aborted) return;
      }
      // Not ready yet: the 1.5 s slowTimer (still armed) raises the banner.
      if (Date.now() - started > HEALTH_GIVE_UP_MS) {
        setConn((c) => ({ ...c, state: "offline" }));
        return;
      }
      retry = setTimeout(probe, HEALTH_RETRY_MS);
    };
    void probe();
    return () => {
      ctrl.abort();
      clearTimeout(slowTimer);
      clearTimeout(retry);
    };
  }, [attempt]);

  useEffect(() => {
    if (conn.state !== "ready") return;
    refreshStats();
    api.categories().then((r) => setCategories(r.categories)).catch(() => {});
  }, [conn.state, refreshStats]);

  const searchFor = (q: string) => {
    setQuery(q);
    setTab("search");
  };

  return (
    <div className="min-h-screen">
      <ColdStartBanner conn={conn} slow={slow} onRetry={() => setAttempt((a) => a + 1)} />

      <header className="sticky top-0 z-30 border-b border-ink-700 bg-ink-950/85 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-x-6 gap-y-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <img src="/favicon.svg" alt="" className="h-7 w-7" />
            <div>
              <h1 className="text-[15px] font-bold tracking-tight text-ink-100">SearchForge</h1>
              <p className="text-[11px] text-ink-500">From-scratch Rust hybrid search · agentic RAG</p>
            </div>
          </div>
          <CorpusStats stats={stats} conn={conn} />
        </div>
        <nav className="mx-auto max-w-7xl px-4 sm:px-6" aria-label="Workbench">
          <div role="tablist" className="-mb-px flex gap-1 overflow-x-auto scroll-thin">
            {TABS.map((t) => (
              <button key={t.id} id={`tab-${t.id}`} role="tab" type="button" aria-selected={tab === t.id} aria-controls={`panel-${t.id}`}
                onClick={() => setTab(t.id)}
                className={cx("shrink-0 border-b-2 px-4 pt-1 pb-2.5 text-left transition-colors focus-visible:outline-2 focus-visible:outline-accent",
                  tab === t.id ? "border-accent text-ink-100" : "border-transparent text-ink-400 hover:text-ink-200")}>
                <span className="block text-sm font-semibold">{t.label}</span>
                <span className="block text-[10px] text-ink-500">{t.sub}</span>
              </button>
            ))}
          </div>
        </nav>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {/* Panels stay mounted so each tab keeps its state when you switch away. */}
        <div id="panel-search" role="tabpanel" aria-labelledby="tab-search" hidden={tab !== "search"}>
          <SearchArena query={query} setQuery={setQuery} categories={categories} />
        </div>
        <div id="panel-rag" role="tabpanel" aria-labelledby="tab-rag" hidden={tab !== "rag"}>
          <RagStudio />
        </div>
        <div id="panel-bench" role="tabpanel" aria-labelledby="tab-bench" hidden={tab !== "bench"}>
          <Suspense fallback={<div className="flex items-center gap-2 text-sm text-ink-400"><Spinner /> Loading charts…</div>}>
            <BenchmarksIngest categories={categories} onIngested={refreshStats} onSearchDoc={searchFor} />
          </Suspense>
        </div>
      </main>

      <footer className="mx-auto max-w-7xl px-4 pb-8 text-[11px] text-ink-500 sm:px-6">
        API: <span className="font-mono">{API_URL || window.location.origin}</span>
        {" · "}BM25 k1=1.5 b=0.75 · RRF k=60 · bge-small-en-v1.5 (384-d)
      </footer>
    </div>
  );
}

function CorpusStats({ stats, conn }: { stats: Stats | null; conn: Conn }) {
  const dot = conn.state === "ready" ? "bg-good" : conn.state === "offline" ? "bg-bad" : "bg-warn animate-pulse";
  const status = conn.state === "ready" ? "Engine online" : conn.state === "offline" ? "Offline" : conn.state === "degraded" ? "Engine starting" : "Connecting";
  const items: { label: string; value: string; title?: string }[] = stats
    ? [
        { label: "Docs", value: fmtInt(stats.doc_count) },
        { label: "Vocab", value: fmtInt(stats.vocab_size), title: "Distinct terms in the inverted index" },
        { label: "Vectors", value: `${fmtInt(stats.vectors_stored)}×${stats.vector_dims}`, title: "L2-normalized embeddings" },
        { label: "User", value: `${stats.api.user_docs}/${stats.api.max_user_docs}`, title: "Live user-ingested docs" },
        { label: "Index RAM", value: fmtBytes(stats.approx_memory_bytes) },
        { label: "LLM", value: stats.api.llm_configured ? (stats.api.llm_model ?? "on") : "extractive", title: stats.api.llm_configured ? "OpenAI-compatible LLM configured" : "No LLM key: grounded extractive synthesis" },
      ]
    : [];
  return (
    <dl className="flex flex-wrap items-center gap-x-5 gap-y-1 text-xs">
      <div className="flex items-center gap-1.5">
        <span className={cx("h-2 w-2 rounded-full", dot)} aria-hidden />
        <dt className="sr-only">Status</dt>
        <dd className="text-ink-200">{status}</dd>
      </div>
      {items.map((i) => (
        <div key={i.label} className="flex items-baseline gap-1.5" title={i.title}>
          <dt className="text-ink-500">{i.label}</dt>
          <dd className="font-mono text-ink-100 tabular-nums">{i.value}</dd>
        </div>
      ))}
    </dl>
  );
}

function ColdStartBanner({ conn, slow, onRetry }: { conn: Conn; slow: boolean; onRetry: () => void }) {
  const [now, setNow] = useState(Date.now());
  const visible = conn.state === "offline" || (slow && conn.state !== "ready");
  useEffect(() => {
    if (!visible) return;
    setNow(Date.now());
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, [visible]);
  if (!visible) return null;

  if (conn.state === "offline") {
    return (
      <div role="alert" className="border-b border-bad/40 bg-bad/10 px-4 py-2.5 text-center text-sm text-ink-100">
        Can’t reach the SearchForge API at <span className="font-mono">{API_URL || "this origin"}</span>.{" "}
        <button type="button" onClick={onRetry} className="font-semibold text-accent hover:underline">Retry</button>
      </div>
    );
  }
  const secs = Math.max(0, Math.round((now - conn.since) / 1000));
  const seed = conn.health?.seed.status;
  return (
    <div role="status" className="border-b border-warn/40 bg-warn/10 px-4 py-2.5 text-center text-sm text-ink-100">
      <span className="inline-flex items-center gap-2">
        <Spinner className="border-warn/40 border-t-warn" />
        <span className="font-semibold">Waking Rust search engine…</span>
        <span className="text-ink-400">
          free-tier containers sleep when idle; this usually takes under a minute
          {seed && seed !== "skipped" ? ` · seed: ${seed}` : ""} · {secs}s
        </span>
      </span>
    </div>
  );
}
