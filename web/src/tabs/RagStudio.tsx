import { useRef, useState, type FormEvent, type ReactNode } from "react";
import { api, errorMessage, type Citation, type RagResponse, type TraceStep } from "../lib/api";
import { fmtMs, fmtUs } from "../lib/format";
import { Snippet } from "../lib/highlight";
import { CategoryTag, cx, ErrorNote, Panel, Spinner } from "../components/ui";

const SAMPLES = [
  "How does Raft elect a leader, and what happens when the leader crashes?",
  "Why combine BM25 with dense vectors using reciprocal rank fusion?",
  "How does MVCC let readers avoid blocking writers?",
  "explain the borow chekcer",
  "When should I pick an LSM-tree over a B-tree storage engine?",
];

const STAGES: { node: TraceStep["node"]; label: string; optional?: boolean }[] = [
  { node: "retrieve", label: "Retrieve" },
  { node: "grade_relevance", label: "Grade Relevance" },
  { node: "rewrite_query", label: "Rewrite Query", optional: true },
  { node: "generate_cited_answer", label: "Generate" },
];
const STAGE_LABEL = Object.fromEntries(STAGES.map((s) => [s.node, s.label])) as Record<TraceStep["node"], string>;

const MODE_INFO: Record<RagResponse["mode"], { label: string; tone: string }> = {
  llm: { label: "LLM synthesis", tone: "border-hybrid/50 bg-hybrid/10" },
  extractive: { label: "Extractive fallback ($0)", tone: "border-bm25/50 bg-bm25/10" },
  no_context: { label: "Declined: no grounding", tone: "border-warn/50 bg-warn/10" },
};

export function RagStudio() {
  const [question, setQuestion] = useState("");
  const [result, setResult] = useState<RagResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [focus, setFocus] = useState<{ index: number; nonce: number } | null>(null);
  const sourceRefs = useRef(new Map<number, HTMLElement>());

  const ask = async (q: string) => {
    const text = q.trim();
    if (text.length < 3 || loading) return;
    setQuestion(text);
    setLoading(true);
    setError(null);
    setFocus(null);
    try {
      setResult(await api.rag(text));
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setLoading(false);
    }
  };

  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    void ask(question);
  };

  const jumpTo = (index: number) => {
    setFocus({ index, nonce: Date.now() });
    sourceRefs.current.get(index)?.scrollIntoView({ behavior: "smooth", block: "center" });
  };

  return (
    <div className="space-y-5">
      <form onSubmit={onSubmit} className="space-y-3">
        <div className="flex gap-2">
          <input
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask an architecture question about Rust, Python, distributed systems, databases or AI/ML…"
            maxLength={500}
            className="min-w-0 flex-1 rounded-xl border border-ink-700 bg-ink-950 px-4 py-3 text-base text-ink-100 placeholder:text-ink-500 focus:border-accent/70 focus:outline-none focus:ring-2 focus:ring-accent/20"
          />
          <button type="submit" disabled={loading || question.trim().length < 3}
            className="flex shrink-0 items-center gap-2 rounded-xl bg-accent px-5 text-sm font-semibold text-ink-950 transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40">
            {loading ? <Spinner className="border-ink-950/30 border-t-ink-950" /> : null}
            {loading ? "Running graph" : "Ask"}
          </button>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-ink-500">Samples</span>
          {SAMPLES.map((s) => (
            <button key={s} type="button" disabled={loading} onClick={() => void ask(s)}
              className="rounded-lg border border-ink-700 bg-ink-900 px-2.5 py-1 text-left text-xs text-ink-200 transition-colors hover:border-ink-500 hover:bg-ink-850 disabled:opacity-50">
              {s}
            </button>
          ))}
        </div>
        <p className="text-[11px] text-ink-500">Rate limit: 5 questions / minute per IP.</p>
      </form>

      {error && <ErrorNote>{error}</ErrorNote>}

      <div className="grid gap-5 lg:grid-cols-[minmax(0,22rem)_minmax(0,1fr)]">
        <Panel title="LangGraph Execution Trace"
          right={result && <span className="font-mono text-[11px] text-ink-400 tabular-nums">{fmtMs(result.total_ms)} total</span>}>
          {loading ? <PendingTrace /> : result ? <Trace result={result} /> : (
            <p className="text-sm text-ink-400">
              Each question runs a 4-node state machine. The grader can send it back through a query rewrite once before generating.
            </p>
          )}
        </Panel>

        <div className="min-w-0 space-y-5">
          <Panel title="Grounded Answer" right={result && (
            <span className={cx("rounded-md border px-2 py-0.5 text-[11px] font-medium text-ink-100", MODE_INFO[result.mode].tone)}>
              {MODE_INFO[result.mode].label}
            </span>
          )}>
            {loading ? (
              <div className="space-y-2" aria-busy>
                {[92, 100, 76].map((w) => <div key={w} className="h-3.5 animate-pulse rounded bg-ink-800" style={{ width: `${w}%` }} />)}
              </div>
            ) : result ? (
              <>
                {result.rewritten_query && (
                  <div className="mb-3 rounded-lg border border-warn/30 bg-warn/5 px-3 py-2 text-xs">
                    <span className="font-semibold text-ink-200">Query rewritten → </span>
                    <span className="font-mono text-ink-100">{result.rewritten_query}</span>
                  </div>
                )}
                <Answer text={result.answer} max={result.citations.length} onCite={jumpTo} active={focus?.index ?? null} />
              </>
            ) : (
              <p className="text-sm text-ink-400">Answers cite their sources inline. Click a <CitePillStatic n={1} /> pill to jump to the exact chunk.</p>
            )}
          </Panel>

          {result && result.citations.length > 0 && (
            <div className="space-y-2.5">
              <h2 className="px-1 text-xs font-semibold uppercase tracking-wider text-ink-400">
                Sources <span className="font-normal normal-case tracking-normal text-ink-500">· top {result.citations.length} hybrid hits</span>
              </h2>
              {result.citations.map((c) => (
                <SourceCard key={`${c.index}-${focus?.index === c.index ? focus.nonce : 0}`} c={c}
                  focused={focus?.index === c.index}
                  ref={(el) => { if (el) sourceRefs.current.set(c.index, el); else sourceRefs.current.delete(c.index); }} />
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

// ----------------------------------------------------------------- answer

function Answer({ text, max, onCite, active }: { text: string; max: number; onCite: (n: number) => void; active: number | null }) {
  const parts = text.split(/\[(\d+)\]/g);
  return (
    <p className="text-[15px] leading-7 text-ink-100">
      {parts.map((p, i) => {
        if (i % 2 === 0) return <span key={i}>{p}</span>;
        const n = Number(p);
        if (n < 1 || n > max) return <span key={i}>[{p}]</span>;
        return (
          <button key={i} type="button" onClick={() => onCite(n)} aria-label={`Show source ${n}`}
            className={cx(
              "mx-0.5 inline-flex h-5 min-w-5 -translate-y-px items-center justify-center rounded-full px-1.5 align-middle font-mono text-[11px] font-semibold transition-colors",
              active === n ? "bg-accent text-ink-950" : "bg-accent/20 text-ink-100 hover:bg-accent/40",
            )}>
            {n}
          </button>
        );
      })}
    </p>
  );
}

function CitePillStatic({ n }: { n: number }) {
  return <span className="mx-0.5 inline-flex h-5 min-w-5 items-center justify-center rounded-full bg-accent/20 px-1.5 font-mono text-[11px] font-semibold text-ink-100">{n}</span>;
}

function SourceCard({ c, focused, ref }: { c: Citation; focused: boolean; ref: (el: HTMLElement | null) => void }) {
  return (
    <article ref={ref} id={`source-${c.index}`}
      className={cx("scroll-mt-24 rounded-xl border bg-ink-900 p-4", focused ? "animate-flash border-accent" : "border-ink-700",
        !c.cited && "opacity-70")}>
      <div className="flex flex-wrap items-center gap-2">
        <span className={cx("inline-flex h-5 min-w-5 items-center justify-center rounded-full px-1.5 font-mono text-[11px] font-semibold",
          c.cited ? "bg-accent/25 text-ink-100" : "bg-ink-800 text-ink-400")}>{c.index}</span>
        <h3 className="text-sm font-semibold text-ink-100">{c.title}</h3>
        <CategoryTag category={c.category} />
        <span className="ml-auto text-[10px] text-ink-500">
          {c.cited ? "cited" : "retrieved, not cited"}
          {c.score != null && <span className="ml-2 font-mono tabular-nums">rrf {(c.score * 1000).toFixed(2)}‰</span>}
        </span>
      </div>
      <p className="mt-2 text-[13px] leading-relaxed text-ink-400"><Snippet html={c.snippet} /></p>
      <p className="mt-2 font-mono text-[10px] text-ink-500">{c.id}</p>
    </article>
  );
}

// ----------------------------------------------------------------- trace

function PendingTrace() {
  return (
    <div className="space-y-3" aria-busy aria-label="Running LangGraph">
      <StageStrip visited={new Set()} pending />
      <p className="flex items-center gap-2 text-xs text-ink-400"><Spinner /> Executing graph on the server…</p>
    </div>
  );
}

function StageStrip({ visited, pending, counts }: { visited: Set<string>; pending?: boolean; counts?: Map<string, number> }) {
  return (
    <ol className="grid grid-cols-4 gap-1">
      {STAGES.map((s) => {
        const hit = visited.has(s.node);
        const n = counts?.get(s.node) ?? 0;
        return (
          <li key={s.node} className={cx("rounded-md border px-1.5 py-1.5 text-center text-[10px] font-semibold leading-tight",
            pending ? "animate-pulse border-ink-700 text-ink-500"
              : hit ? "border-accent/50 bg-accent/10 text-ink-100"
              : "border-dashed border-ink-700 text-ink-500")}>
            {s.label}
            {!pending && (
              <span className="mt-0.5 block font-mono text-[9px] font-normal text-ink-400">
                {hit ? (n > 1 ? `×${n}` : "✓") : s.optional ? "skipped" : "—"}
              </span>
            )}
          </li>
        );
      })}
    </ol>
  );
}

function Trace({ result }: { result: RagResponse }) {
  const steps = result.trace;
  const visited = new Set(steps.map((s) => s.node));
  const counts = new Map<string, number>();
  steps.forEach((s) => counts.set(s.node, (counts.get(s.node) ?? 0) + 1));
  const maxMs = Math.max(1, ...steps.map((s) => s.duration_ms));

  return (
    <div className="space-y-4">
      <StageStrip visited={visited} counts={counts} />
      <ol className="relative space-y-0">
        {steps.map((s, i) => (
          <li key={i} className="relative pb-4 pl-7 last:pb-0">
            {i < steps.length - 1 && <span aria-hidden className="absolute top-5 bottom-0 left-[9px] w-px bg-ink-700" />}
            <span aria-hidden className={cx("absolute top-0.5 left-0 flex h-[19px] w-[19px] items-center justify-center rounded-full border font-mono text-[9px] font-bold",
              s.node === "rewrite_query" ? "border-warn bg-warn/20 text-ink-100" : "border-accent bg-accent/20 text-ink-100")}>
              {i + 1}
            </span>
            <div className="flex items-baseline justify-between gap-2">
              <span className="text-[13px] font-semibold text-ink-100">{STAGE_LABEL[s.node]}</span>
              <span className="font-mono text-[11px] text-ink-200 tabular-nums">{fmtMs(s.duration_ms)}</span>
            </div>
            <div className="mt-1 h-1 overflow-hidden rounded-full bg-ink-800">
              <div className="h-full rounded-full bg-ink-500" style={{ width: `${(s.duration_ms / maxMs) * 100}%` }} />
            </div>
            <div className="mt-2 space-y-1 text-[11px] text-ink-400"><StepDetail step={s} /></div>
          </li>
        ))}
      </ol>
    </div>
  );
}

const num = (v: unknown): number | null => (typeof v === "number" ? v : null);
const str = (v: unknown): string | null => (typeof v === "string" && v ? v : null);

function KV({ k, children }: { k: string; children: ReactNode }) {
  return (
    <div className="flex gap-2">
      <span className="w-20 shrink-0 text-ink-500">{k}</span>
      <span className="min-w-0 break-words text-ink-200">{children}</span>
    </div>
  );
}

function StepDetail({ step }: { step: TraceStep }) {
  const d = step.detail;
  switch (step.node) {
    case "retrieve": {
      const hits = Array.isArray(d.hits) ? d.hits.length : 0;
      const fuzzy = Array.isArray(d.fuzzy)
        ? (d.fuzzy as { query_term: string; expansions: { term: string }[] }[]).filter((f) => f.expansions?.length)
        : [];
      return (
        <>
          <KV k="query"><span className="font-mono">{str(d.query)}</span></KV>
          <KV k="result">{hits} hits · {str(d.mode) ?? "hybrid"} · engine {fmtUs(num(d.engine_took_us))}</KV>
          {fuzzy.length > 0 && (
            <KV k="fuzzy"><span className="font-mono">{fuzzy.map((f) => `${f.query_term}→${f.expansions[0]?.term}`).join(", ")}</span></KV>
          )}
        </>
      );
    }
    case "grade_relevance": {
      const conf = num(d.confidence) ?? 0;
      const thr = num(d.threshold) ?? 0.55;
      const ok = d.decision === "sufficient";
      return (
        <>
          <div className="relative mt-1 h-2 rounded-full bg-ink-800" role="meter" aria-label="Confidence" aria-valuenow={conf} aria-valuemin={0} aria-valuemax={1}>
            <div className={cx("h-full rounded-full", conf >= thr ? "bg-good" : "bg-warn")} style={{ width: `${Math.min(1, conf) * 100}%` }} />
            <span className="absolute -top-0.5 h-3 w-0.5 bg-ink-100" style={{ left: `${thr * 100}%` }} title={`threshold ${thr}`} />
          </div>
          <KV k="confidence"><span className="font-mono">{conf.toFixed(3)}</span> <span className="text-ink-500">/ threshold {thr}</span></KV>
          <KV k="signals">
            <span className="font-mono">cov {num(d.coverage)?.toFixed(2)} · cos {num(d.top_cosine)?.toFixed(3)} · agree {num(d.rrf_agreement)?.toFixed(2)}</span>
          </KV>
          <KV k="decision">
            <span className={ok ? "text-ink-100" : "text-warn"}>{ok ? "✓ sufficient" : "↻ rewrite"}</span>
            <span className="text-ink-500"> · {str(d.reason)}</span>
          </KV>
        </>
      );
    }
    case "rewrite_query":
      return (
        <>
          <KV k="original"><span className="font-mono text-ink-400 line-through decoration-ink-500">{str(d.original)}</span></KV>
          <KV k="rewritten"><span className="font-mono text-ink-100">{str(d.rewritten)}</span></KV>
          <KV k="strategy">
            {d.strategy === "llm" ? "LLM reformulation" : "typo-fix + synonym expansion"}
            {str(d.fallback_reason) && <span className="text-ink-500"> ({str(d.fallback_reason)})</span>}
          </KV>
        </>
      );
    case "generate_cited_answer": {
      const cited = Array.isArray(d.cited) ? (d.cited as number[]) : [];
      return (
        <>
          <KV k="mode">{str(d.mode)}{str(d.model) && <span className="text-ink-500"> · {str(d.model)}</span>}</KV>
          <KV k="sources">{num(d.sources) ?? 0} provided{cited.length > 0 && <> · cited [{cited.join("], [")}]</>}</KV>
          {str(d.fallback_reason) && <KV k="fallback"><span className="font-mono">{str(d.fallback_reason)}</span></KV>}
          {str(d.reason) && <KV k="reason">{str(d.reason)}</KV>}
        </>
      );
    }
    default:
      return null;
  }
}
