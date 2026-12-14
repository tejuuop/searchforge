import { useState, type FormEvent } from "react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis, type TooltipContentProps } from "recharts";
import type { NameType, ValueType } from "recharts/types/component/DefaultTooltipContent";
import { api, errorMessage, type EvalReport, type IngestResponse, type Mode, type ModeMetrics } from "../lib/api";
import { catLabel, fmtMs, fmtUs, MODE_LABEL, SERIES } from "../lib/format";
import { cx, ErrorNote, Panel, Spinner, Toggle } from "../components/ui";

const MODES: Mode[] = ["bm25", "vector", "hybrid"];
const METRICS: { key: keyof ModeMetrics; label: string }[] = [
  { key: "mrr", label: "MRR" },
  { key: "recall_at_5", label: "Recall@5" },
  { key: "precision_at_5", label: "Precision@5" },
];

export function BenchmarksIngest({ categories, onIngested, onSearchDoc }: {
  categories: string[];
  onIngested: () => void;
  onSearchDoc: (title: string) => void;
}) {
  return (
    <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_26rem]">
      <EvalPanel />
      <IngestPanel categories={categories} onIngested={onIngested} onSearchDoc={onSearchDoc} />
    </div>
  );
}

// ----------------------------------------------------------------- evals

function EvalPanel() {
  const [report, setReport] = useState<EvalReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [fresh, setFresh] = useState(false);

  const run = async () => {
    setLoading(true);
    setError(null);
    try {
      setReport(await api.evals(fresh));
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setLoading(false);
    }
  };

  const data = report
    ? METRICS.map((m) => ({ metric: m.label, ...Object.fromEntries(MODES.map((mode) => [mode, report.modes[mode][m.key]])) }))
    : [];

  return (
    <Panel title="Retrieval Benchmarks"
      right={report && (
        <span className="text-[11px] text-ink-500">
          {report.cached ? "cached" : "fresh"} · {new Date(report.generated_at).toLocaleTimeString()} · suite {fmtMs(report.duration_ms)}
        </span>
      )}>
      <div className="flex flex-wrap items-center gap-4">
        <button type="button" onClick={() => void run()} disabled={loading}
          className="flex items-center gap-2 rounded-lg bg-accent px-4 py-2 text-sm font-semibold text-ink-950 transition-opacity hover:opacity-90 disabled:opacity-50">
          {loading && <Spinner className="border-ink-950/30 border-t-ink-950" />}
          Run Retrieval Eval Suite (20 Golden Queries)
        </button>
        <Toggle checked={fresh} onChange={setFresh} label="Bypass cache" />
      </div>
      <p className="mt-2 text-xs text-ink-500">
        20 hand-labelled queries (6 acronyms, 6 typos, 8 paraphrases) × 3 ranking modes, scored at k = 5 against the live index.
      </p>

      {error && <div className="mt-4"><ErrorNote>{error}</ErrorNote></div>}

      {report && (
        <div className="mt-5 space-y-6">
          <figure>
            <figcaption className="mb-2 text-sm font-semibold text-ink-100">Retrieval quality by ranking mode <span className="font-normal text-ink-500">(higher is better)</span></figcaption>
            <div className="h-72 w-full">
              <ResponsiveContainer>
                <BarChart data={data} barGap={2} barCategoryGap="22%" margin={{ top: 8, right: 8, bottom: 0, left: -12 }}>
                  <CartesianGrid vertical={false} stroke="#2a2f3b" strokeDasharray="0" />
                  <XAxis dataKey="metric" tickLine={false} axisLine={{ stroke: "#2a2f3b" }} tick={{ fill: "#c9cfdb", fontSize: 12 }} />
                  <YAxis domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} tickLine={false} axisLine={false}
                    tick={{ fill: "#8a93a6", fontSize: 11 }} tickFormatter={(v: number) => v.toFixed(2)} />
                  <Tooltip cursor={{ fill: "rgba(255,255,255,0.04)" }} content={ChartTooltip} />
                  <Legend itemSorter={(item) => MODES.indexOf(item.dataKey as Mode)} iconType="square" iconSize={10} wrapperStyle={{ fontSize: 12, color: "#c9cfdb", paddingTop: 8 }}
                    formatter={(v: string) => <span style={{ color: "#c9cfdb" }}>{v}</span>} />
                  {MODES.map((m) => (
                    <Bar key={m} dataKey={m} name={MODE_LABEL[m]} fill={SERIES[m]} radius={[4, 4, 0, 0]} maxBarSize={44}
                      isAnimationActive={false} />
                  ))}
                </BarChart>
              </ResponsiveContainer>
            </div>
          </figure>

          <MetricsTable report={report} />
          <KindTable report={report} />
        </div>
      )}
    </Panel>
  );
}

function ChartTooltip({ active, payload, label }: TooltipContentProps<ValueType, NameType>) {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-lg border border-ink-700 bg-ink-850 px-3 py-2 text-xs shadow-xl">
      <div className="mb-1 font-semibold text-ink-100">{label}</div>
      {payload.map((p) => (
        <div key={String(p.dataKey)} className="flex items-center justify-between gap-6">
          <span className="flex items-center gap-1.5 text-ink-400">
            <span className="h-2 w-2 rounded-sm" style={{ background: p.color }} />{p.name}
          </span>
          <span className="font-mono text-ink-100 tabular-nums">{Number(p.value).toFixed(3)}</span>
        </div>
      ))}
    </div>
  );
}

type Col = { key: keyof ModeMetrics; label: string; fmt: (v: number) => string; higherBetter: boolean };
const COLS: Col[] = [
  { key: "mrr", label: "MRR", fmt: (v) => v.toFixed(3), higherBetter: true },
  { key: "recall_at_5", label: "Recall@5", fmt: (v) => v.toFixed(3), higherBetter: true },
  { key: "precision_at_5", label: "Precision@5", fmt: (v) => v.toFixed(3), higherBetter: true },
  { key: "p50_latency_ms", label: "p50 Latency", fmt: fmtMs, higherBetter: false },
  { key: "p95_latency_ms", label: "p95 Latency", fmt: fmtMs, higherBetter: false },
  { key: "p95_engine_us", label: "p95 Rust Engine", fmt: fmtUs, higherBetter: false },
];

function best(report: EvalReport, c: Col, rows: Record<Mode, ModeMetrics> = report.modes) {
  const vals = MODES.map((m) => rows[m][c.key]);
  return c.higherBetter ? Math.max(...vals) : Math.min(...vals);
}

function MetricsTable({ report }: { report: EvalReport }) {
  return (
    <div className="overflow-x-auto scroll-thin">
      <table className="w-full min-w-[36rem] text-sm">
        <caption className="sr-only">Retrieval metrics by ranking mode</caption>
        <thead>
          <tr className="border-b border-ink-700 text-left text-[11px] uppercase tracking-wider text-ink-500">
            <th className="py-2 pr-3 font-semibold">Mode</th>
            {COLS.map((c) => <th key={c.key} className="px-3 py-2 text-right font-semibold">{c.label}</th>)}
          </tr>
        </thead>
        <tbody>
          {MODES.map((m) => (
            <tr key={m} className="border-b border-ink-800 last:border-0">
              <th scope="row" className="py-2.5 pr-3 text-left font-medium text-ink-100">
                <span className="flex items-center gap-2"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: SERIES[m] }} />{MODE_LABEL[m]}</span>
              </th>
              {COLS.map((c) => {
                const v = report.modes[m][c.key];
                const isBest = v === best(report, c);
                return (
                  <td key={c.key} className={cx("px-3 py-2.5 text-right font-mono tabular-nums", isBest ? "font-semibold text-ink-100" : "text-ink-400")}>
                    {c.fmt(v)}{isBest && <span className="sr-only"> (best)</span>}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-2 text-[11px] text-ink-500">Bold = best per column. Latency includes query embedding for Vector / Hybrid; “Rust Engine” is time inside engine-rs only.</p>
    </div>
  );
}

function KindTable({ report }: { report: EvalReport }) {
  const kinds = Object.keys(report.by_kind);
  const mrr = COLS[0]!;
  return (
    <div>
      <h3 className="mb-2 text-sm font-semibold text-ink-100">MRR by query type <span className="font-normal text-ink-500">— where each ranker wins</span></h3>
      <div className="overflow-x-auto scroll-thin">
        <table className="w-full min-w-[24rem] text-sm">
          <thead>
            <tr className="border-b border-ink-700 text-left text-[11px] uppercase tracking-wider text-ink-500">
              <th className="py-2 pr-3 font-semibold">Query type</th>
              {MODES.map((m) => <th key={m} className="px-3 py-2 text-right font-semibold">{MODE_LABEL[m]}</th>)}
            </tr>
          </thead>
          <tbody>
            {kinds.map((k) => {
              const rows = report.by_kind[k]!;
              const top = best(report, mrr, rows);
              return (
                <tr key={k} className="border-b border-ink-800 last:border-0">
                  <th scope="row" className="py-2 pr-3 text-left font-medium capitalize text-ink-200">{k}</th>
                  {MODES.map((m) => (
                    <td key={m} className={cx("px-3 py-2 text-right font-mono tabular-nums", rows[m].mrr === top ? "font-semibold text-ink-100" : "text-ink-400")}>
                      {rows[m].mrr.toFixed(3)}
                    </td>
                  ))}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

// ----------------------------------------------------------------- ingest

function IngestPanel({ categories, onIngested, onSearchDoc }: {
  categories: string[];
  onIngested: () => void;
  onSearchDoc: (title: string) => void;
}) {
  const [title, setTitle] = useState("");
  const [category, setCategory] = useState("user");
  const [content, setContent] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState<(IngestResponse & { title: string }) | null>(null);

  const titleOk = title.trim().length >= 3 && title.length <= 200;
  const contentOk = content.trim().length >= 20 && content.length <= 20_000;

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (!titleOk || !contentOk || busy) return;
    setBusy(true);
    setError(null);
    try {
      const t = title.trim();
      const r = await api.ingest({ title: t, category, content: content.trim() });
      setDone({ ...r, title: t });
      setTitle("");
      setContent("");
      onIngested();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const options = categories.includes("user") ? categories : [...categories, "user"];
  const field = "w-full rounded-lg border border-ink-700 bg-ink-950 px-3 py-2 text-sm text-ink-100 placeholder:text-ink-500 focus:border-accent/70 focus:outline-none focus:ring-2 focus:ring-accent/20";

  return (
    <Panel title="Live Document Ingestion" className="self-start">
      <form onSubmit={submit} className="space-y-3">
        <div>
          <label htmlFor="ing-title" className="mb-1 block text-xs font-medium text-ink-400">Title</label>
          <input id="ing-title" value={title} onChange={(e) => setTitle(e.target.value)} maxLength={200}
            placeholder="e.g. Bloom filters for LSM read amplification" className={field} />
        </div>
        <div>
          <label htmlFor="ing-cat" className="mb-1 block text-xs font-medium text-ink-400">Category</label>
          <select id="ing-cat" value={category} onChange={(e) => setCategory(e.target.value)} className={field}>
            {options.map((c) => <option key={c} value={c}>{catLabel(c)}</option>)}
          </select>
        </div>
        <div>
          <label htmlFor="ing-content" className="mb-1 flex justify-between text-xs font-medium text-ink-400">
            Content
            <span className={cx("font-mono tabular-nums", content.length > 20_000 ? "text-bad" : "text-ink-500")}>{content.length.toLocaleString()} / 20,000</span>
          </label>
          <textarea id="ing-content" value={content} onChange={(e) => setContent(e.target.value)} rows={8}
            placeholder="At least 20 characters. It is embedded with bge-small (384-d) and indexed into the Rust engine's posting lists, Trie and vector store."
            className={cx(field, "resize-y leading-relaxed")} />
        </div>
        <button type="submit" disabled={busy || !titleOk || !contentOk}
          className="flex w-full items-center justify-center gap-2 rounded-lg bg-accent py-2 text-sm font-semibold text-ink-950 transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40">
          {busy && <Spinner className="border-ink-950/30 border-t-ink-950" />}
          Embed &amp; Index
        </button>
        <p className="text-[11px] text-ink-500">10 ingests / minute per IP · max 100 live user docs.</p>
      </form>

      {error && <div className="mt-3"><ErrorNote>{error}</ErrorNote></div>}

      {done && (
        <div role="status" className="mt-4 space-y-2 rounded-lg border border-good/40 bg-good/10 p-3 text-xs">
          <div className="font-semibold text-ink-100">✓ Indexed “{done.title}”</div>
          <dl className="grid grid-cols-2 gap-x-3 gap-y-1 text-ink-400">
            <dt>Doc id</dt><dd className="truncate text-right font-mono text-ink-200">{done.id}</dd>
            <dt>Embedding</dt><dd className="text-right font-mono text-ink-200">{fmtMs(done.embed_ms)}</dd>
            <dt>Rust indexing</dt><dd className="text-right font-mono text-ink-200">{fmtUs(done.engine_took_us)}</dd>
            <dt>Corpus size</dt><dd className="text-right font-mono text-ink-200">{done.total_docs?.toLocaleString() ?? "—"}</dd>
            <dt>User docs</dt><dd className="text-right font-mono text-ink-200">{done.user_docs} / {done.max_user_docs}</dd>
          </dl>
          <button type="button" onClick={() => onSearchDoc(done.title)}
            className="mt-1 text-xs font-semibold text-accent hover:underline">Search for it in the Arena →</button>
        </div>
      )}
    </Panel>
  );
}
