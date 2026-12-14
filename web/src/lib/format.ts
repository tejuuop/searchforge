import type { Mode } from "./api";

/** Microseconds → compact human string (µs under 1 ms). */
export function fmtUs(us: number | null | undefined): string {
  if (us == null) return "—";
  return us < 1000 ? `${Math.round(us)} µs` : `${(us / 1000).toFixed(2)} ms`;
}

export function fmtMs(ms: number | null | undefined): string {
  if (ms == null) return "—";
  return ms < 10 ? `${ms.toFixed(2)} ms` : ms < 1000 ? `${ms.toFixed(1)} ms` : `${(ms / 1000).toFixed(2)} s`;
}

export const fmtInt = (n: number | null | undefined) => (n == null ? "—" : n.toLocaleString("en-US"));

export function fmtBytes(b: number): string {
  if (b < 1024) return `${b} B`;
  if (b < 1024 ** 2) return `${(b / 1024).toFixed(1)} KB`;
  return `${(b / 1024 ** 2).toFixed(1)} MB`;
}

export const MODE_LABEL: Record<Mode, string> = { bm25: "BM25", vector: "Vector", hybrid: "Hybrid RRF" };

/**
 * Categorical series colors — dataviz reference palette, dark steps, slots 1–3.
 * Validated against the #111318 surface: worst adjacent CVD ΔE 12.8, all ≥3:1.
 * Color follows the entity everywhere (score bars, chart, table swatches).
 */
export const SERIES = { bm25: "#338ced", vector: "#e76624", hybrid: "#00a888" } as const;

export const CATEGORY_LABEL: Record<string, string> = {
  rust: "Rust",
  python: "Python",
  "distributed-systems": "Distributed Systems",
  databases: "Databases",
  "ai-ml": "AI / ML",
  user: "User Docs",
};
export const catLabel = (c: string) => CATEGORY_LABEL[c] ?? c;

/** RRF k from the engine; with weights summing to 1 the best possible score is 1/(k+1). */
export const RRF_K = 60;
export const RRF_MAX = 1 / (RRF_K + 1);
