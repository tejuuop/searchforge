import type { ReactNode } from "react";

export const cx = (...c: (string | false | null | undefined)[]) => c.filter(Boolean).join(" ");

export function Panel({ title, right, children, className }: {
  title?: ReactNode;
  right?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={cx("rounded-xl border border-ink-700 bg-ink-900", className)}>
      {(title || right) && (
        <header className="flex items-center justify-between gap-3 border-b border-ink-700 px-4 py-2.5">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-ink-400">{title}</h2>
          {right}
        </header>
      )}
      <div className="p-4">{children}</div>
    </section>
  );
}

export function Chip({ active, onClick, children, count, title }: {
  active?: boolean;
  onClick?: () => void;
  children: ReactNode;
  count?: number;
  title?: string;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      title={title}
      aria-pressed={active}
      className={cx(
        "inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium transition-colors",
        "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent",
        active
          ? "border-accent/70 bg-accent/15 text-ink-100"
          : "border-ink-700 bg-ink-850 text-ink-400 hover:border-ink-500 hover:text-ink-200",
      )}
    >
      {children}
      {count != null && <span className="font-mono text-[10px] text-ink-400 tabular-nums">{count}</span>}
    </button>
  );
}

export function Segmented<T extends string>({ value, options, onChange, label }: {
  value: T;
  options: { value: T; label: ReactNode; color?: string }[];
  onChange: (v: T) => void;
  label: string;
}) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex rounded-lg border border-ink-700 bg-ink-950 p-0.5">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          aria-checked={value === o.value}
          onClick={() => onChange(o.value)}
          className={cx(
            "flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold transition-colors",
            "focus-visible:outline-2 focus-visible:outline-accent",
            value === o.value ? "bg-ink-800 text-ink-100 shadow" : "text-ink-400 hover:text-ink-200",
          )}
        >
          {o.color && <span className="h-2 w-2 rounded-full" style={{ background: o.color }} />}
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Toggle({ checked, onChange, label }: { checked: boolean; onChange: (v: boolean) => void; label: ReactNode }) {
  return (
    <label className="inline-flex cursor-pointer select-none items-center gap-2 text-xs font-medium text-ink-200">
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={() => onChange(!checked)}
        className={cx(
          "relative h-5 w-9 rounded-full border transition-colors focus-visible:outline-2 focus-visible:outline-accent",
          checked ? "border-accent bg-accent/40" : "border-ink-700 bg-ink-800",
        )}
      >
        <span
          className={cx(
            "absolute top-0.5 left-0 h-3.5 w-3.5 rounded-full bg-ink-100 transition-transform",
            checked ? "translate-x-4" : "translate-x-0.5",
          )}
        />
      </button>
      {label}
    </label>
  );
}

export function Spinner({ className }: { className?: string }) {
  return (
    <span
      aria-hidden
      className={cx("inline-block h-3.5 w-3.5 animate-spin rounded-full border-2 border-ink-500 border-t-accent", className)}
    />
  );
}

export function ErrorNote({ children }: { children: ReactNode }) {
  return (
    <div role="alert" className="flex items-start gap-2 rounded-lg border border-bad/40 bg-bad/10 px-3 py-2 text-sm text-ink-100">
      <span aria-hidden className="mt-0.5 font-bold text-bad">!</span>
      <span>{children}</span>
    </div>
  );
}

export function CategoryTag({ category }: { category: string }) {
  return (
    <span className="rounded border border-ink-700 bg-ink-850 px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wide text-ink-400">
      {category}
    </span>
  );
}

export function Kbd({ children }: { children: ReactNode }) {
  return <kbd className="rounded border border-ink-700 bg-ink-850 px-1 font-mono text-[10px] text-ink-400">{children}</kbd>;
}
