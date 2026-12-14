import { useEffect, useId, useRef, useState } from "react";
import { api, isAbort, type Suggestion } from "../lib/api";
import { useDebounced } from "../lib/hooks";
import { cx, Kbd, Spinner } from "./ui";

/**
 * Search input with a debounced fuzzy autocomplete dropdown backed by the
 * engine's prefix Trie (+ Levenshtein fallback) via /api/autocomplete.
 */
export function SearchBox({ value, onChange, busy, placeholder }: {
  value: string;
  onChange: (v: string) => void;
  busy?: boolean;
  placeholder?: string;
}) {
  const [open, setOpen] = useState(false);
  const [items, setItems] = useState<Suggestion[]>([]);
  const [active, setActive] = useState(-1);
  const [acUs, setAcUs] = useState<number | null>(null);
  const debounced = useDebounced(value, 120);
  const listId = useId();
  const inputRef = useRef<HTMLInputElement>(null);
  // Suppress the dropdown right after a suggestion is picked.
  const justPicked = useRef(false);

  useEffect(() => {
    const q = debounced;
    if (!q.trim() || q.endsWith(" ")) {
      setItems([]);
      return;
    }
    const ctrl = new AbortController();
    api
      .autocomplete(q, ctrl.signal)
      .then((r) => {
        // Hide a suggestion that is exactly what's typed already.
        setItems(r.suggestions.filter((s) => s.text.toLowerCase() !== q.trim().toLowerCase()));
        setAcUs(r.took_us);
        setActive(-1);
      })
      .catch((e) => {
        if (!isAbort(e)) setItems([]);
      });
    return () => ctrl.abort();
  }, [debounced]);

  const pick = (s: Suggestion) => {
    justPicked.current = true;
    onChange(s.text);
    setOpen(false);
    inputRef.current?.focus();
  };

  // Gate on the live value too, so clearing the input hides stale suggestions at once.
  const showList = open && value.trim() !== "" && items.length > 0 && !justPicked.current;

  return (
    <div className="relative">
      <div className="flex items-center gap-3 rounded-xl border border-ink-700 bg-ink-950 px-4 py-3 focus-within:border-accent/70 focus-within:ring-2 focus-within:ring-accent/20">
        <svg aria-hidden viewBox="0 0 20 20" className="h-4 w-4 shrink-0 text-ink-400" fill="none" stroke="currentColor" strokeWidth={2}>
          <circle cx="8.5" cy="8.5" r="5.5" />
          <path d="M13 13l4 4" strokeLinecap="round" />
        </svg>
        <input
          ref={inputRef}
          value={value}
          onChange={(e) => {
            justPicked.current = false;
            onChange(e.target.value);
            setOpen(true);
          }}
          onFocus={() => setOpen(true)}
          onBlur={() => setTimeout(() => setOpen(false), 120)}
          onKeyDown={(e) => {
            if (!showList) return;
            if (e.key === "ArrowDown") {
              e.preventDefault();
              setActive((a) => (a + 1) % items.length);
            } else if (e.key === "ArrowUp") {
              e.preventDefault();
              setActive((a) => (a <= 0 ? items.length - 1 : a - 1));
            } else if ((e.key === "Enter" || e.key === "Tab") && active >= 0) {
              e.preventDefault();
              const s = items[active];
              if (s) pick(s);
            } else if (e.key === "Escape") {
              setOpen(false);
            }
          }}
          role="combobox"
          aria-expanded={showList}
          aria-controls={listId}
          aria-autocomplete="list"
          aria-activedescendant={active >= 0 ? `${listId}-${active}` : undefined}
          placeholder={placeholder}
          spellCheck={false}
          autoComplete="off"
          className="w-full bg-transparent text-base text-ink-100 placeholder:text-ink-500 focus:outline-none"
        />
        {busy && <Spinner />}
        {value && (
          <button
            type="button"
            aria-label="Clear search"
            onClick={() => {
              onChange("");
              inputRef.current?.focus();
            }}
            className="rounded px-1 text-ink-400 hover:text-ink-100"
          >
            ×
          </button>
        )}
      </div>

      {showList && (
        <ul
          id={listId}
          role="listbox"
          className="absolute z-20 mt-1.5 w-full overflow-hidden rounded-xl border border-ink-700 bg-ink-850 py-1 shadow-2xl shadow-black/60"
        >
          {items.map((s, i) => (
            <li
              key={s.text}
              id={`${listId}-${i}`}
              role="option"
              aria-selected={i === active}
              onMouseDown={(e) => {
                e.preventDefault();
                pick(s);
              }}
              onMouseEnter={() => setActive(i)}
              className={cx(
                "flex cursor-pointer items-center justify-between gap-4 px-4 py-2 text-sm",
                i === active ? "bg-ink-800 text-ink-100" : "text-ink-200",
              )}
            >
              <span className="truncate">
                <SuggestionText text={s.text} term={s.term} />
              </span>
              <span className="shrink-0 font-mono text-[10px] text-ink-400 tabular-nums">
                {s.distance > 0 && <span className="mr-2 text-warn" title="Levenshtein typo correction">~{s.distance} edit{s.distance > 1 ? "s" : ""}</span>}
                {s.doc_freq} docs
              </span>
            </li>
          ))}
          <li className="flex items-center justify-between border-t border-ink-700 px-4 pt-1.5 pb-1 text-[10px] text-ink-500">
            <span>
              Prefix Trie + Levenshtein ≤ 2 {acUs != null && <span className="font-mono">· {acUs} µs</span>}
            </span>
            <span className="flex gap-1"><Kbd>↑</Kbd><Kbd>↓</Kbd><Kbd>Enter</Kbd></span>
          </li>
        </ul>
      )}
    </div>
  );
}

/** Bold the completed word so the user sees what the Trie added. */
function SuggestionText({ text, term }: { text: string; term: string }) {
  const at = text.toLowerCase().lastIndexOf(term.toLowerCase());
  if (at < 0) return <>{text}</>;
  return (
    <>
      {text.slice(0, at)}
      <strong className="font-semibold text-accent">{text.slice(at, at + term.length)}</strong>
      {text.slice(at + term.length)}
    </>
  );
}
