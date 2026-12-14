import { Fragment, type ReactNode } from "react";

const ENTITIES: Record<string, string> = { "&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#39;": "'", "&#x27;": "'" };
const decode = (s: string) => s.replace(/&(?:amp|lt|gt|quot|#39|#x27);/g, (m) => ENTITIES[m] ?? m);

/**
 * Render an engine snippet (HTML-escaped text + `<mark>` tags) as React nodes,
 * without dangerouslySetInnerHTML: only `<mark>` is honoured, everything else is text.
 */
export function Snippet({ html }: { html: string }) {
  const parts = html.split(/<mark>(.*?)<\/mark>/g);
  return (
    <>
      {parts.map((p, i) =>
        i % 2 === 1 ? (
          <mark key={i} className="hl">{decode(p)}</mark>
        ) : (
          <Fragment key={i}>{decode(p)}</Fragment>
        ),
      )}
    </>
  );
}

/** Highlight words in plain text that start with any matched (stemmed) term. */
export function highlightTerms(text: string, terms: string[]): ReactNode {
  const stems = terms.filter((t) => t.length >= 2).map((t) => t.toLowerCase());
  if (!stems.length) return text;
  return text.split(/(\w[\w'-]*)/g).map((tok, i) => {
    const lower = tok.toLowerCase();
    const hit = /\w/.test(tok) && stems.some((s) => lower === s || (s.length >= 3 && lower.startsWith(s)));
    return hit ? <mark key={i} className="hl">{tok}</mark> : <Fragment key={i}>{tok}</Fragment>;
  });
}
