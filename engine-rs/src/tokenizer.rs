//! Text normalization and tokenization.
//!
//! Pipeline: split on any non-alphanumeric character (this strips all ASCII
//! punctuation) -> lowercase -> drop very short / very long tokens and English
//! stopwords -> lightweight suffix normalization (plurals, `-ing`, `-ed`,
//! trailing `e`). Each surviving token keeps its original word position so
//! positional features (phrases, proximity) remain possible.

use std::collections::{HashMap, HashSet};

/// Tokens shorter than this (in chars) are discarded.
pub const MIN_TOKEN_CHARS: usize = 2;
/// Tokens longer than this (in chars) are discarded (hashes, base64 blobs...).
pub const MAX_TOKEN_CHARS: usize = 64;

/// English stopwords. MUST stay sorted: lookups use binary search.
const STOPWORDS: &[&str] = &[
    "a", "about", "above", "after", "again", "against", "all", "also", "am", "an", "and", "any",
    "are", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "can", "could", "did", "do", "does", "doing", "down", "during", "each", "etc",
    "few", "for", "from", "further", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its",
    "itself", "just", "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of",
    "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over",
    "same", "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those", "through", "to",
    "too", "under", "until", "up", "very", "via", "was", "we", "were", "what", "when", "where",
    "which", "while", "who", "whom", "why", "will", "with", "would", "yet", "you", "your",
    "yours", "yourself", "yourselves",
];

/// A single indexed token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    /// Normalized (stemmed) index term.
    pub term: String,
    /// Lowercased surface form, before stemming (used for autocomplete).
    pub surface: String,
    /// Word position in the original text (stopwords still consume a slot).
    pub position: u32,
}

/// Per-term statistics for one analyzed text.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TermStats {
    pub tf: u32,
    pub positions: Vec<u32>,
}

/// Full analysis of a text: term frequencies, positions and surface words.
#[derive(Debug, Clone, Default)]
pub struct Analysis {
    /// Number of indexed tokens (the BM25 document length).
    pub length: u32,
    pub terms: HashMap<String, TermStats>,
    pub surface_words: HashSet<String>,
}

pub fn is_stopword(word: &str) -> bool {
    STOPWORDS.binary_search(&word).is_ok()
}

/// Byte spans `(start, end)` of maximal alphanumeric runs. Everything else —
/// whitespace and all ASCII punctuation — is a separator.
pub fn word_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start: Option<usize> = None;
    for (i, c) in text.char_indices() {
        if c.is_alphanumeric() {
            if start.is_none() {
                start = Some(i);
            }
        } else if let Some(s) = start.take() {
            spans.push((s, i));
        }
    }
    if let Some(s) = start {
        spans.push((s, text.len()));
    }
    spans
}

/// Normalize one raw word. Returns `(surface, term)` or `None` if the word is
/// filtered out (stopword, too short, too long).
pub fn normalize_word(raw: &str) -> Option<(String, String)> {
    let lower = raw.to_lowercase();
    let chars = lower.chars().count();
    if !(MIN_TOKEN_CHARS..=MAX_TOKEN_CHARS).contains(&chars) || is_stopword(&lower) {
        return None;
    }
    let term = stem(&lower);
    Some((lower, term))
}

fn has_vowel(s: &str) -> bool {
    s.bytes().any(|b| matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y'))
}

/// After stripping `-ing`/`-ed`, collapse a trailing double consonant
/// (`runn` -> `run`, `embedd` -> `embed`), except `ll`, `ss`, `zz`.
fn undouble(w: &mut String) {
    let b = w.as_bytes();
    let n = b.len();
    if n >= 2 && b[n - 1] == b[n - 2] && !matches!(b[n - 1], b'l' | b's' | b'z' | b'a' | b'e' | b'i' | b'o' | b'u') {
        w.pop();
    }
}

/// Lightweight suffix normalization (a tiny subset of Porter's ideas).
///
/// Only pure ASCII-lowercase words longer than 3 chars are touched, so
/// identifiers with digits (`utf8`, `bm25`) are left intact.
pub fn stem(word: &str) -> String {
    if word.len() <= 3 || !word.bytes().all(|b| b.is_ascii_lowercase()) {
        return word.to_string();
    }
    let mut w = word.to_string();

    // 1. Plurals.
    if w.ends_with("sses") {
        w.truncate(w.len() - 2); // classes -> class
    } else if w.ends_with("ies") && w.len() > 4 {
        w.truncate(w.len() - 3); // queries -> query
        w.push('y');
    } else if w.len() > 4 && ["xes", "ches", "shes", "zes"].iter().any(|s| w.ends_with(s)) {
        w.truncate(w.len() - 2); // indexes -> index, caches -> cach(e)
    } else if w.ends_with('s') && !w.ends_with("ss") && !w.ends_with("us") && !w.ends_with("is") {
        w.pop(); // vectors -> vector
    }

    // 2. Progressive / past tense.
    if let Some(base) = w.strip_suffix("ing") {
        if base.len() >= 3 && has_vowel(base) {
            w.truncate(base.len()); // indexing -> index, running -> run
            undouble(&mut w);
        }
    } else if let Some(base) = w.strip_suffix("ed") {
        if base.len() >= 4 && has_vowel(base) {
            w.truncate(base.len()); // indexed -> index, embedded -> embed
            undouble(&mut w);
        }
    }

    // 3. Trailing silent 'e' so `cache`/`cached`/`caching` share one stem.
    if w.len() > 4 && w.ends_with('e') && !w.ends_with("ee") {
        w.pop();
    }
    w
}

/// Tokenize text into normalized, positioned tokens.
pub fn tokenize(text: &str) -> Vec<Token> {
    word_spans(text)
        .into_iter()
        .enumerate()
        .filter_map(|(pos, (s, e))| {
            normalize_word(&text[s..e]).map(|(surface, term)| Token {
                term,
                surface,
                position: pos as u32,
            })
        })
        .collect()
}

/// Analyze a text into term frequencies, positions and surface words.
pub fn analyze(text: &str) -> Analysis {
    let mut a = Analysis::default();
    for tok in tokenize(text) {
        a.length += 1;
        let stats = a.terms.entry(tok.term).or_default();
        stats.tf += 1;
        stats.positions.push(tok.position);
        a.surface_words.insert(tok.surface);
    }
    a
}

/// Unique query terms, in first-occurrence order.
pub fn query_terms(text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    tokenize(text)
        .into_iter()
        .filter_map(|t| seen.insert(t.term.clone()).then_some(t.term))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stopword_list_is_sorted_and_unique() {
        assert!(STOPWORDS.windows(2).all(|w| w[0] < w[1]));
        assert!(is_stopword("the") && is_stopword("yourselves") && !is_stopword("rust"));
    }

    #[test]
    fn lowercases_strips_punctuation_and_stopwords() {
        let terms: Vec<String> = tokenize("The QUICK, brown-fox (jumps)! over the lazy dog.")
            .into_iter()
            .map(|t| t.surface)
            .collect();
        assert_eq!(terms, vec!["quick", "brown", "fox", "jumps", "lazy", "dog"]);
    }

    #[test]
    fn suffix_normalization() {
        let cases = [
            ("vectors", "vector"),
            ("queries", "query"),
            ("classes", "class"),
            ("indexes", "index"),
            ("indexing", "index"),
            ("indexed", "index"),
            ("running", "run"),
            ("embeddings", "embed"),
            ("embedded", "embed"),
            ("embed", "embed"),
            ("cache", "cach"),
            ("caches", "cach"),
            ("cached", "cach"),
            ("caching", "cach"),
            ("database", "databas"),
            ("databases", "databas"),
            ("string", "string"),
            ("status", "status"),
            ("analysis", "analysis"),
            ("bm25", "bm25"),
            ("tree", "tree"),
        ];
        for (input, expected) in cases {
            assert_eq!(stem(input), expected, "stem({input})");
        }
    }

    #[test]
    fn term_frequencies_and_positions() {
        let a = analyze("Rust is fast. Rust is safe; rusty code is rare.");
        let rust = &a.terms["rust"];
        assert_eq!(rust.tf, 2);
        // positions count every word, including stopwords: Rust(0) is(1) fast(2) Rust(3)
        assert_eq!(rust.positions, vec![0, 3]);
        assert_eq!(a.terms["fast"].positions, vec![2]);
        // indexed tokens: rust fast rust safe rusty code rare
        assert_eq!(a.length, 7);
        assert!(a.surface_words.contains("rusty"));
    }

    #[test]
    fn query_terms_are_unique_and_ordered() {
        assert_eq!(
            query_terms("Indexing the index, INDEXES and vectors"),
            vec!["index".to_string(), "vector".to_string()]
        );
    }

    #[test]
    fn drops_short_and_overlong_tokens() {
        let long = "x".repeat(MAX_TOKEN_CHARS + 1);
        let toks = tokenize(&format!("a b {long} ok"));
        assert_eq!(toks.len(), 1);
        assert_eq!(toks[0].term, "ok");
    }
}
