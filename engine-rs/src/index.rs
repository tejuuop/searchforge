//! Inverted index + document/vector store and query execution.
//!
//! Layout:
//! * `docs` — slot-addressed document store (`Option` = tombstone after delete).
//! * `postings` — term -> posting list sorted by slot, each posting holding
//!   term frequency and word positions.
//! * `term_trie` — stemmed vocabulary weighted by document frequency, for
//!   fuzzy (Levenshtein) expansion of unknown query terms.
//! * `word_trie` — surface words weighted by document frequency, for
//!   autocomplete.
//! * per-doc L2-normalized vectors for cosine search.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::scoring::{self, RRF_K};
use crate::tokenizer::{self, Analysis};
use crate::trie::{Trie, MAX_EDIT_DISTANCE};

pub const DEFAULT_VECTOR_DIM: usize = 384;
pub const DEFAULT_TOP_K: usize = 10;
pub const MAX_TOP_K: usize = 100;
pub const DEFAULT_ALPHA: f32 = 0.5;
/// How many candidates from each ranked list participate in RRF.
pub const RRF_WINDOW: usize = 100;
/// Max fuzzy expansions per unknown query term.
pub const MAX_FUZZY_EXPANSIONS: usize = 3;
pub const MAX_AUTOCOMPLETE: usize = 50;
/// Above this many slots, vector scoring fans out with rayon.
const PARALLEL_VECTOR_THRESHOLD: usize = 1024;
const SNIPPET_WORDS: usize = 32;
const SNIPPET_LEAD: usize = 4;

// ---------------------------------------------------------------------------
// Public data types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Document {
    pub id: String,
    pub title: String,
    pub content: String,
    pub category: String,
    pub tags: Vec<String>,
    pub year: Option<i32>,
}

/// A document as received for ingestion, with an optional embedding.
#[derive(Debug, Clone, Deserialize)]
pub struct IngestDocument {
    pub id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub category: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub year: Option<i32>,
    #[serde(default)]
    pub vector: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredDoc {
    doc: Document,
    /// BM25 document length (indexed tokens).
    len: u32,
    /// L2-normalized embedding.
    vector: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Posting {
    pub doc: u32,
    pub tf: u32,
    pub positions: Vec<u32>,
}

/// Validated, analyzed document ready to be committed under the write lock.
#[derive(Debug, Clone)]
pub struct PreparedDoc {
    doc: Document,
    vector: Option<Vec<f32>>,
    analysis: Analysis,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SearchMode {
    Bm25,
    Vector,
    #[default]
    Hybrid,
}

fn default_alpha() -> f32 {
    DEFAULT_ALPHA
}
fn default_top_k() -> usize {
    DEFAULT_TOP_K
}

#[derive(Debug, Clone, Deserialize)]
pub struct SearchRequest {
    #[serde(default)]
    pub query: String,
    #[serde(default)]
    pub query_vector: Option<Vec<f32>>,
    #[serde(default)]
    pub mode: SearchMode,
    /// RRF weight of BM25: `1.0` = pure BM25, `0.0` = pure vector.
    #[serde(default = "default_alpha")]
    pub alpha: f32,
    #[serde(default)]
    pub category: Option<String>,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
}

impl Default for SearchRequest {
    fn default() -> Self {
        Self {
            query: String::new(),
            query_vector: None,
            mode: SearchMode::Hybrid,
            alpha: DEFAULT_ALPHA,
            category: None,
            top_k: DEFAULT_TOP_K,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Hit {
    pub id: String,
    pub title: String,
    pub category: String,
    pub tags: Vec<String>,
    pub year: Option<i32>,
    /// The score the hit was ranked by in `mode_used`.
    pub score: f32,
    pub bm25_score: Option<f32>,
    pub bm25_rank: Option<usize>,
    pub vector_score: Option<f32>,
    pub vector_rank: Option<usize>,
    pub rrf_score: Option<f32>,
    pub matched_terms: Vec<String>,
    /// HTML-escaped content excerpt with `<mark>` around matched words.
    pub snippet: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FuzzyTerm {
    pub term: String,
    pub distance: usize,
}

/// A query term that had no exact postings and was expanded fuzzily.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct QueryExpansion {
    pub query_term: String,
    pub expansions: Vec<FuzzyTerm>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchResponse {
    pub query: String,
    pub mode: SearchMode,
    pub mode_used: SearchMode,
    pub alpha: f32,
    pub category: Option<String>,
    pub total_hits: usize,
    pub took_us: u64,
    pub query_terms: Vec<String>,
    pub expanded_terms: Vec<QueryExpansion>,
    /// Category counts over the candidate set, before the category filter.
    pub facets: BTreeMap<String, u32>,
    pub hits: Vec<Hit>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Suggestion {
    /// Full suggested query text (typed head + completed word).
    pub text: String,
    pub term: String,
    pub doc_freq: u32,
    /// Levenshtein edits from the typed fragment: 0 for a true prefix
    /// completion, 1–2 for a typo-tolerant fuzzy suggestion.
    pub distance: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct AutocompleteResponse {
    pub query: String,
    pub prefix: String,
    pub suggestions: Vec<Suggestion>,
    pub took_us: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct IndexStats {
    pub doc_count: usize,
    pub vocab_size: usize,
    pub autocomplete_words: usize,
    pub vector_dims: usize,
    pub vectors_stored: usize,
    pub total_tokens: u64,
    pub avg_doc_len: f32,
    pub approx_memory_bytes: usize,
    pub categories: BTreeMap<String, u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct BatchOutcome {
    pub inserted: usize,
    pub updated: usize,
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum IndexError {
    EmptyId,
    DimensionMismatch { id: String, expected: usize, got: usize },
    InvalidVector { id: String },
    CapacityExceeded { limit: usize, attempted: usize },
}

impl fmt::Display for IndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyId => write!(f, "document id must not be empty"),
            Self::DimensionMismatch { id, expected, got } => {
                write!(f, "document '{id}': vector has {got} dims, expected {expected}")
            }
            Self::InvalidVector { id } => {
                write!(f, "document '{id}': vector is zero or contains non-finite values")
            }
            Self::CapacityExceeded { limit, attempted } => {
                write!(f, "document limit exceeded: batch would bring index to {attempted} docs (max {limit})")
            }
        }
    }
}

impl std::error::Error for IndexError {}

#[derive(Debug, Clone, PartialEq)]
pub enum SearchError {
    EmptyRequest,
    MissingQuery,
    MissingVector,
    DimensionMismatch { expected: usize, got: usize },
    InvalidVector,
    InvalidAlpha(f32),
}

impl fmt::Display for SearchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyRequest => write!(f, "provide a non-empty 'query' and/or 'query_vector'"),
            Self::MissingQuery => write!(f, "mode 'bm25' requires a non-empty 'query'"),
            Self::MissingVector => write!(f, "mode 'vector' requires 'query_vector'"),
            Self::DimensionMismatch { expected, got } => {
                write!(f, "query_vector has {got} dims, expected {expected}")
            }
            Self::InvalidVector => write!(f, "query_vector is zero or contains non-finite values"),
            Self::InvalidAlpha(a) => write!(f, "alpha must be within [0.0, 1.0], got {a}"),
        }
    }
}

impl std::error::Error for SearchError {}

// ---------------------------------------------------------------------------
// The index
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchIndex {
    dims: usize,
    docs: Vec<Option<StoredDoc>>,
    id_to_slot: HashMap<String, u32>,
    postings: HashMap<String, Vec<Posting>>,
    total_len: u64,
    live_docs: u32,
    category_counts: BTreeMap<String, u32>,
    term_trie: Trie,
    word_trie: Trie,
}

impl Default for SearchIndex {
    fn default() -> Self {
        Self::new(DEFAULT_VECTOR_DIM)
    }
}

/// The text that feeds the inverted index for a document.
fn index_text(doc: &Document) -> String {
    format!("{}\n{}\n{}", doc.title, doc.tags.join(" "), doc.content)
}

/// Adaptive fuzzy budget: short terms tolerate fewer edits.
fn max_edits_for(term: &str) -> usize {
    match term.chars().count() {
        0..=2 => 0,
        3..=4 => 1,
        _ => MAX_EDIT_DISTANCE,
    }
}

impl SearchIndex {
    pub fn new(dims: usize) -> Self {
        Self {
            dims,
            docs: Vec::new(),
            id_to_slot: HashMap::new(),
            postings: HashMap::new(),
            total_len: 0,
            live_docs: 0,
            category_counts: BTreeMap::new(),
            term_trie: Trie::new(),
            word_trie: Trie::new(),
        }
    }

    pub fn dims(&self) -> usize {
        self.dims
    }

    pub fn len(&self) -> usize {
        self.live_docs as usize
    }

    pub fn is_empty(&self) -> bool {
        self.live_docs == 0
    }

    pub fn contains(&self, id: &str) -> bool {
        self.id_to_slot.contains_key(id)
    }

    pub fn get(&self, id: &str) -> Option<&Document> {
        let slot = *self.id_to_slot.get(id)?;
        self.stored(slot).map(|s| &s.doc)
    }

    fn stored(&self, slot: u32) -> Option<&StoredDoc> {
        self.docs.get(slot as usize).and_then(Option::as_ref)
    }

    // ----- ingestion -------------------------------------------------------

    /// Validate + analyze one document. Pure: safe to run outside any lock.
    pub fn prepare(input: IngestDocument, dims: usize) -> Result<PreparedDoc, IndexError> {
        let id = input.id.trim().to_string();
        if id.is_empty() {
            return Err(IndexError::EmptyId);
        }
        let vector = match input.vector {
            None => None,
            Some(mut v) => {
                if v.len() != dims {
                    return Err(IndexError::DimensionMismatch { id, expected: dims, got: v.len() });
                }
                if v.iter().any(|x| !x.is_finite()) || !scoring::l2_normalize(&mut v) {
                    return Err(IndexError::InvalidVector { id });
                }
                Some(v)
            }
        };
        let doc = Document {
            id,
            title: input.title.trim().to_string(),
            content: input.content,
            category: input.category.trim().to_lowercase(),
            tags: input
                .tags
                .into_iter()
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty())
                .collect(),
            year: input.year,
        };
        let analysis = tokenizer::analyze(&index_text(&doc));
        Ok(PreparedDoc { doc, vector, analysis })
    }

    /// Prepare a batch in parallel with rayon.
    pub fn prepare_batch(
        inputs: Vec<IngestDocument>,
        dims: usize,
    ) -> Result<Vec<PreparedDoc>, IndexError> {
        inputs.into_par_iter().map(|d| Self::prepare(d, dims)).collect()
    }

    /// Commit prepared docs atomically w.r.t. the capacity check: either the
    /// whole batch fits under `max_docs` (counting only new ids) or nothing
    /// is inserted. Existing ids are upserted.
    pub fn commit_batch(
        &mut self,
        prepared: Vec<PreparedDoc>,
        max_docs: usize,
    ) -> Result<BatchOutcome, IndexError> {
        let new_ids: HashSet<&str> = prepared
            .iter()
            .map(|p| p.doc.id.as_str())
            .filter(|id| !self.id_to_slot.contains_key(*id))
            .collect();
        let attempted = self.len() + new_ids.len();
        if attempted > max_docs {
            return Err(IndexError::CapacityExceeded { limit: max_docs, attempted });
        }
        let mut outcome = BatchOutcome { inserted: 0, updated: 0 };
        for p in prepared {
            if self.insert_prepared(p) {
                outcome.updated += 1;
            } else {
                outcome.inserted += 1;
            }
        }
        Ok(outcome)
    }

    /// Prepare + commit in one call.
    pub fn add_documents(
        &mut self,
        inputs: Vec<IngestDocument>,
        max_docs: usize,
    ) -> Result<BatchOutcome, IndexError> {
        let prepared = Self::prepare_batch(inputs, self.dims)?;
        self.commit_batch(prepared, max_docs)
    }

    /// Insert or replace. Returns `true` if an existing doc was replaced.
    fn insert_prepared(&mut self, p: PreparedDoc) -> bool {
        let PreparedDoc { doc, vector, analysis } = p;
        let (slot, updated) = match self.id_to_slot.get(&doc.id) {
            Some(&slot) => {
                self.unindex_slot(slot);
                (slot, true)
            }
            None => {
                let slot = self.docs.len() as u32;
                self.docs.push(None);
                self.id_to_slot.insert(doc.id.clone(), slot);
                (slot, false)
            }
        };
        for (term, stats) in analysis.terms {
            self.term_trie.insert(&term, 1);
            let list = self.postings.entry(term).or_default();
            let posting = Posting { doc: slot, tf: stats.tf, positions: stats.positions };
            match list.binary_search_by_key(&slot, |p| p.doc) {
                Ok(i) => list[i] = posting,
                Err(i) => list.insert(i, posting),
            }
        }
        for word in &analysis.surface_words {
            self.word_trie.insert(word, 1);
        }
        *self.category_counts.entry(doc.category.clone()).or_insert(0) += 1;
        self.total_len += u64::from(analysis.length);
        self.live_docs += 1;
        self.docs[slot as usize] = Some(StoredDoc { doc, len: analysis.length, vector });
        updated
    }

    /// Remove a slot's postings, trie weights and counters. Re-analysis is
    /// deterministic, so it reproduces exactly the terms that were indexed.
    fn unindex_slot(&mut self, slot: u32) {
        let Some(stored) = self.docs.get_mut(slot as usize).and_then(Option::take) else {
            return;
        };
        let analysis = tokenizer::analyze(&index_text(&stored.doc));
        for term in analysis.terms.keys() {
            let mut now_empty = false;
            if let Some(list) = self.postings.get_mut(term) {
                if let Ok(i) = list.binary_search_by_key(&slot, |p| p.doc) {
                    list.remove(i);
                }
                now_empty = list.is_empty();
            }
            if now_empty {
                self.postings.remove(term);
            }
            self.term_trie.decrement(term, 1);
        }
        for word in &analysis.surface_words {
            self.word_trie.decrement(word, 1);
        }
        if let Some(count) = self.category_counts.get_mut(&stored.doc.category) {
            *count -= 1;
            if *count == 0 {
                self.category_counts.remove(&stored.doc.category);
            }
        }
        self.total_len -= u64::from(stored.len);
        self.live_docs -= 1;
    }

    /// Delete a document by id. Returns `true` if it existed.
    pub fn remove(&mut self, id: &str) -> bool {
        match self.id_to_slot.remove(id) {
            Some(slot) => {
                self.unindex_slot(slot);
                true
            }
            None => false,
        }
    }

    // ----- query side ------------------------------------------------------

    /// Map query text to weighted index terms. Exact terms weigh 1.0; a term
    /// with zero postings falls back to its closest vocabulary neighbours
    /// within the Levenshtein budget, weighted `1 / (1 + distance)`.
    fn resolve_query_terms(&self, query: &str) -> (Vec<(String, f32)>, Vec<QueryExpansion>) {
        let mut weighted: Vec<(String, f32)> = Vec::new();
        let mut expansions = Vec::new();
        let mut push = |term: String, w: f32| match weighted.iter_mut().find(|(t, _)| *t == term) {
            Some(existing) => existing.1 = existing.1.max(w),
            None => weighted.push((term, w)),
        };
        for term in tokenizer::query_terms(query) {
            if self.postings.contains_key(&term) {
                push(term, 1.0);
                continue;
            }
            let matches: Vec<FuzzyTerm> = self
                .term_trie
                .fuzzy_search(&term, max_edits_for(&term))
                .into_iter()
                .take(MAX_FUZZY_EXPANSIONS)
                .map(|m| FuzzyTerm { term: m.term, distance: m.distance })
                .collect();
            for m in &matches {
                push(m.term.clone(), 1.0 / (1.0 + m.distance as f32));
            }
            expansions.push(QueryExpansion { query_term: term, expansions: matches });
        }
        (weighted, expansions)
    }

    /// BM25 over all docs, best first, positive scores only.
    fn bm25_ranked(&self, terms: &[(String, f32)]) -> Vec<(u32, f32)> {
        if terms.is_empty() || self.live_docs == 0 {
            return Vec::new();
        }
        let n = self.live_docs;
        let avg_dl = self.total_len as f32 / n as f32;
        let mut acc = vec![0.0f32; self.docs.len()];
        let mut touched = Vec::new();
        for (term, weight) in terms {
            let Some(list) = self.postings.get(term) else { continue };
            let idf = scoring::idf(n, list.len() as u32);
            for p in list {
                let Some(stored) = self.stored(p.doc) else { continue };
                let slot = p.doc as usize;
                if acc[slot] == 0.0 {
                    touched.push(p.doc);
                }
                acc[slot] += weight * scoring::bm25_term(p.tf, stored.len, avg_dl, idf);
            }
        }
        let mut ranked: Vec<(u32, f32)> = touched.into_iter().map(|s| (s, acc[s as usize])).collect();
        scoring::rank_desc(&mut ranked);
        ranked
    }

    /// Cosine similarity (dot product of unit vectors) for every doc that has
    /// a vector, best first.
    fn vector_ranked(&self, q: &[f32]) -> Vec<(u32, f32)> {
        let score = |(slot, d): (usize, &Option<StoredDoc>)| {
            d.as_ref()
                .and_then(|d| d.vector.as_deref())
                .map(|v| (slot as u32, scoring::dot(q, v)))
        };
        let mut ranked: Vec<(u32, f32)> = if self.docs.len() >= PARALLEL_VECTOR_THRESHOLD {
            self.docs.par_iter().enumerate().filter_map(score).collect()
        } else {
            self.docs.iter().enumerate().filter_map(score).collect()
        };
        scoring::rank_desc(&mut ranked);
        ranked
    }

    fn normalize_query_vector(&self, v: &[f32]) -> Result<Vec<f32>, SearchError> {
        if v.len() != self.dims {
            return Err(SearchError::DimensionMismatch { expected: self.dims, got: v.len() });
        }
        let mut q = v.to_vec();
        if q.iter().any(|x| !x.is_finite()) || !scoring::l2_normalize(&mut q) {
            return Err(SearchError::InvalidVector);
        }
        Ok(q)
    }

    fn matched_terms(&self, slot: u32, terms: &[(String, f32)]) -> Vec<String> {
        terms
            .iter()
            .filter(|(t, _)| {
                self.postings
                    .get(t)
                    .is_some_and(|l| l.binary_search_by_key(&slot, |p| p.doc).is_ok())
            })
            .map(|(t, _)| t.clone())
            .collect()
    }

    pub fn search(&self, req: &SearchRequest) -> Result<SearchResponse, SearchError> {
        let started = Instant::now();
        if !req.alpha.is_finite() || !(0.0..=1.0).contains(&req.alpha) {
            return Err(SearchError::InvalidAlpha(req.alpha));
        }
        let top_k = req.top_k.clamp(1, MAX_TOP_K);
        let query = req.query.trim();
        let qvec = req.query_vector.as_deref().map(|v| self.normalize_query_vector(v)).transpose()?;

        let mode_used = match req.mode {
            SearchMode::Bm25 if query.is_empty() => return Err(SearchError::MissingQuery),
            SearchMode::Vector if qvec.is_none() => return Err(SearchError::MissingVector),
            SearchMode::Hybrid => match (query.is_empty(), qvec.is_some()) {
                (false, true) => SearchMode::Hybrid,
                (false, false) => SearchMode::Bm25,
                (true, true) => SearchMode::Vector,
                (true, false) => return Err(SearchError::EmptyRequest),
            },
            m => m,
        };
        let category = req
            .category
            .as_deref()
            .map(str::trim)
            .filter(|c| !c.is_empty())
            .map(str::to_lowercase);

        let (terms, expanded_terms) = self.resolve_query_terms(query);
        // Both signals are computed when available so every hit carries a
        // full score breakdown; `mode_used` only decides the ranking.
        let bm25_all = self.bm25_ranked(&terms);
        let vec_all = qvec.as_deref().map(|q| self.vector_ranked(q)).unwrap_or_default();
        let window = top_k.max(RRF_WINDOW);

        // Facets over the candidate set of the active mode, pre-filter.
        let mut candidates: HashSet<u32> = HashSet::new();
        if mode_used != SearchMode::Vector {
            candidates.extend(bm25_all.iter().map(|x| x.0));
        }
        if mode_used != SearchMode::Bm25 {
            candidates.extend(vec_all.iter().take(window).map(|x| x.0));
        }
        let mut facets: BTreeMap<String, u32> = BTreeMap::new();
        for slot in &candidates {
            if let Some(s) = self.stored(*slot) {
                *facets.entry(s.doc.category.clone()).or_insert(0) += 1;
            }
        }

        let in_category = |slot: u32| {
            category
                .as_deref()
                .is_none_or(|c| self.stored(slot).is_some_and(|s| s.doc.category == c))
        };
        let bm25_list: Vec<(u32, f32)> = bm25_all.into_iter().filter(|x| in_category(x.0)).collect();
        let vec_list: Vec<(u32, f32)> = vec_all.into_iter().filter(|x| in_category(x.0)).collect();

        let ranks = |list: &[(u32, f32)]| -> HashMap<u32, (usize, f32)> {
            list.iter().enumerate().map(|(i, &(s, sc))| (s, (i + 1, sc))).collect()
        };
        let bm25_ranks = ranks(&bm25_list);
        let vec_ranks = ranks(&vec_list);

        let (ranked, total_hits) = match mode_used {
            SearchMode::Bm25 => {
                let total = bm25_list.len();
                (bm25_list, total)
            }
            SearchMode::Vector => {
                let total = vec_list.len();
                (vec_list, total)
            }
            SearchMode::Hybrid => {
                let b: Vec<u32> = bm25_list.iter().take(window).map(|x| x.0).collect();
                let v: Vec<u32> = vec_list.iter().take(window).map(|x| x.0).collect();
                let fused =
                    scoring::reciprocal_rank_fusion(&[(&b, req.alpha), (&v, 1.0 - req.alpha)], RRF_K);
                let total = fused.len();
                (fused, total)
            }
        };

        let hits = ranked
            .into_iter()
            .take(top_k)
            .filter_map(|(slot, score)| {
                let stored = self.stored(slot)?;
                let matched_terms = self.matched_terms(slot, &terms);
                let snippet = make_snippet(&stored.doc.content, &matched_terms);
                let bm25 = bm25_ranks.get(&slot);
                let vect = vec_ranks.get(&slot);
                Some(Hit {
                    id: stored.doc.id.clone(),
                    title: stored.doc.title.clone(),
                    category: stored.doc.category.clone(),
                    tags: stored.doc.tags.clone(),
                    year: stored.doc.year,
                    score,
                    bm25_score: bm25.map(|x| x.1),
                    bm25_rank: bm25.map(|x| x.0),
                    vector_score: vect.map(|x| x.1),
                    vector_rank: vect.map(|x| x.0),
                    rrf_score: (mode_used == SearchMode::Hybrid).then_some(score),
                    matched_terms,
                    snippet,
                })
            })
            .collect();

        Ok(SearchResponse {
            query: query.to_string(),
            mode: req.mode,
            mode_used,
            alpha: req.alpha,
            category,
            total_hits,
            took_us: started.elapsed().as_micros() as u64,
            query_terms: tokenizer::query_terms(query),
            expanded_terms,
            facets,
            hits,
        })
    }

    /// Complete the last (partially typed) word of `q` from the surface
    /// vocabulary, ranked by document frequency.
    pub fn autocomplete(&self, q: &str, limit: usize) -> AutocompleteResponse {
        let started = Instant::now();
        let limit = limit.clamp(1, MAX_AUTOCOMPLETE);
        let lower = q.to_lowercase();
        let (head, prefix) = match tokenizer::word_spans(&lower).last() {
            // Only complete when the cursor is still inside the last word.
            Some(&(s, e)) if e == lower.len() => (&lower[..s], &lower[s..e]),
            _ => (lower.as_str(), ""),
        };
        let suggest = |term: String, doc_freq: u32, distance: usize| Suggestion {
            text: format!("{head}{term}"),
            term,
            doc_freq,
            distance,
        };
        let mut suggestions: Vec<Suggestion> = self
            .word_trie
            .prefix_search(prefix, limit)
            .into_iter()
            .map(|(term, doc_freq)| suggest(term, doc_freq, 0))
            .collect();
        // Typo fallback: when nothing starts with the fragment, offer the
        // closest whole words by Levenshtein distance (adaptive budget <= 2).
        if suggestions.is_empty() {
            suggestions = self
                .word_trie
                .fuzzy_search(prefix, max_edits_for(prefix))
                .into_iter()
                .take(limit)
                .map(|m| suggest(m.term, m.weight, m.distance))
                .collect();
        }
        AutocompleteResponse {
            query: q.to_string(),
            prefix: prefix.to_string(),
            suggestions,
            took_us: started.elapsed().as_micros() as u64,
        }
    }

    pub fn stats(&self) -> IndexStats {
        use std::mem::size_of;
        let live = self.docs.iter().flatten();
        let docs_bytes: usize = live
            .clone()
            .map(|s| {
                s.doc.id.capacity()
                    + s.doc.title.capacity()
                    + s.doc.content.capacity()
                    + s.doc.category.capacity()
                    + s.doc.tags.iter().map(|t| t.capacity() + size_of::<String>()).sum::<usize>()
                    + s.vector.as_ref().map_or(0, |v| v.capacity() * size_of::<f32>())
            })
            .sum::<usize>()
            + self.docs.capacity() * size_of::<Option<StoredDoc>>();
        let postings_bytes: usize = self
            .postings
            .iter()
            .map(|(k, list)| {
                k.capacity()
                    + size_of::<(String, Vec<Posting>)>()
                    + list.capacity() * size_of::<Posting>()
                    + list.iter().map(|p| p.positions.capacity() * size_of::<u32>()).sum::<usize>()
            })
            .sum();
        let id_map_bytes: usize = self
            .id_to_slot
            .keys()
            .map(|k| k.capacity() + size_of::<(String, u32)>())
            .sum();
        IndexStats {
            doc_count: self.len(),
            vocab_size: self.postings.len(),
            autocomplete_words: self.word_trie.len(),
            vector_dims: self.dims,
            vectors_stored: live.filter(|s| s.vector.is_some()).count(),
            total_tokens: self.total_len,
            avg_doc_len: if self.live_docs == 0 { 0.0 } else { self.total_len as f32 / self.live_docs as f32 },
            approx_memory_bytes: docs_bytes
                + postings_bytes
                + id_map_bytes
                + self.term_trie.memory_bytes()
                + self.word_trie.memory_bytes(),
            categories: self.category_counts.clone(),
        }
    }
}

// ---------------------------------------------------------------------------
// Snippets
// ---------------------------------------------------------------------------

/// Escape HTML and collapse whitespace runs into a single space.
fn push_escaped(out: &mut String, text: &str) {
    let mut in_ws = false;
    for c in text.chars() {
        if c.is_whitespace() {
            if !in_ws {
                out.push(' ');
            }
            in_ws = true;
            continue;
        }
        in_ws = false;
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(c),
        }
    }
}

/// Pick the `SNIPPET_WORDS`-word window with the most matched words (anchored
/// a few words before a hit) and wrap matches in `<mark>`.
fn make_snippet(content: &str, matched: &[String]) -> String {
    let spans = tokenizer::word_spans(content);
    if spans.is_empty() {
        return String::new();
    }
    let wanted: HashSet<&str> = matched.iter().map(String::as_str).collect();
    let is_hit: Vec<bool> = spans
        .iter()
        .map(|&(s, e)| {
            !wanted.is_empty()
                && tokenizer::normalize_word(&content[s..e]).is_some_and(|(_, t)| wanted.contains(t.as_str()))
        })
        .collect();
    let w = SNIPPET_WORDS.min(spans.len());
    let max_start = spans.len() - w;
    let mut best = (0usize, 0usize); // (hits, start)
    for (i, _) in is_hit.iter().enumerate().filter(|(_, h)| **h) {
        let start = i.saturating_sub(SNIPPET_LEAD).min(max_start);
        let count = is_hit[start..start + w].iter().filter(|h| **h).count();
        if count > best.0 {
            best = (count, start);
        }
    }
    let start = best.1;
    let mut out = String::new();
    if start > 0 {
        out.push('…');
    }
    let mut cursor = spans[start].0;
    for i in start..start + w {
        let (s, e) = spans[i];
        push_escaped(&mut out, &content[cursor..s]);
        if is_hit[i] {
            out.push_str("<mark>");
            push_escaped(&mut out, &content[s..e]);
            out.push_str("</mark>");
        } else {
            push_escaped(&mut out, &content[s..e]);
        }
        cursor = e;
    }
    if start + w < spans.len() {
        out.push('…');
    }
    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn doc(id: &str, title: &str, content: &str, category: &str) -> IngestDocument {
        IngestDocument {
            id: id.into(),
            title: title.into(),
            content: content.into(),
            category: category.into(),
            tags: vec![],
            year: Some(2024),
            vector: None,
        }
    }

    pub(crate) fn with_vec(mut d: IngestDocument, v: Vec<f32>) -> IngestDocument {
        d.vector = Some(v);
        d
    }

    /// 384-dim vector with the given (dimension, value) components.
    pub(crate) fn vec384(components: &[(usize, f32)]) -> Vec<f32> {
        let mut v = vec![0.0; DEFAULT_VECTOR_DIM];
        for &(i, x) in components {
            v[i] = x;
        }
        v
    }

    pub(crate) fn build(docs: Vec<IngestDocument>) -> SearchIndex {
        let mut idx = SearchIndex::default();
        idx.add_documents(docs, usize::MAX).unwrap();
        idx
    }

    fn bm25(query: &str) -> SearchRequest {
        SearchRequest { query: query.into(), mode: SearchMode::Bm25, ..Default::default() }
    }

    fn ids(resp: &SearchResponse) -> Vec<&str> {
        resp.hits.iter().map(|h| h.id.as_str()).collect()
    }

    #[test]
    fn bm25_higher_term_frequency_ranks_first() {
        let idx = build(vec![
            doc("b", "", "rust memory safety", "rust"),
            doc("a", "", "rust rust rust memory", "rust"),
            doc("c", "", "python garbage collector", "python"),
        ]);
        let r = idx.search(&bm25("rust")).unwrap();
        assert_eq!(ids(&r), vec!["a", "b"]);
        assert!(r.hits[0].bm25_score > r.hits[1].bm25_score);
        assert_eq!(r.total_hits, 2);
    }

    #[test]
    fn bm25_rare_term_beats_common_term() {
        // "rust" appears in 5/6 docs (low IDF); "async" in 1/6 (high IDF).
        let idx = build(vec![
            doc("f1", "", "rust ownership borrowing", "rust"),
            doc("f2", "", "rust lifetimes", "rust"),
            doc("f3", "", "rust traits generics", "rust"),
            doc("f4", "", "rust macros", "rust"),
            doc("x", "", "rust rust compiler design", "rust"),
            doc("y", "", "async executor compiler design", "rust"),
        ]);
        let r = idx.search(&bm25("rust async")).unwrap();
        assert_eq!(r.hits[0].id, "y", "rare term 'async' dominates");
        // Among docs matching only 'rust', higher tf wins.
        assert_eq!(r.hits[1].id, "x");
        assert_eq!(r.total_hits, 6);
    }

    #[test]
    fn bm25_shorter_document_wins_at_equal_tf() {
        let idx = build(vec![
            doc("long", "", "raft consensus leader election log replication snapshot term vote quorum", "distributed-systems"),
            doc("short", "", "raft consensus", "distributed-systems"),
            doc("other", "", "paxos acceptors", "distributed-systems"),
        ]);
        let r = idx.search(&bm25("raft")).unwrap();
        assert_eq!(ids(&r), vec!["short", "long"]);
    }

    #[test]
    fn exact_bm25_matches_hand_computed_score() {
        let idx = build(vec![
            doc("a", "", "vector index", "ai-ml"),
            doc("b", "", "vector vector search engine", "ai-ml"),
        ]);
        let r = idx.search(&bm25("search")).unwrap();
        // N=2, df=1, dl=4, avgdl=3
        let idf = (1.0f32 + 1.5 / 1.5).ln();
        let norm = 1.0 - 0.75 + 0.75 * (4.0 / 3.0);
        let want = idf * 2.5 / (1.0 + 1.5 * norm);
        assert!((r.hits[0].bm25_score.unwrap() - want).abs() < 1e-5);
    }

    #[test]
    fn typo_recovers_via_levenshtein_fuzzy_fallback() {
        let idx = build(vec![
            doc("db", "Database indexing", "B-tree database indexes speed up lookups", "databases"),
            doc("rs", "Rust ownership", "ownership and borrowing rules", "rust"),
        ]);
        // 1 edit: "databse" -> stem "databs" -> vocab "databas"
        let r = idx.search(&bm25("databse")).unwrap();
        assert_eq!(ids(&r), vec!["db"]);
        assert_eq!(r.expanded_terms[0].query_term, "databs");
        assert_eq!(r.expanded_terms[0].expansions[0], FuzzyTerm { term: "databas".into(), distance: 1 });
        assert_eq!(r.hits[0].matched_terms, vec!["databas"]);

        // 2 edits: "ownrshp" -> "ownership"
        let r = idx.search(&bm25("ownrshp")).unwrap();
        assert_eq!(ids(&r), vec!["rs"]);
        assert_eq!(r.expanded_terms[0].expansions[0].distance, 2);

        // Exact matches never trigger fuzzy expansion.
        let r = idx.search(&bm25("database")).unwrap();
        assert!(r.expanded_terms.is_empty());

        // Beyond 2 edits: no recovery.
        let r = idx.search(&bm25("dtbsxx")).unwrap();
        assert!(r.hits.is_empty());
    }

    #[test]
    fn fuzzy_expansion_scores_below_exact_match() {
        let idx = build(vec![
            doc("exact", "", "tokio runtime", "rust"),
            doc("near", "", "tokyo travel", "rust"),
        ]);
        // "tokio" exists exactly -> only exact doc, no expansion
        let r = idx.search(&bm25("tokio")).unwrap();
        assert_eq!(ids(&r), vec!["exact"]);
        // "tokioo" doesn't exist -> expands to tokio (d=1) and tokyo (d=2)
        let r = idx.search(&bm25("tokioo")).unwrap();
        assert_eq!(ids(&r), vec!["exact", "near"]);
    }

    #[test]
    fn prefix_autocomplete_through_index() {
        let idx = build(vec![
            doc("1", "", "ownership rules", "rust"),
            doc("2", "", "ownership and borrowing", "rust"),
            doc("3", "", "owner field", "rust"),
            doc("4", "", "python owls", "python"),
        ]);
        let r = idx.autocomplete("Rust OWN", 8);
        assert_eq!(r.prefix, "own");
        let texts: Vec<&str> = r.suggestions.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(texts, vec!["rust ownership", "rust owner"]);
        assert_eq!(r.suggestions[0].doc_freq, 2);
        assert_eq!(idx.autocomplete("ow", 1).suggestions.len(), 1);
        // Trailing space: the word is finished, nothing to complete.
        assert!(idx.autocomplete("own ", 8).suggestions.is_empty());
        // Stopwords never appear as suggestions.
        assert!(idx.autocomplete("an", 8).suggestions.is_empty());
        assert!(r.suggestions.iter().all(|s| s.distance == 0));
    }

    #[test]
    fn fuzzy_autocomplete_fallback_for_typos() {
        let idx = build(vec![
            doc("1", "", "tokio runtime", "rust"),
            doc("2", "", "tokio tasks", "rust"),
            doc("3", "", "raft consensus", "distributed-systems"),
        ]);
        // No word starts with "tokoi": fall back to edit distance.
        let r = idx.autocomplete("async tokoi", 8);
        assert_eq!(r.suggestions[0].text, "async tokio");
        assert_eq!(r.suggestions[0].distance, 2);
        assert_eq!(r.suggestions[0].doc_freq, 2);
        // 4-char fragment gets a 1-edit budget.
        let r = idx.autocomplete("rafy", 8);
        assert_eq!(r.suggestions.iter().map(|s| s.term.as_str()).collect::<Vec<_>>(), vec!["raft"]);
        assert_eq!(r.suggestions[0].distance, 1);
        // Real prefixes never trigger the fallback; tiny fragments get no budget.
        assert!(idx.autocomplete("tok", 8).suggestions.iter().all(|s| s.distance == 0));
        assert!(idx.autocomplete("zq", 8).suggestions.is_empty());
    }

    #[test]
    fn category_facet_filtering() {
        let idx = build(vec![
            doc("r1", "", "memory allocator arenas", "rust"),
            doc("r2", "", "memory safety", "Rust"),
            doc("p1", "", "memory reference counting", "python"),
            doc("d1", "", "btree pages", "databases"),
        ]);
        let r = idx
            .search(&SearchRequest { category: Some("python".into()), ..bm25("memory") })
            .unwrap();
        assert_eq!(ids(&r), vec!["p1"]);
        assert_eq!(r.total_hits, 1);
        // Facets describe the unfiltered candidate set (categories lowercased).
        assert_eq!(r.facets.get("rust"), Some(&2));
        assert_eq!(r.facets.get("python"), Some(&1));
        assert_eq!(r.facets.get("databases"), None);

        let r = idx
            .search(&SearchRequest { category: Some("RUST".into()), ..bm25("memory") })
            .unwrap();
        assert!(r.hits.iter().all(|h| h.category == "rust"));
        assert_eq!(r.hits.len(), 2);
    }

    #[test]
    fn cosine_vector_ordering() {
        let idx = build(vec![
            with_vec(doc("same", "", "a", "ai-ml"), vec384(&[(0, 1.0)])),
            // un-normalized on purpose: normalized to (0.8, 0.6)
            with_vec(doc("close", "", "b", "ai-ml"), vec384(&[(0, 8.0), (1, 6.0)])),
            with_vec(doc("orthogonal", "", "c", "ai-ml"), vec384(&[(1, 1.0)])),
            with_vec(doc("opposite", "", "d", "ai-ml"), vec384(&[(0, -1.0)])),
            doc("novec", "", "e", "ai-ml"),
        ]);
        let r = idx
            .search(&SearchRequest {
                mode: SearchMode::Vector,
                query_vector: Some(vec384(&[(0, 3.0)])),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(r.mode_used, SearchMode::Vector);
        assert_eq!(ids(&r), vec!["same", "close", "orthogonal", "opposite"]);
        let scores: Vec<f32> = r.hits.iter().map(|h| h.vector_score.unwrap()).collect();
        for (got, want) in scores.iter().zip([1.0, 0.8, 0.0, -1.0]) {
            assert!((got - want).abs() < 1e-5, "{got} vs {want}");
        }
    }

    fn rrf_fixture() -> SearchIndex {
        build(vec![
            // BM25 #1, no vector at all
            doc("lexical", "", "consensus consensus raft", "distributed-systems"),
            // BM25 #2 and vector #2
            with_vec(
                doc("both", "", "consensus protocol overview", "distributed-systems"),
                vec384(&[(0, 0.9), (1, 0.43)]),
            ),
            // vector #1, no lexical match
            with_vec(doc("semantic", "", "paxos acceptors", "distributed-systems"), vec384(&[(0, 1.0)])),
            // vector #3, no lexical match
            with_vec(doc("far", "", "sourdough bread", "distributed-systems"), vec384(&[(1, 1.0)])),
        ])
    }

    fn hybrid(alpha: f32) -> SearchRequest {
        SearchRequest {
            query: "consensus".into(),
            query_vector: Some(vec384(&[(0, 1.0)])),
            mode: SearchMode::Hybrid,
            alpha,
            ..Default::default()
        }
    }

    #[test]
    fn rrf_blends_bm25_and_vector_rankings() {
        let idx = rrf_fixture();
        let r = idx.search(&hybrid(0.5)).unwrap();
        assert_eq!(r.mode_used, SearchMode::Hybrid);
        // 2nd in both lists beats 1st-in-one-list-only.
        assert_eq!(r.hits[0].id, "both");
        let both = &r.hits[0];
        assert_eq!((both.bm25_rank, both.vector_rank), (Some(2), Some(2)));
        assert!((both.rrf_score.unwrap() - 1.0 / 62.0).abs() < 1e-6);
        // Every hit's rrf_score is reproducible from its reported ranks.
        for h in &r.hits {
            let part = |rank: Option<usize>| rank.map_or(0.0, |k| 0.5 / (60.0 + k as f32));
            let want = part(h.bm25_rank) + part(h.vector_rank);
            assert!((h.rrf_score.unwrap() - want).abs() < 1e-6, "{}", h.id);
            assert_eq!(h.score, h.rrf_score.unwrap());
        }
        assert_eq!(r.total_hits, 4);
    }

    #[test]
    fn rrf_alpha_extremes_reduce_to_single_ranking() {
        let idx = rrf_fixture();
        let pure_bm25 = idx.search(&hybrid(1.0)).unwrap();
        assert_eq!(ids(&pure_bm25), vec!["lexical", "both"]);
        let bm25_only = idx.search(&SearchRequest { mode: SearchMode::Bm25, ..hybrid(0.5) }).unwrap();
        assert_eq!(ids(&pure_bm25), ids(&bm25_only));

        let pure_vec = idx.search(&hybrid(0.0)).unwrap();
        assert_eq!(ids(&pure_vec), vec!["semantic", "both", "far"]);
        let vec_only = idx.search(&SearchRequest { mode: SearchMode::Vector, ..hybrid(0.5) }).unwrap();
        assert_eq!(ids(&pure_vec), ids(&vec_only));

        // Moving alpha towards BM25 promotes the lexical-only doc over the
        // semantic-only one.
        let lean_bm25 = idx.search(&hybrid(0.7)).unwrap();
        let pos = |r: &SearchResponse, id| r.hits.iter().position(|h| h.id == id).unwrap();
        assert!(pos(&lean_bm25, "lexical") < pos(&lean_bm25, "semantic"));
        let lean_vec = idx.search(&hybrid(0.3)).unwrap();
        assert!(pos(&lean_vec, "semantic") < pos(&lean_vec, "lexical"));
    }

    #[test]
    fn hybrid_degrades_gracefully_and_validates() {
        let idx = rrf_fixture();
        let r = idx.search(&SearchRequest { query: "consensus".into(), ..Default::default() }).unwrap();
        assert_eq!(r.mode_used, SearchMode::Bm25);
        assert_eq!(idx.search(&SearchRequest::default()).unwrap_err(), SearchError::EmptyRequest);
        assert_eq!(
            idx.search(&SearchRequest { mode: SearchMode::Vector, ..bm25("x") }).unwrap_err(),
            SearchError::MissingVector
        );
        assert!(matches!(
            idx.search(&SearchRequest { alpha: 1.5, ..hybrid(0.5) }),
            Err(SearchError::InvalidAlpha(_))
        ));
        assert_eq!(
            idx.search(&SearchRequest { query_vector: Some(vec![1.0; 3]), ..hybrid(0.5) }).unwrap_err(),
            SearchError::DimensionMismatch { expected: 384, got: 3 }
        );
    }

    #[test]
    fn upsert_replaces_postings_and_vocab() {
        let mut idx = build(vec![doc("x", "", "alpha particles", "ai-ml")]);
        idx.add_documents(vec![doc("x", "", "beta decay", "python")], usize::MAX).unwrap();
        assert_eq!(idx.len(), 1);
        assert!(idx.search(&bm25("alpha")).unwrap().hits.is_empty());
        assert_eq!(ids(&idx.search(&bm25("beta")).unwrap()), vec!["x"]);
        assert!(idx.autocomplete("alp", 5).suggestions.is_empty());
        let stats = idx.stats();
        assert_eq!(stats.vocab_size, 2);
        assert_eq!(stats.categories.get("ai-ml"), None);
        assert_eq!(stats.categories.get("python"), Some(&1));

        assert!(idx.remove("x"));
        assert!(idx.is_empty());
        assert_eq!(idx.stats().vocab_size, 0);
        assert_eq!(idx.stats().total_tokens, 0);
    }

    #[test]
    fn enforces_max_doc_limit_atomically() {
        let mut idx = build(vec![doc("a", "", "one", "rust")]);
        let err = idx
            .add_documents(vec![doc("b", "", "two", "rust"), doc("c", "", "three", "rust")], 2)
            .unwrap_err();
        assert_eq!(err, IndexError::CapacityExceeded { limit: 2, attempted: 3 });
        assert_eq!(idx.len(), 1, "nothing inserted on failure");
        // Upserting an existing id doesn't consume capacity.
        let out = idx
            .add_documents(vec![doc("a", "", "uno", "rust"), doc("b", "", "two", "rust")], 2)
            .unwrap();
        assert_eq!(out, BatchOutcome { inserted: 1, updated: 1 });
    }

    #[test]
    fn rejects_bad_vectors() {
        let mut idx = SearchIndex::default();
        let e = idx.add_documents(vec![with_vec(doc("v", "", "", ""), vec![1.0; 10])], 10).unwrap_err();
        assert!(matches!(e, IndexError::DimensionMismatch { got: 10, .. }));
        let e = idx.add_documents(vec![with_vec(doc("v", "", "", ""), vec384(&[]))], 10).unwrap_err();
        assert!(matches!(e, IndexError::InvalidVector { .. }));
        let e = idx.add_documents(vec![doc("  ", "", "", "")], 10).unwrap_err();
        assert_eq!(e, IndexError::EmptyId);
    }

    #[test]
    fn snippet_highlights_and_escapes() {
        let filler = "lorem ipsum ".repeat(30);
        let content = format!("{filler} The <b>database</b> uses B-tree indexes & caching. {filler}");
        let idx = build(vec![doc("s", "", &content, "databases")]);
        let r = idx.search(&bm25("databases index")).unwrap();
        let snip = &r.hits[0].snippet;
        assert!(snip.contains("&lt;b&gt;<mark>database</mark>&lt;/b&gt;"), "{snip}");
        assert!(snip.contains("<mark>indexes</mark>"), "{snip}");
        assert!(snip.contains("&amp;"));
        assert!(snip.starts_with('…') && snip.ends_with('…'));
        assert_eq!(r.hits[0].matched_terms, vec!["databas", "index"]);
    }

    #[test]
    fn stats_report_counts() {
        let idx = rrf_fixture();
        let s = idx.stats();
        assert_eq!(s.doc_count, 4);
        assert_eq!(s.vectors_stored, 3);
        assert_eq!(s.vector_dims, 384);
        assert_eq!(s.categories.get("distributed-systems"), Some(&4));
        assert!(s.vocab_size > 5);
        assert!(s.approx_memory_bytes > 3 * 384 * 4);
    }
}
