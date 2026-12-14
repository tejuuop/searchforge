//! SearchForge engine: a from-scratch hybrid search engine.
//!
//! * [`tokenizer`] — normalization, stopwords, light stemming, positions
//! * [`trie`] — prefix trie for autocomplete + Levenshtein fuzzy expansion
//! * [`index`] — inverted index, document/vector store, query execution
//! * [`scoring`] — Okapi BM25, cosine similarity, Reciprocal Rank Fusion
//! * [`storage`] — binary snapshot save/load
//! * [`server`] — Axum HTTP routes

pub mod index;
pub mod scoring;
pub mod server;
pub mod storage;
pub mod tokenizer;
pub mod trie;
