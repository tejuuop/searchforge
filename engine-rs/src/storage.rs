//! Binary index snapshots.
//!
//! Format: 8-byte magic/version header followed by the bincode-encoded
//! [`SearchIndex`] (documents, vectors, posting lists, tries). Loading is a
//! single read + decode, with no re-tokenization, so boot stays well under
//! the 500 ms budget for the seed corpus.
//!
//! Writes go to a temp file that is fsynced, then renamed over the target, so
//! a crash mid-save never leaves a truncated snapshot behind.

use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::index::{IngestDocument, SearchIndex, DEFAULT_VECTOR_DIM};

/// Env var naming the snapshot file.
pub const SNAPSHOT_PATH_ENV: &str = "INDEX_SNAPSHOT_PATH";
pub const DEFAULT_SNAPSHOT_PATH: &str = "data/index.bin";
const MAGIC: &[u8; 8] = b"SFIDXv01";

#[derive(Debug)]
pub enum StorageError {
    Io(io::Error),
    Codec(bincode::Error),
    BadHeader,
    /// The seed corpus JSON could not be parsed or indexed.
    Seed(String),
}

impl fmt::Display for StorageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "snapshot I/O error: {e}"),
            Self::Codec(e) => write!(f, "snapshot encoding error: {e}"),
            Self::BadHeader => write!(f, "not a SearchForge snapshot (bad magic/version header)"),
            Self::Seed(msg) => write!(f, "seed corpus error: {msg}"),
        }
    }
}

impl std::error::Error for StorageError {}

impl From<io::Error> for StorageError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<bincode::Error> for StorageError {
    fn from(e: bincode::Error) -> Self {
        Self::Codec(e)
    }
}

/// Snapshot path from `INDEX_SNAPSHOT_PATH`, or the default.
pub fn snapshot_path_from_env() -> PathBuf {
    std::env::var_os(SNAPSHOT_PATH_ENV)
        .filter(|v| !v.is_empty())
        .map_or_else(|| PathBuf::from(DEFAULT_SNAPSHOT_PATH), PathBuf::from)
}

/// Atomically write `index` to `path`. Returns the snapshot size in bytes.
pub fn save(index: &SearchIndex, path: &Path) -> Result<u64, StorageError> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let mut tmp_name = path.as_os_str().to_owned();
    tmp_name.push(".tmp");
    let tmp = PathBuf::from(tmp_name);
    {
        let file = File::create(&tmp)?;
        let mut w = BufWriter::new(file);
        w.write_all(MAGIC)?;
        bincode::serialize_into(&mut w, index)?;
        let file = w.into_inner().map_err(|e| e.into_error())?;
        file.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    Ok(fs::metadata(path)?.len())
}

/// Load a snapshot written by [`save`].
pub fn load(path: &Path) -> Result<SearchIndex, StorageError> {
    let bytes = fs::read(path)?;
    let body = bytes.strip_prefix(MAGIC.as_slice()).ok_or(StorageError::BadHeader)?;
    Ok(bincode::deserialize(body)?)
}

/// The subset of `seed_corpus.json` (written by `api-py/scripts/build_seed_corpus.py`)
/// the engine needs; other top-level fields are ignored.
#[derive(Debug, Deserialize)]
struct SeedCorpus {
    #[serde(default)]
    dims: Option<usize>,
    documents: Vec<IngestDocument>,
}

/// Build an index from a seed corpus JSON file. Used at image build time
/// (`engine-rs build-snapshot`) so the container boots from a precomputed
/// binary snapshot instead of re-ingesting JSON over HTTP.
pub fn index_from_seed_json(path: &Path, max_docs: usize) -> Result<SearchIndex, StorageError> {
    let bytes = fs::read(path)?;
    let seed: SeedCorpus =
        serde_json::from_slice(&bytes).map_err(|e| StorageError::Seed(e.to_string()))?;
    if seed.documents.is_empty() {
        return Err(StorageError::Seed("corpus has no documents".into()));
    }
    let mut index = SearchIndex::new(seed.dims.unwrap_or(DEFAULT_VECTOR_DIM));
    index
        .add_documents(seed.documents, max_docs)
        .map_err(|e| StorageError::Seed(e.to_string()))?;
    Ok(index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::tests::{build, doc, vec384, with_vec};
    use crate::index::{SearchMode, SearchRequest};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(name: &str) -> PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        std::env::temp_dir()
            .join(format!("searchforge-test-{}-{nanos}", std::process::id()))
            .join(name)
    }

    #[test]
    fn snapshot_round_trip_preserves_search_results() {
        let original = build(vec![
            with_vec(doc("a", "Raft", "raft consensus leader election", "distributed-systems"), vec384(&[(0, 1.0)])),
            with_vec(doc("b", "Paxos", "paxos consensus acceptors", "distributed-systems"), vec384(&[(1, 1.0)])),
            doc("c", "Tokio", "async runtime for rust", "rust"),
        ]);
        let path = temp_path("index.bin");
        let bytes = save(&original, &path).unwrap();
        assert!(bytes > 8);
        let loaded = load(&path).unwrap();

        // Memory is capacity-based: freshly decoded Vecs carry no growth
        // slack, so a reloaded index is equal-or-smaller. Everything else
        // must match exactly.
        let (mut a, mut b) = (original.stats(), loaded.stats());
        assert!(b.approx_memory_bytes <= a.approx_memory_bytes);
        (a.approx_memory_bytes, b.approx_memory_bytes) = (0, 0);
        assert_eq!(a, b);
        assert_eq!(loaded.get("c").unwrap().title, "Tokio");

        let queries = [
            SearchRequest { query: "consensus".into(), mode: SearchMode::Bm25, ..Default::default() },
            SearchRequest {
                query: "consensus".into(),
                query_vector: Some(vec384(&[(0, 0.6), (1, 0.8)])),
                ..Default::default()
            },
            SearchRequest { query: "konsensus".into(), mode: SearchMode::Bm25, ..Default::default() },
        ];
        for q in &queries {
            let a = original.search(q).unwrap();
            let b = loaded.search(q).unwrap();
            assert_eq!(a.hits, b.hits);
            assert_eq!(a.expanded_terms, b.expanded_terms);
            assert_eq!(a.facets, b.facets);
        }
        assert_eq!(
            original.autocomplete("con", 8).suggestions,
            loaded.autocomplete("con", 8).suggestions
        );

        // Loaded index stays mutable.
        let mut loaded = loaded;
        loaded.add_documents(vec![doc("d", "", "consensus again", "rust")], usize::MAX).unwrap();
        assert_eq!(loaded.len(), 4);

        fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    #[test]
    fn builds_index_from_seed_json() {
        let path = temp_path("seed.json");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut v = vec![0.0_f32; DEFAULT_VECTOR_DIM];
        v[0] = 1.0;
        let seed = serde_json::json!({
            "model": "test", "dims": DEFAULT_VECTOR_DIM, "count": 2,
            "documents": [
                {"id": "a", "title": "Raft", "content": "raft consensus leader election",
                 "category": "distributed-systems", "tags": ["consensus"], "year": 2014, "vector": v},
                {"id": "b", "title": "Tokio", "content": "async runtime for rust", "category": "rust"}
            ]
        });
        fs::write(&path, serde_json::to_vec(&seed).unwrap()).unwrap();
        let index = index_from_seed_json(&path, 10).unwrap();
        assert_eq!(index.len(), 2);
        assert!(index.contains("a") && index.contains("b"));
        assert!(matches!(index_from_seed_json(&path, 1), Err(StorageError::Seed(_))));

        fs::write(&path, br#"{"documents": []}"#).unwrap();
        assert!(matches!(index_from_seed_json(&path, 10), Err(StorageError::Seed(_))));
        fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    #[test]
    fn rejects_foreign_files() {
        let path = temp_path("garbage.bin");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, b"definitely not an index").unwrap();
        assert!(matches!(load(&path), Err(StorageError::BadHeader)));
        assert!(matches!(load(&path.with_extension("missing")), Err(StorageError::Io(_))));
        fs::remove_dir_all(path.parent().unwrap()).ok();
    }
}
