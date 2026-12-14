//! Axum HTTP API over a shared `Arc<RwLock<SearchIndex>>`.
//!
//! Searches take a read lock (many concurrent readers). Ingestion analyzes
//! documents in parallel *outside* the lock and only takes the write lock to
//! splice postings in.

use std::path::PathBuf;
use std::sync::{Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::Instant;

use axum::extract::{DefaultBodyLimit, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::index::{
    AutocompleteResponse, IndexError, IndexStats, IngestDocument, SearchError, SearchIndex,
    SearchRequest, SearchResponse,
};
use crate::storage;

pub type SharedIndex = Arc<RwLock<SearchIndex>>;

pub const DEFAULT_MAX_DOCS: usize = 1000;
pub const DEFAULT_AUTOCOMPLETE_LIMIT: usize = 8;
const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub max_docs: usize,
    pub snapshot_path: PathBuf,
}

#[derive(Clone)]
pub struct AppState {
    pub index: SharedIndex,
    pub config: Arc<EngineConfig>,
    pub started_at: Instant,
}

impl AppState {
    pub fn new(index: SearchIndex, config: EngineConfig) -> Self {
        Self {
            index: Arc::new(RwLock::new(index)),
            config: Arc::new(config),
            started_at: Instant::now(),
        }
    }
}

/// A poisoned lock only means another request panicked mid-operation; the
/// index itself is still structurally valid, so keep serving.
fn read(index: &SharedIndex) -> RwLockReadGuard<'_, SearchIndex> {
    index.read().unwrap_or_else(PoisonError::into_inner)
}

fn write(index: &SharedIndex) -> RwLockWriteGuard<'_, SearchIndex> {
    index.write().unwrap_or_else(PoisonError::into_inner)
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/index/batch", post(index_batch))
        .route("/search", post(search))
        .route("/autocomplete", get(autocomplete))
        .route("/stats", get(stats))
        .route("/snapshot", post(save_snapshot))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(state)
}

// ----- errors ---------------------------------------------------------------

#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self { status, message: message.into() }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(json!({ "error": self.message }))).into_response()
    }
}

impl From<SearchError> for ApiError {
    fn from(e: SearchError) -> Self {
        Self::new(StatusCode::BAD_REQUEST, e.to_string())
    }
}

impl From<IndexError> for ApiError {
    fn from(e: IndexError) -> Self {
        let status = match e {
            IndexError::CapacityExceeded { .. } => StatusCode::PAYLOAD_TOO_LARGE,
            _ => StatusCode::BAD_REQUEST,
        };
        Self::new(status, e.to_string())
    }
}

// ----- handlers -------------------------------------------------------------

async fn health(State(state): State<AppState>) -> Json<serde_json::Value> {
    let docs = read(&state.index).len();
    Json(json!({
        "status": "ok",
        "docs": docs,
        "uptime_secs": state.started_at.elapsed().as_secs(),
    }))
}

#[derive(Debug, Deserialize)]
pub struct BatchRequest {
    pub documents: Vec<IngestDocument>,
}

#[derive(Debug, Serialize)]
pub struct BatchResponse {
    pub inserted: usize,
    pub updated: usize,
    pub total_docs: usize,
    pub max_docs: usize,
    pub took_us: u64,
}

async fn index_batch(
    State(state): State<AppState>,
    Json(req): Json<BatchRequest>,
) -> Result<Json<BatchResponse>, ApiError> {
    if req.documents.is_empty() {
        return Err(ApiError::new(StatusCode::BAD_REQUEST, "'documents' must not be empty"));
    }
    let started = Instant::now();
    let index = state.index.clone();
    let max_docs = state.config.max_docs;
    let (outcome, total_docs) = tokio::task::spawn_blocking(move || {
        let dims = read(&index).dims();
        // CPU-heavy analysis runs in parallel without holding any lock.
        let prepared = SearchIndex::prepare_batch(req.documents, dims)?;
        let mut guard = write(&index);
        let outcome = guard.commit_batch(prepared, max_docs)?;
        Ok::<_, IndexError>((outcome, guard.len()))
    })
    .await
    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))??;

    Ok(Json(BatchResponse {
        inserted: outcome.inserted,
        updated: outcome.updated,
        total_docs,
        max_docs,
        took_us: started.elapsed().as_micros() as u64,
    }))
}

async fn search(
    State(state): State<AppState>,
    Json(req): Json<SearchRequest>,
) -> Result<Json<SearchResponse>, ApiError> {
    let resp = read(&state.index).search(&req)?;
    Ok(Json(resp))
}

#[derive(Debug, Deserialize)]
pub struct AutocompleteParams {
    #[serde(default)]
    pub q: String,
    pub limit: Option<usize>,
}

async fn autocomplete(
    State(state): State<AppState>,
    Query(params): Query<AutocompleteParams>,
) -> Json<AutocompleteResponse> {
    let limit = params.limit.unwrap_or(DEFAULT_AUTOCOMPLETE_LIMIT);
    Json(read(&state.index).autocomplete(&params.q, limit))
}

#[derive(Debug, Serialize)]
pub struct StatsResponse {
    #[serde(flatten)]
    pub stats: IndexStats,
    pub max_docs: usize,
}

async fn stats(State(state): State<AppState>) -> Json<StatsResponse> {
    let stats = read(&state.index).stats();
    Json(StatsResponse { stats, max_docs: state.config.max_docs })
}

async fn save_snapshot(State(state): State<AppState>) -> Result<Json<serde_json::Value>, ApiError> {
    let index = state.index.clone();
    let path = state.config.snapshot_path.clone();
    let started = Instant::now();
    let (bytes, docs) = tokio::task::spawn_blocking(move || {
        let guard = read(&index);
        storage::save(&guard, &path).map(|b| (b, guard.len()))
    })
    .await
    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(json!({
        "path": state.config.snapshot_path.display().to_string(),
        "bytes": bytes,
        "docs": docs,
        "took_ms": started.elapsed().as_millis() as u64,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::tests::vec384;
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use serde_json::Value;
    use tower::ServiceExt;

    fn app(max_docs: usize) -> Router {
        router(AppState::new(
            SearchIndex::default(),
            EngineConfig { max_docs, snapshot_path: PathBuf::from("unused.bin") },
        ))
    }

    async fn call(app: &Router, method: &str, uri: &str, body: Option<Value>) -> (StatusCode, Value) {
        let mut req = Request::builder().method(method).uri(uri);
        let body = match body {
            Some(v) => {
                req = req.header("content-type", "application/json");
                Body::from(v.to_string())
            }
            None => Body::empty(),
        };
        let resp = app.clone().oneshot(req.body(body).unwrap()).await.unwrap();
        let status = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
    }

    fn batch() -> Value {
        json!({ "documents": [
            { "id": "raft", "title": "Raft consensus", "content": "Leader election and log replication.",
              "category": "distributed-systems", "tags": ["consensus"], "year": 2014,
              "vector": vec384(&[(0, 1.0)]) },
            { "id": "bm25", "title": "Okapi BM25", "content": "Probabilistic ranking function for search.",
              "category": "ai-ml", "vector": vec384(&[(1, 1.0)]) }
        ]})
    }

    #[tokio::test]
    async fn end_to_end_ingest_search_autocomplete_stats() {
        let app = app(10);
        let (s, body) = call(&app, "GET", "/health", None).await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(body["status"], "ok");

        let (s, body) = call(&app, "POST", "/index/batch", Some(batch())).await;
        assert_eq!(s, StatusCode::OK, "{body}");
        assert_eq!(body["inserted"], 2);
        assert_eq!(body["total_docs"], 2);

        let (s, body) = call(
            &app,
            "POST",
            "/search",
            Some(json!({ "query": "leader electon", "query_vector": vec384(&[(0, 1.0)]), "mode": "hybrid", "top_k": 5 })),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{body}");
        assert_eq!(body["mode_used"], "hybrid");
        assert_eq!(body["hits"][0]["id"], "raft");
        assert!(body["hits"][0]["rrf_score"].as_f64().unwrap() > 0.0);
        assert!(body["hits"][0]["snippet"].as_str().unwrap().contains("<mark>"));
        assert!(body["took_us"].is_u64());
        assert_eq!(body["expanded_terms"][0]["query_term"], "electon");

        let (s, body) = call(
            &app,
            "POST",
            "/search",
            Some(json!({ "query": "ranking", "mode": "bm25", "category": "distributed-systems" })),
        )
        .await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(body["hits"].as_array().unwrap().len(), 0);
        assert_eq!(body["facets"]["ai-ml"], 1);

        let (s, body) = call(&app, "GET", "/autocomplete?q=okapi%20prob&limit=8", None).await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(body["suggestions"][0]["text"], "okapi probabilistic");

        let (s, body) = call(&app, "GET", "/stats", None).await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(body["doc_count"], 2);
        assert_eq!(body["vector_dims"], 384);
        assert_eq!(body["categories"]["ai-ml"], 1);
        assert_eq!(body["max_docs"], 10);
        assert!(body["approx_memory_bytes"].as_u64().unwrap() > 0);
    }

    #[tokio::test]
    async fn rejects_invalid_requests() {
        let app = app(1);
        let (s, body) = call(&app, "POST", "/index/batch", Some(batch())).await;
        assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE, "{body}");
        assert!(body["error"].as_str().unwrap().contains("limit"));

        let (s, _) = call(&app, "POST", "/index/batch", Some(json!({ "documents": [] }))).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);

        let (s, body) = call(&app, "POST", "/search", Some(json!({ "query": "x", "mode": "vector" }))).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
        assert!(body["error"].as_str().unwrap().contains("query_vector"));

        let (s, _) = call(&app, "POST", "/search", Some(json!({ "query": "x", "alpha": 2.0 }))).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
    }
}
