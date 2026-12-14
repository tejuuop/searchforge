//! SearchForge engine HTTP server, bound to 127.0.0.1:8081.
//!
//! Env:
//! * `INDEX_SNAPSHOT_PATH` — snapshot to load at boot / write on `POST /snapshot`
//!   (default `data/index.bin`)
//! * `MAX_DOCS` — hard cap on live documents (default 1000)
//! * `RUST_LOG` — tracing filter (default `info`)

use std::net::{Ipv4Addr, SocketAddr};
use std::time::Instant;

use searchforge_engine::index::{SearchIndex, DEFAULT_VECTOR_DIM};
use searchforge_engine::server::{self, AppState, EngineConfig, DEFAULT_MAX_DOCS};
use searchforge_engine::storage;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

const PORT: u16 = 8081;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")))
        .init();

    let snapshot_path = storage::snapshot_path_from_env();
    let max_docs = std::env::var("MAX_DOCS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_MAX_DOCS);

    let index = if snapshot_path.exists() {
        let t = Instant::now();
        match storage::load(&snapshot_path) {
            Ok(index) => {
                info!(
                    path = %snapshot_path.display(),
                    docs = index.len(),
                    took_ms = t.elapsed().as_secs_f64() * 1e3,
                    "loaded index snapshot"
                );
                index
            }
            Err(e) => {
                warn!(path = %snapshot_path.display(), error = %e, "failed to load snapshot; starting empty");
                SearchIndex::new(DEFAULT_VECTOR_DIM)
            }
        }
    } else {
        info!(path = %snapshot_path.display(), "no snapshot found; starting with an empty index");
        SearchIndex::new(DEFAULT_VECTOR_DIM)
    };

    let state = AppState::new(index, EngineConfig { max_docs, snapshot_path });
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, PORT));
    let listener = tokio::net::TcpListener::bind(addr).await?;
    info!(%addr, max_docs, "searchforge engine listening");
    axum::serve(listener, server::router(state))
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn shutdown_signal() {
    if let Err(e) = tokio::signal::ctrl_c().await {
        warn!(error = %e, "failed to install Ctrl+C handler");
        std::future::pending::<()>().await;
    }
    info!("shutting down");
}
