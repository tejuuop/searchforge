//! SearchForge engine HTTP server, bound to 127.0.0.1:8081.
//!
//! Usage:
//! * `engine-rs` — serve the HTTP API
//! * `engine-rs build-snapshot <seed_corpus.json> [out.bin]` — index a seed
//!   corpus (docs + precomputed vectors) and write a binary snapshot, then exit.
//!   Used at Docker build time so container boot is a single snapshot load.
//!
//! Env:
//! * `INDEX_SNAPSHOT_PATH` — snapshot to load at boot / write on `POST /snapshot`
//!   (default `data/index.bin`); also the default `build-snapshot` output
//! * `ENGINE_HOST` — bind address (default `127.0.0.1`; set `0.0.0.0` only when
//!   the engine runs in its own container, e.g. docker-compose)
//! * `MAX_DOCS` — hard cap on live documents (default 1000)
//! * `RUST_LOG` — tracing filter (default `info`)

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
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

    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        None => {}
        Some("build-snapshot") => {
            let seed = args.get(1).ok_or("usage: engine-rs build-snapshot <seed.json> [out.bin]")?;
            let out = args.get(2).map_or(snapshot_path, PathBuf::from);
            return build_snapshot(&PathBuf::from(seed), &out, max_docs);
        }
        Some(other) => return Err(format!("unknown command '{other}'").into()),
    }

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

    let host: IpAddr = match std::env::var("ENGINE_HOST") {
        Ok(h) if !h.trim().is_empty() => h.trim().parse()?,
        _ => IpAddr::V4(Ipv4Addr::LOCALHOST),
    };
    let state = AppState::new(index, EngineConfig { max_docs, snapshot_path });
    let addr = SocketAddr::new(host, PORT);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    info!(%addr, max_docs, "searchforge engine listening");
    axum::serve(listener, server::router(state))
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

fn build_snapshot(
    seed: &std::path::Path,
    out: &std::path::Path,
    max_docs: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let t = Instant::now();
    let index = storage::index_from_seed_json(seed, max_docs)?;
    let bytes = storage::save(&index, out)?;
    info!(
        seed = %seed.display(),
        out = %out.display(),
        docs = index.len(),
        bytes,
        took_ms = t.elapsed().as_secs_f64() * 1e3,
        "wrote index snapshot"
    );
    Ok(())
}

/// Resolve on Ctrl+C or (on Unix) SIGTERM, which is what `docker stop` /
/// Render send before killing the container.
async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(e) = tokio::signal::ctrl_c().await {
            warn!(error = %e, "failed to install Ctrl+C handler");
            std::future::pending::<()>().await;
        }
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(e) => {
                warn!(error = %e, "failed to install SIGTERM handler");
                std::future::pending::<()>().await;
            }
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        () = ctrl_c => {}
        () = terminate => {}
    }
    info!("shutting down");
}
