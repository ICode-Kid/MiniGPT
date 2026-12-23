use axum::{routing::get, Json, Router};
use serde::Serialize;
use tower_http::cors::CorsLayer;

#[derive(Serialize)]
struct Health {
    service: &'static str,
    status: &'static str,
    note: &'static str,
}

async fn health() -> Json<Health> {
    Json(Health {
        service: "minigpt-rust-core",
        status: "ok",
        note: "Foundation endpoint only; model and tools are not connected yet.",
    })
}

#[tokio::main]
async fn main() {
    let app = Router::new()
        .route("/health", get(health))
        .layer(CorsLayer::permissive());

    let listener = tokio::net::TcpListener::bind("0.0.0.0:8081")
        .await
        .expect("failed to bind Rust core service");

    println!("MiniGPT Rust core listening on http://0.0.0.0:8081");
    axum::serve(listener, app)
        .await
        .expect("Rust core server failed");
}
