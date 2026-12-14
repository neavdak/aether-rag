use crate::config::Config;
use crate::generator::{ChatMessage, GenParams, Generator, SourceRef, build_messages};
use crate::ingest::WhitespaceCounter;
use crate::retriever::{RetrievalTimings, Retriever};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::ReceiverStream;

pub struct AppState {
    pub retriever: Arc<Retriever>,
    pub generator: Option<Arc<Mutex<Box<dyn Generator>>>>,
    pub cfg: Config,
}

#[derive(Deserialize)]
pub struct RetrieveRequest {
    pub query: String,
    pub top_n: Option<usize>,
}

#[derive(Serialize)]
pub struct RetrieveHitDto {
    pub id: u32,
    pub path: String,
    pub heading: String,
    pub start_line: u32,
    pub end_line: u32,
    pub text: String,
    pub score: f32,
    pub bm25_rank: Option<usize>,
    pub dense_rank: Option<usize>,
    pub bm25_score: Option<f32>,
    pub dense_score: Option<f32>,
}

#[derive(Serialize)]
pub struct RetrieveResponse {
    pub hits: Vec<RetrieveHitDto>,
    pub timings: RetrievalTimings,
}

#[derive(Deserialize)]
pub struct ChatCompletionRequest {
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub max_tokens: Option<usize>,
    pub top_n: Option<usize>,
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/", get(ui_handler))
        .route("/health", get(health_handler))
        .route("/v1/retrieve", post(retrieve_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .with_state(state)
}

async fn ui_handler() -> Html<&'static str> {
    Html(include_str!("ui.html"))
}

pub async fn serve(state: Arc<AppState>, host: &str, port: u16) -> anyhow::Result<()> {
    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!("AetherRAG HTTP server listening on http://{addr}");
    axum::serve(listener, app).await?;
    Ok(())
}

async fn health_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let gen_name = state
        .generator
        .as_ref()
        .and_then(|g| g.lock().ok().map(|guard| guard.name()));
    Json(serde_json::json!({
        "status": "ok",
        "chunks": state.retriever.store.num_chunks(),
        "dim": state.retriever.store.dim(),
        "embedder": state.retriever.store.manifest.model_id,
        "store_open_ms": state.retriever.store.open_ms,
        "generator": gen_name,
    }))
}

async fn retrieve_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<RetrieveRequest>,
) -> Response {
    let retriever = Arc::clone(&state.retriever);
    let top_n = req.top_n.unwrap_or(state.cfg.retrieval.top_n);
    let query = req.query;

    let res = tokio::task::spawn_blocking(move || -> anyhow::Result<RetrieveResponse> {
        let (hits, timings) = retriever.retrieve_top_n(&query, top_n)?;
        let dto_hits = hits
            .into_iter()
            .map(|h| {
                let v = retriever.store.chunk(h.id);
                RetrieveHitDto {
                    id: h.id,
                    path: v.path.to_string(),
                    heading: v.heading.to_string(),
                    start_line: v.start_line,
                    end_line: v.end_line,
                    text: v.text.to_string(),
                    score: h.score,
                    bm25_rank: h.bm25_rank,
                    dense_rank: h.dense_rank,
                    bm25_score: h.bm25_score,
                    dense_score: h.dense_score,
                }
            })
            .collect();
        Ok(RetrieveResponse {
            hits: dto_hits,
            timings,
        })
    })
    .await;

    match res {
        Ok(Ok(body)) => Json(body).into_response(),
        Ok(Err(err)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}

async fn chat_completions_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let Some(gen_arc) = state.generator.clone() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "error": "No LLM generator configured (llm.backend = \"none\")"
            })),
        )
            .into_response();
    };

    let Some(last_user_idx) = req.messages.iter().rposition(|m| m.role == "user") else {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "messages must include a user message" })),
        )
            .into_response();
    };

    let question = req.messages[last_user_idx].content.clone();
    let history = req.messages[..last_user_idx].to_vec();
    let top_n = req.top_n.unwrap_or(state.cfg.retrieval.top_n);
    let mut gen_params = GenParams::from(&state.cfg.llm);
    if let Some(t) = req.temperature {
        gen_params.temperature = t;
    }
    if let Some(tp) = req.top_p {
        gen_params.top_p = tp;
    }
    if let Some(mt) = req.max_tokens {
        gen_params.max_new_tokens = mt;
    }

    let model_label = req
        .model
        .clone()
        .unwrap_or_else(|| "aether-rag".to_string());
    let created = unix_now();
    let completion_id = format!("chatcmpl-aether-{created}");

    if !req.stream {
        let retriever = Arc::clone(&state.retriever);
        let max_ctx = state.cfg.llm.max_context_tokens;
        let res = tokio::task::spawn_blocking(move || -> anyhow::Result<serde_json::Value> {
            let (hits, timings) = retriever.retrieve_top_n(&question, top_n)?;
            let counter = WhitespaceCounter;
            let (messages, sources) = build_messages(
                &question,
                &hits,
                &retriever.store,
                &history,
                max_ctx,
                gen_params.max_new_tokens,
                &counter,
            );

            let mut output = String::new();
            let stats = {
                let mut guard = gen_arc
                    .lock()
                    .map_err(|_| anyhow::anyhow!("Generator mutex poisoned"))?;
                guard.generate(&messages, &gen_params, &mut |tok| {
                    output.push_str(tok);
                    Ok(true)
                })?
            };

            Ok(serde_json::json!({
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model_label,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": output,
                    },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": stats.prompt_tokens,
                    "completion_tokens": stats.completion_tokens,
                    "total_tokens": stats.prompt_tokens + stats.completion_tokens,
                },
                "sources": sources,
                "timings": timings,
            }))
        })
        .await;

        return match res {
            Ok(Ok(json)) => Json(json).into_response(),
            Ok(Err(err)) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": err.to_string() })),
            )
                .into_response(),
            Err(err) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": err.to_string() })),
            )
                .into_response(),
        };
    }

    // Streaming SSE path.
    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(64);
    let retriever = Arc::clone(&state.retriever);
    let max_ctx = state.cfg.llm.max_context_tokens;

    tokio::task::spawn_blocking(move || {
        let run = || -> anyhow::Result<(Vec<SourceRef>, RetrievalTimings)> {
            let (hits, timings) = retriever.retrieve_top_n(&question, top_n)?;
            let counter = WhitespaceCounter;
            let (messages, sources) = build_messages(
                &question,
                &hits,
                &retriever.store,
                &history,
                max_ctx,
                gen_params.max_new_tokens,
                &counter,
            );

            let mut guard = gen_arc
                .lock()
                .map_err(|_| anyhow::anyhow!("Generator mutex poisoned"))?;

            let cid = completion_id.clone();
            let mdl = model_label.clone();
            guard.generate(&messages, &gen_params, &mut |tok| {
                let chunk = serde_json::json!({
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": mdl,
                    "choices": [{
                        "index": 0,
                        "delta": { "content": tok },
                        "finish_reason": serde_json::Value::Null
                    }]
                });
                let ev = Event::default().data(chunk.to_string());
                Ok(tx.blocking_send(Ok(ev)).is_ok())
            })?;

            Ok((sources, timings))
        };

        match run() {
            Ok((sources, timings)) => {
                let final_chunk = serde_json::json!({
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_label,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop"
                    }],
                    "sources": sources,
                    "timings": timings,
                });
                let _ = tx.blocking_send(Ok(Event::default().data(final_chunk.to_string())));
                let _ = tx.blocking_send(Ok(Event::default().data("[DONE]")));
            }
            Err(err) => {
                let err_chunk = serde_json::json!({ "error": err.to_string() });
                let _ = tx.blocking_send(Ok(Event::default().data(err_chunk.to_string())));
                let _ = tx.blocking_send(Ok(Event::default().data("[DONE]")));
            }
        }
    });

    let stream = ReceiverStream::new(rx).map(|item| item);
    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
