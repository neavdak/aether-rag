use aether_rag::config::{Config, select_device};
use aether_rag::embedder::{BertEmbedder, Embedder, HashEmbedder};
use aether_rag::generator::{ChatMessage, GenParams, Generator, build_messages, make_generator};
use aether_rag::hub::resolve_hf_file;
use aether_rag::ingest::{TokenCount, WhitespaceCounter, chunk_files, collect_files};
use aether_rag::retriever::Retriever;
use aether_rag::server::{AppState, serve};
use aether_rag::store::{Manifest, Store, build_store};
use anyhow::{Result, bail};
use clap::{Parser, Subcommand};
use std::collections::HashSet;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(
    name = "aether-rag",
    version,
    about = "Zero-dependency offline hybrid RAG engine in Rust"
)]
struct Cli {
    /// Path to TOML config file (defaults to ./aether.toml if present)
    #[arg(long, global = true)]
    config: Option<PathBuf>,

    /// Path to index store directory
    #[arg(long, global = true)]
    store: Option<PathBuf>,

    /// Compute device: auto, cpu, metal, cuda
    #[arg(long, global = true)]
    device: Option<String>,

    /// Embedder backend: bert or hash
    #[arg(long, global = true)]
    embedder: Option<String>,

    /// LLM backend: candle, http, or none
    #[arg(long, global = true)]
    llm_backend: Option<String>,

    /// Path to local GGUF model file
    #[arg(long, global = true)]
    gguf_path: Option<PathBuf>,

    /// Hugging Face repo for GGUF model
    #[arg(long, global = true)]
    gguf_repo: Option<String>,

    /// GGUF filename in Hugging Face repo
    #[arg(long, global = true)]
    gguf_file: Option<String>,

    /// Hugging Face repo containing tokenizer.json for the LLM
    #[arg(long, global = true)]
    llm_tokenizer_repo: Option<String>,

    /// Enable verbose logging
    #[arg(short, long, global = true)]
    verbose: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Index a directory of documents into a hybrid BM25 + vector store
    Index {
        /// Source directory (or file) to index
        dir: PathBuf,
        /// Output store directory (overrides --store)
        #[arg(long)]
        out: Option<PathBuf>,
        /// Allow downloading missing embedding model weights from Hugging Face
        #[arg(long)]
        allow_download: bool,
    },
    /// Run a one-shot hybrid search and optionally synthesize a grounded answer
    Query {
        /// Query prompt
        query: String,
        /// Number of fused chunks to retrieve
        #[arg(long)]
        top_n: Option<usize>,
        /// Skip LLM synthesis and print retrieved chunks only
        #[arg(long)]
        no_llm: bool,
        /// Output retrieval results as JSON
        #[arg(long)]
        json: bool,
    },
    /// Interactive offline RAG REPL
    Chat {
        /// Skip LLM synthesis and show retrieved sources only
        #[arg(long)]
        no_llm: bool,
    },
    /// Start an OpenAI-compatible HTTP/SSE server
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
    },
    /// Pre-download embedding and LLM models into the local Hugging Face cache
    Download {
        /// Download only the embedding model files
        #[arg(long)]
        embedder_only: bool,
        /// Override LLM GGUF repository
        #[arg(long)]
        llm_repo: Option<String>,
        /// Override LLM GGUF filename
        #[arg(long)]
        llm_file: Option<String>,
        /// Override LLM tokenizer repository
        #[arg(long)]
        llm_tokenizer_repo: Option<String>,
    },
    /// Inspect an existing store's metadata, sizes, and cold-open latency
    Stats,
}

fn init_tracing(verbose: bool) {
    let default_level = if verbose { "debug" } else { "warn" };
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_level));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(io::stderr)
        .init();
}

fn apply_overrides(mut cfg: Config, cli: &Cli) -> Config {
    if let Some(s) = &cli.store {
        cfg.store_dir = s.clone();
    }
    if let Some(d) = &cli.device {
        cfg.device = d.clone();
    }
    if let Some(e) = &cli.embedder {
        cfg.embedder.kind = e.clone();
    }
    if let Some(b) = &cli.llm_backend {
        cfg.llm.backend = b.clone();
    }
    if let Some(p) = &cli.gguf_path {
        cfg.llm.gguf_path = Some(p.clone());
    }
    if let Some(r) = &cli.gguf_repo {
        cfg.llm.gguf_repo = r.clone();
    }
    if let Some(f) = &cli.gguf_file {
        cfg.llm.gguf_file = f.clone();
    }
    if let Some(t) = &cli.llm_tokenizer_repo {
        cfg.llm.tokenizer_repo = t.clone();
    }
    cfg
}

fn build_embedder(
    cfg: &Config,
    device: &candle_core::Device,
    offline: bool,
) -> Result<(Box<dyn Embedder>, Box<dyn TokenCount>)> {
    match cfg.embedder.kind.to_ascii_lowercase().as_str() {
        "bert" => {
            let bert = BertEmbedder::load(&cfg.embedder, device, offline)?;
            let counter = bert.token_counter();
            Ok((Box::new(bert), Box::new(counter)))
        }
        "hash" => {
            let hash = HashEmbedder::new(cfg.embedder.hash_dim);
            Ok((Box::new(hash), Box::new(WhitespaceCounter)))
        }
        other => bail!("Unknown embedder.kind '{other}' (expected bert or hash)"),
    }
}

fn run_index(
    cfg: &Config,
    dir: &Path,
    out_dir: &Path,
    allow_download: bool,
) -> Result<()> {
    let device = select_device(&cfg.device)?;
    let (embedder, counter) = build_embedder(cfg, &device, !allow_download)?;

    let files = collect_files(dir, &cfg.chunk.extensions)?;
    if files.is_empty() {
        bail!(
            "No matching files found under {} for extensions {:?}",
            dir.display(),
            cfg.chunk.extensions
        );
    }

    let t_chunk = Instant::now();
    let chunks = chunk_files(dir, &files, counter.as_ref(), &cfg.chunk);
    let chunk_ms = t_chunk.elapsed().as_secs_f64() * 1000.0;
    if chunks.is_empty() {
        bail!("Collected {} files, but produced 0 non-empty chunks", files.len());
    }

    let unique_files: HashSet<&str> = chunks.iter().map(|c| c.path.as_str()).collect();
    let num_files = unique_files.len();

    let texts: Vec<&str> = chunks.iter().map(|c| c.text.as_str()).collect();
    let t_embed = Instant::now();
    let embeddings = embedder.embed_documents(&texts)?;
    let embed_ms = t_embed.elapsed().as_secs_f64() * 1000.0;

    let created_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let manifest = Manifest {
        model_id: embedder.model_id(),
        dim: embedder.dim(),
        pooling: if cfg.embedder.kind.eq_ignore_ascii_case("hash") {
            "hash".to_string()
        } else {
            cfg.embedder.pooling.clone()
        },
        max_tokens: cfg.chunk.max_tokens,
        overlap_tokens: cfg.chunk.overlap_tokens,
        source_root: dir.to_string_lossy().to_string(),
        num_chunks: chunks.len(),
        num_files,
        created_unix,
        aether_version: env!("CARGO_PKG_VERSION").to_string(),
    };

    let t_write = Instant::now();
    build_store(out_dir, &chunks, embeddings, embedder.dim(), &manifest)?;
    let write_ms = t_write.elapsed().as_secs_f64() * 1000.0;

    let chunks_per_sec = if embed_ms > 0.0 {
        chunks.len() as f64 / (embed_ms / 1000.0)
    } else {
        0.0
    };

    println!(
        "Indexed {} files -> {} chunks into {}",
        num_files,
        chunks.len(),
        out_dir.display()
    );
    println!(
        "Timings: chunk={chunk_ms:.1} ms | embed={embed_ms:.1} ms ({chunks_per_sec:.1} chunks/s) | write={write_ms:.1} ms"
    );
    Ok(())
}

fn open_retriever(cfg: &Config) -> Result<(Retriever, Box<dyn TokenCount>)> {
    let device = select_device(&cfg.device)?;
    let (embedder, counter) = build_embedder(cfg, &device, true)?;
    let store = Store::open(&cfg.store_dir)?;
    let retriever = Retriever::new(store, embedder, cfg.retrieval.clone())?;
    Ok((retriever, counter))
}

fn run_query(
    cfg: &Config,
    query: &str,
    top_n_override: Option<usize>,
    no_llm: bool,
    json_out: bool,
) -> Result<()> {
    let (retriever, counter) = open_retriever(cfg)?;
    let top_n = top_n_override.unwrap_or(cfg.retrieval.top_n);
    let (hits, timings) = retriever.retrieve_top_n(query, top_n)?;

    if json_out {
        let hit_objs: Vec<serde_json::Value> = hits
            .iter()
            .map(|h| {
                let v = retriever.store.chunk(h.id);
                serde_json::json!({
                    "id": h.id,
                    "path": v.path,
                    "heading": v.heading,
                    "start_line": v.start_line,
                    "end_line": v.end_line,
                    "kind": v.kind.as_str(),
                    "text": v.text,
                    "score": h.score,
                    "bm25_rank": h.bm25_rank,
                    "dense_rank": h.dense_rank,
                    "bm25_score": h.bm25_score,
                    "dense_score": h.dense_score,
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "query": query,
                "store_open_ms": retriever.store.open_ms,
                "timings": timings,
                "hits": hit_objs,
            }))?
        );
        return Ok(());
    }

    let device = select_device(&cfg.device)?;
    let mut generator = if no_llm {
        None
    } else {
        make_generator(&cfg.llm, &device, true)?
    };

    if let Some(llm) = generator.as_mut() {
        let params = GenParams::from(&cfg.llm);
        let (messages, sources) = build_messages(
            query,
            &hits,
            &retriever.store,
            &[],
            cfg.llm.max_context_tokens,
            params.max_new_tokens,
            counter.as_ref(),
        );

        let mut stdout = io::stdout();
        let stats = llm.generate(&messages, &params, &mut |tok| {
            stdout.write_all(tok.as_bytes())?;
            stdout.flush()?;
            Ok(true)
        })?;
        println!("\n\nSources:");
        for s in &sources {
            if s.heading.is_empty() {
                println!("  [{}] {}:{}-{}", s.label, s.path, s.start_line, s.end_line);
            } else {
                println!(
                    "  [{}] {}:{}-{} — {}",
                    s.label, s.path, s.start_line, s.end_line, s.heading
                );
            }
        }
        eprintln!(
            "retrieval: embed {:.2} ms | bm25 {:.2} ms | dense {:.2} ms | fuse {:.2} ms | total {:.2} ms (open {:.2} ms)",
            timings.embed_ms,
            timings.bm25_ms,
            timings.dense_ms,
            timings.fuse_ms,
            timings.total_ms,
            retriever.store.open_ms
        );
        eprintln!(
            "generation: {} tokens, {:.1} tok/s (prompt {} tok in {:.1} ms)",
            stats.completion_tokens,
            stats.tokens_per_sec,
            stats.prompt_tokens,
            stats.prompt_eval_ms
        );
    } else {
        for (idx, hit) in hits.iter().enumerate() {
            let v = retriever.store.chunk(hit.id);
            println!(
                "[S{}] {}:{}-{} (rrf={:.4}, bm25_rank={:?}, dense_rank={:?}) — {}",
                idx + 1,
                v.path,
                v.start_line,
                v.end_line,
                hit.score,
                hit.bm25_rank,
                hit.dense_rank,
                v.heading
            );
            println!("{}\n", v.text);
        }
        eprintln!(
            "retrieval: embed {:.2} ms | bm25 {:.2} ms | dense {:.2} ms | fuse {:.2} ms | total {:.2} ms (open {:.2} ms)",
            timings.embed_ms,
            timings.bm25_ms,
            timings.dense_ms,
            timings.fuse_ms,
            timings.total_ms,
            retriever.store.open_ms
        );
    }
    Ok(())
}

fn run_chat(cfg: &Config, no_llm: bool) -> Result<()> {
    let (retriever, counter) = open_retriever(cfg)?;
    let device = select_device(&cfg.device)?;
    let mut generator: Option<Box<dyn Generator>> = if no_llm {
        None
    } else {
        make_generator(&cfg.llm, &device, true)?
    };

    println!(
        "AetherRAG chat ready ({} chunks, store opened in {:.2} ms). Commands: /sources, /exit",
        retriever.store.num_chunks(),
        retriever.store.open_ms
    );

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut history: Vec<ChatMessage> = Vec::new();
    let mut last_sources = Vec::new();

    loop {
        print!("\n> ");
        stdout.flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let query = line.trim();
        if query.is_empty() {
            continue;
        }
        if query == "/exit" || query == "/quit" {
            break;
        }
        if query == "/sources" {
            if last_sources.is_empty() {
                println!("No sources yet.");
            } else {
                for (i, (path, start, end, heading, text)) in last_sources.iter().enumerate() {
                    println!("[S{}] {}:{}-{} — {}\n{}\n", i + 1, path, start, end, heading, text);
                }
            }
            continue;
        }

        let (hits, timings) = retriever.retrieve(query)?;
        last_sources = hits
            .iter()
            .map(|h| {
                let v = retriever.store.chunk(h.id);
                (
                    v.path.to_string(),
                    v.start_line,
                    v.end_line,
                    v.heading.to_string(),
                    v.text.to_string(),
                )
            })
            .collect();

        if let Some(llm) = generator.as_mut() {
            let params = GenParams::from(&cfg.llm);
            // Keep at most the last 2 user/assistant turns (4 messages).
            let recent_start = history.len().saturating_sub(4);
            let (messages, sources) = build_messages(
                query,
                &hits,
                &retriever.store,
                &history[recent_start..],
                cfg.llm.max_context_tokens,
                params.max_new_tokens,
                counter.as_ref(),
            );
            let mut answer = String::new();
            let stats = llm.generate(&messages, &params, &mut |tok| {
                answer.push_str(tok);
                stdout.write_all(tok.as_bytes())?;
                stdout.flush()?;
                Ok(true)
            })?;
            println!();
            for s in &sources {
                println!("  [{}] {}:{}-{}", s.label, s.path, s.start_line, s.end_line);
            }
            eprintln!(
                "retrieval: {:.2} ms | generation: {} tok ({:.1} tok/s)",
                timings.total_ms, stats.completion_tokens, stats.tokens_per_sec
            );

            history.push(ChatMessage {
                role: "user".to_string(),
                content: query.to_string(),
            });
            history.push(ChatMessage {
                role: "assistant".to_string(),
                content: answer,
            });
        } else {
            for (i, (path, start, end, heading, text)) in last_sources.iter().enumerate() {
                println!("[S{}] {}:{}-{} — {}\n{}\n", i + 1, path, start, end, heading, text);
            }
            eprintln!("retrieval: {:.2} ms", timings.total_ms);
        }
    }
    Ok(())
}

fn run_download(
    cfg: &Config,
    embedder_only: bool,
    llm_repo: Option<&str>,
    llm_file: Option<&str>,
    llm_tokenizer_repo: Option<&str>,
) -> Result<()> {
    println!("Ensuring embedding model '{}' is cached...", cfg.embedder.repo);
    for file in ["config.json", "tokenizer.json", "model.safetensors"] {
        let p = resolve_hf_file(&cfg.embedder.repo, file, false)?;
        println!("  cached {file} -> {}", p.display());
    }

    if !embedder_only {
        let repo = llm_repo.unwrap_or(&cfg.llm.gguf_repo);
        let file = llm_file.unwrap_or(&cfg.llm.gguf_file);
        let tok_repo = llm_tokenizer_repo.unwrap_or(&cfg.llm.tokenizer_repo);
        println!("Ensuring LLM '{repo}/{file}' and tokenizer '{tok_repo}' are cached...");
        let gguf_p = resolve_hf_file(repo, file, false)?;
        println!("  cached {file} -> {}", gguf_p.display());
        let tok_p = resolve_hf_file(tok_repo, "tokenizer.json", false)?;
        println!("  cached tokenizer.json -> {}", tok_p.display());
    }
    Ok(())
}

fn dir_size_bytes(path: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                total += dir_size_bytes(&p);
            } else if let Ok(meta) = entry.metadata() {
                total += meta.len();
            }
        }
    }
    total
}

fn run_stats(cfg: &Config) -> Result<()> {
    let store = Store::open(&cfg.store_dir)?;
    let rkyv_bytes = std::fs::metadata(cfg.store_dir.join("vectors.rkyv"))
        .map(|m| m.len())
        .unwrap_or(0);
    let tantivy_bytes = dir_size_bytes(&cfg.store_dir.join("tantivy"));
    println!("Store: {}", cfg.store_dir.display());
    println!("  source_root:   {}", store.manifest.source_root);
    println!("  model_id:      {}", store.manifest.model_id);
    println!("  pooling:       {}", store.manifest.pooling);
    println!("  dim:           {}", store.dim());
    println!("  num_files:     {}", store.manifest.num_files);
    println!("  num_chunks:    {}", store.num_chunks());
    println!("  vectors.rkyv:  {:.2} MB", rkyv_bytes as f64 / (1024.0 * 1024.0));
    println!("  tantivy/:      {:.2} MB", tantivy_bytes as f64 / (1024.0 * 1024.0));
    println!("  open_ms:       {:.3} ms", store.open_ms);
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    init_tracing(cli.verbose);

    let base_cfg = Config::load(cli.config.as_deref())?;
    let cfg = apply_overrides(base_cfg, &cli);

    match &cli.command {
        Commands::Index {
            dir,
            out,
            allow_download,
        } => {
            let out_dir = out.as_deref().unwrap_or(&cfg.store_dir);
            run_index(&cfg, dir, out_dir, *allow_download)
        }
        Commands::Query {
            query,
            top_n,
            no_llm,
            json,
        } => run_query(&cfg, query, *top_n, *no_llm, *json),
        Commands::Chat { no_llm } => run_chat(&cfg, *no_llm),
        Commands::Serve { host, port } => {
            let (retriever, _) = open_retriever(&cfg)?;
            let device = select_device(&cfg.device)?;
            let generator = make_generator(&cfg.llm, &device, true)?
                .map(|g| Arc::new(Mutex::new(g)));
            let state = Arc::new(AppState {
                retriever: Arc::new(retriever),
                generator,
                cfg: cfg.clone(),
            });
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(serve(state, host, *port))
        }
        Commands::Download {
            embedder_only,
            llm_repo,
            llm_file,
            llm_tokenizer_repo,
        } => run_download(
            &cfg,
            *embedder_only,
            llm_repo.as_deref(),
            llm_file.as_deref(),
            llm_tokenizer_repo.as_deref(),
        ),
        Commands::Stats => run_stats(&cfg),
    }
}
