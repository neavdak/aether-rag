<div align="center">

# AetherRAG

**Zero-Dependency, Air-Gapped Hybrid RAG Engine in a Single ~13 MB Rust Binary**

[![Rust 2024](https://img.shields.io/badge/Rust-2024%20Edition-orange?logo=rust)](https://www.rust-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Air-Gapped](https://img.shields.io/badge/Runtime-100%25%20Offline-10b981)](#engineering-deep-dive)
[![Engine](https://img.shields.io/badge/Search-Tantivy%20BM25%20%2B%20Candle%20BGE-38bdf8)](#system-architecture)

[Quick Start](#quick-start-60-seconds) • [Architecture](#system-architecture) • [Web UI](#embedded-web-ui) • [Benchmarks](#measured-benchmarks-apple-m1-pro-macos-2721) • [CLI & Config](#cli-subcommands--flags-reference) • [HTTP & OpenAI API](#http--openai-sdk-examples)

</div>

---

AetherRAG compiles an entire Retrieval-Augmented Generation stack—structure-aware document chunking, dense neural embeddings (**Candle BERT/BGE**), full-text **Tantivy BM25** search, **Reciprocal Rank Fusion (RRF)**, zero-copy memory-mapped vector storage (**rkyv + memmap2**), an OpenAI-compatible HTTP/SSE server with an embedded Web UI, and in-process quantized **GGUF LLM** inference—into a **single native executable** (`13.1 MB` with Apple Accelerate) with zero Python runtime, Docker containers, or external vector database servers.

## Embedded Web UI

Running `aether-rag serve` exposes both an OpenAI-compatible API and a zero-dependency, single-file dark-mode dashboard at `http://127.0.0.1:8080/` (`src/ui.html` compiled straight into the binary):

![AetherRAG Offline Web UI](docs/webui.png)

- **Instant Hybrid Search (`POST /v1/retrieve`)**: Inspect `[S1]`–`[S5]` ranked chunks, line-level source citations, RRF/BM25/dense rank breakdowns, and sub-20 ms latency pills.
- **Live Streamed LLM Synthesis (`POST /v1/chat/completions`)**: Streams tokens over Server-Sent Events (SSE) with real-time progress status and clickable source references.
- **100% Air-Gapped**: Zero external fonts, CDNs, or JavaScript dependencies.

---

## Why AetherRAG?

| Dimension | Standard Python RAG Stack (`LangChain + Chroma/Qdrant + FastAPI`) | AetherRAG (`Rust Single Binary`) |
| --- | --- | --- |
| **Deployment Footprint** | `1–3 GB` container images & Python venv | **`13.1 MB`–`13.2 MB`** stripped native binary |
| **Cold Store Open** | Seconds (DB startup + JSON/pickle deserialization) | **`1.14 ms`–`2.15 ms`** (`rkyv` + `memmap2` zero-copy) |
| **Retrieval Precision** | Often dense-only; weak on exact IDs/baud rates/errors | **Hybrid BM25 + Dense Cosine fused via RRF (`k = 60`)** |
| **Concurrency** | Python GIL bottlenecks | **Rayon** work-stealing parallel chunking & SIMD scan |
| **Air-Gap Posture** | Runtime telemetry / hub checks common | **`query`, `chat`, `serve`, `stats` strictly offline (`offline = true`)** |
| **Local LLM** | External server required | **In-process Candle GGUF** (`qwen2`, `qwen3`, `llama`) or local HTTP |

---

## System Architecture

```mermaid
flowchart TD
    subgraph Ingest["Ingestion Pipeline (CLI: index)"]
        D["Docs (.md, .txt, .pdf, .rs, .py)"] --> C["1. Structure-Aware Chunker (Markdown + Heuristic Code + HF Tokenizer)"]
        C --> B["2a. Tantivy BM25 Indexer"]
        C --> E["2b. Candle BERT/BGE Embedder (CLS/Mean + L2)"]
        B --> T["./rag_store/tantivy/"]
        E --> V["./rag_store/vectors.rkyv (rkyv Zero-Copy)"]
    end

    subgraph Query["Query & Serve Pipeline (CLI: query / chat / serve)"]
        P["User Prompt"] --> Q1["3a. Tantivy BM25 Top-K"]
        P --> Q2["3b. Query Embed + Rayon SIMD Cosine Top-K"]
        Q1 --> R["4. Reciprocal Rank Fusion (k = 60)"]
        Q2 --> R
        R --> L["5. Grounded Prompt + Candle GGUF / HTTP LLM"]
        L --> O["Streamed Answer + [path:start-end] Citations"]
    end
```

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                        INGESTION PIPELINE (CLI: `index`)                │
│                                                                         │
│  Docs (.md, .txt, .pdf, .rs, .py)                                       │
│         │                                                               │
│         ▼                                                               │
│  [1. Structure-Aware Chunker] ──► Markdown headings / heuristic code    │
│         │                         + exact HF tokenizer sliding window   │
│         ├───────────────────────────────┐                               │
│         ▼                               ▼                               │
│  [2a. Lexical Indexer]          [2b. Neural Embedder (Candle)]          │
│  Tantivy BM25 Inverted Index    Tokenizers + BERT/BGE (CLS/Mean + L2)   │
│         │                               │                               │
│         ▼                               ▼                               │
│  ./rag_store/tantivy/           ./rag_store/vectors.rkyv (Zero-Copy)    │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│                        QUERY PIPELINE (CLI: `query` / `chat` / `serve`) │
│                                                                         │
│  User Prompt                                                            │
│         │                                                               │
│         ├───────────────────────────────┐                               │
│         ▼                               ▼                               │
│  [3a. BM25 Keyword Search]      [3b. Dense Cosine Scan (Rayon SIMD)]    │
│  Top-K exact term matches       Top-K semantic matches                  │
│         │                               │                               │
│         └───────────────┬───────────────┘                               │
│                         ▼                                               │
│         [4. Reciprocal Rank Fusion (RRF)]                               │
│         Merges & re-ranks lexical + semantic scores (k = 60)            │
│                         │                                               │
│                         ▼                                               │
│         [5. Local LLM Inference Engine]                                 │
│         Candle GGUF (Qwen2 / Qwen3 / Llama) or OpenAI-compatible HTTP   │
│                         │                                               │
│                         ▼                                               │
│         Grounded Response + Exact Source Citations                      │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Quick Start (60 Seconds)

### 1. Build
Requires Rust (`rustc 1.100.1+`). `.cargo/config.toml` enables `-C target-cpu=native`.

```bash
# Apple Silicon (recommended: ~1.6x faster BGE embedding + 13.1 MB binary)
cargo build --release --features accelerate

# Linux / x86_64 CPU default
cargo build --release

# NVIDIA CUDA
cargo build --release --features cuda
```

### 2. Pre-Cache Models (Only Step Requiring Internet)
```bash
# Cache the default embedder (BAAI/bge-small-en-v1.5, ~127 MiB)
./target/release/aether-rag download --embedder-only

# Optional: also cache a lightweight Qwen2.5-0.5B GGUF (~469 MiB) for local CPU synthesis
./target/release/aether-rag download \
  --llm-repo Qwen/Qwen2.5-0.5B-Instruct-GGUF \
  --llm-file qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --llm-tokenizer-repo Qwen/Qwen2.5-0.5B-Instruct
```

### 3. Index & Query 100% Offline
```bash
# Index the bundled drone/SLAM/code sample corpus
./target/release/aether-rag index ./examples/sample_docs --out ./rag_store

# Retrieval-only query (sub-20 ms)
./target/release/aether-rag query "RPLiDAR A1M8 baud rate" --no-llm

# Full RAG query with in-process GGUF synthesis
./target/release/aether-rag query "How is SLAM configured for indoor navigation?" \
  --gguf-repo Qwen/Qwen2.5-0.5B-Instruct-GGUF \
  --gguf-file qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --llm-tokenizer-repo Qwen/Qwen2.5-0.5B-Instruct

# Interactive REPL (/sources to inspect retrieved chunks, /exit to quit)
./target/release/aether-rag chat

# Launch Web UI + OpenAI-compatible REST/SSE server at http://127.0.0.1:8080
./target/release/aether-rag serve --port 8080
```

### Zero-Model Mode (`--embedder hash`)
Test indexing and hybrid search instantly with zero downloaded weights using deterministic FNV-1a feature hashing:
```bash
./target/release/aether-rag --embedder hash index ./examples/sample_docs --out /tmp/aether_hash
./target/release/aether-rag --embedder hash --store /tmp/aether_hash query "RPLiDAR A1M8 baud rate" --no-llm
```

---

## Engineering Deep Dive

1. **Structure-Aware Chunking (`src/ingest.rs`)**:
   - Recursively walks directories via `ignore::WalkBuilder` with `require_git(false)` so `.gitignore` rules work inside or outside Git repositories.
   - Tracks Markdown heading stacks (`H1 > H2 > H3`), skips empty heading-only parent sections, and treats fenced code blocks (` ``` ` / `~~~`) and Markdown tables (`|`) as atomic units when they fit within `max_tokens`.
   - Splits `.rs` and `.py` files at column-0 top-level definitions using compiled regexes, attaching preceding contiguous doc comments (`///`, `//!`), attributes (`#[...]`), and decorators (`@...`), and splits `.pdf` files via `pdf-extract`.
   - Measures chunk sizes and trailing line-level overlap (`384` / `64` tokens by default) using the exact Hugging Face tokenizer (`HfTokenCounter`), with `WhitespaceCounter` for hash/test mode.
2. **Neural Embedding Engine (`src/embedder.rs`)**:
   - Loads `BAAI/bge-small-en-v1.5` (`384`-dim) from `.safetensors` via `VarBuilder::from_mmaped_safetensors`.
   - Supports `[CLS]` pooling (official BGE default) and masked mean pooling, sorting batches longest-first (`batch_size = 32`) to minimize padding waste and L2-normalizing vectors so cosine similarity reduces to a dot product.
3. **Zero-Copy Storage (`src/store.rs`)**:
   - Serializes `VectorIndex` (`chunks` metadata + row-major `embeddings`) with `rkyv` 0.8 and writes atomically (`vectors.rkyv.tmp` → `vectors.rkyv`), alongside a Tantivy BM25 inverted index (`text`, `heading`, `path`, `chunk_id`) and `manifest.json`.
   - `Store::open()` validates the `memmap2` buffer **once** via `rkyv::access`, then accesses chunk slices via `access_unchecked` and reinterprets little-endian `f32_le` slices to `&[f32]` with zero allocation (`const` size & alignment assertions enforced at compile time).
4. **Concurrent Hybrid Retrieval & RRF (`src/retriever.rs`)**:
   - Uses `rayon::join` to execute Tantivy BM25 (`parse_query_lenient`) in parallel with query embedding + a Rayon parallel dense scan using an 8-way unrolled `dot()` kernel and per-thread bounded min-heaps.
   - Merges both candidate sets with Reciprocal Rank Fusion:
     $$\text{RRF}(d) = \frac{w_{\text{BM25}}}{k + \text{rank}_{\text{BM25}}(d)} + \frac{w_{\text{Dense}}}{k + \text{rank}_{\text{Dense}}(d)} \quad (k = 60)$$
5. **Grounded Generation & Server (`src/generator.rs`, `src/server.rs`, `src/ui.html`)**:
   - Packs top-$N$ chunks within `max_context_tokens - max_new_tokens - 256` with strict grounding instructions and `[path:start_line-end_line]` citation formatting.
   - Supports in-process Candle GGUF (`qwen2`, `qwen3` with `<think>` prefill suppression, `llama`) and streaming OpenAI-compatible HTTP backends (Ollama, `llama-server`, LM Studio), plus an Axum server (`GET /`, `GET /health`, `POST /v1/retrieve`, `POST /v1/chat/completions`).

---

## Repository Structure

```text
aether-rag/
├── Cargo.toml                 # Feature flags: cpu (default), pdf (default), accelerate, metal, cuda
├── LICENSE                    # MIT License
├── README.md
├── docs/
│   └── webui.png              # Screenshot of embedded offline Web UI
├── benches/
│   └── retrieval_bench.rs     # Criterion.rs benchmarks
├── examples/
│   └── sample_docs/           # Drone hardware, SLAM config, PX4 failsafes, Rust & Python samples
├── src/
│   ├── lib.rs                 # Public library crate exports
│   ├── main.rs                # Clap CLI (index, query, chat, serve, download, stats)
│   ├── config.rs              # TOML configuration + device selection
│   ├── hub.rs                 # Local-first Hugging Face cache resolver (offline guard)
│   ├── ingest.rs              # File walker, Markdown/heuristic code/PDF chunker
│   ├── embedder.rs            # Candle BERT/BGE embedder + FNV-1a HashEmbedder
│   ├── store.rs               # rkyv + memmap2 zero-copy store + Tantivy BM25 wrapper
│   ├── retriever.rs           # Parallel SIMD cosine scan + RRF fusion
│   ├── generator.rs           # Candle GGUF (Qwen2/Qwen3/Llama) & OpenAI HTTP client
│   ├── server.rs              # Axum HTTP/SSE server + embedded UI route
│   └── ui.html                # Self-contained offline Web UI
└── tests/
    └── integration_test.rs    # End-to-end indexing, .gitignore, hybrid retrieval & prompt tests
```

---

## Measured Benchmarks (Apple M1 Pro, macOS 27.2.1)

All measurements below were recorded on an **Apple M1 Pro** in release mode (`-C target-cpu=native`).

### Blueprint Targets vs. Measured Results

| Metric | Blueprint Target | Measured (Apple M1 Pro) | Status |
| --- | --- | --- | --- |
| **Cold Store Open** (`7,532` real chunks) | `< 5 ms` | `1.70 ms` (`stats`) / `1.91–2.15 ms` (`query`) | **Met** |
| **Cold Store Open** (`10,000` synthetic chunks, Criterion) | `< 5 ms` | `1.14 ms` median | **Met** |
| **Hybrid Query Latency** (`7,532` real chunks, Accelerate) | `~12–18 ms` (CPU) / `< 4 ms` (GPU) | `14.72–14.81 ms` warm (`18.85 ms` cold) | **Met (CPU)** / GPU untested (Metal panic) |
| **Binary Size (stripped release)** | `~14 MB` | `13.1 MB` (`accelerate`, 13,093,792 B) / `13.2 MB` (`cpu`, 13,208,432 B) / `14.1 MB` (`metal`, 14,134,880 B) | **Met** |
| **Idle / Query Memory Footprint (No LLM)** | `~45 MB` | `289.6 MB` max RSS / `159.4–161.1 MB` peak footprint (`/usr/bin/time -l`) | **Missed** (`~127 MiB` f32 BGE weights + `17.21 MB` `vectors.rkyv`) |

### Retrieval Latency Breakdown (`bench_store`: 393 files, 7,532 real Rust/Markdown chunks, Accelerate)

| Stage | Warm Run 2 | Warm Run 3 | Cold Run 1 |
| --- | --- | --- | --- |
| **Query Embed (`BAAI/bge-small-en-v1.5`)** | `14.16 ms` | `14.12 ms` | `18.15 ms` |
| **Tantivy BM25 (`candidate_k = 50`)** | `0.68 ms` | `0.62 ms` | `0.64 ms` |
| **Rayon Dense Scan (`7,532 × 384`)** | `0.49 ms` | `0.45 ms` | `0.52 ms` |
| **RRF Fusion (`top_n = 5`)** | `0.01 ms` | `0.01 ms` | `0.01 ms` |
| **Total Retrieval (`embed` + parallel BM25/dense + fuse)** | `14.81 ms` | `14.72 ms` | `18.85 ms` |
| **Process Wall Time (`/usr/bin/time -l`)** | `0.05 s` | `0.05 s` | `0.26 s` |

> **Takeaway:** Tantivy BM25 (`~0.65 ms`) and the Rayon SIMD dense scan (`~0.48 ms`) are both sub-millisecond and overlap with query embedding via `rayon::join`; **BGE query embedding (`~14.1 ms`) accounts for >95% of total retrieval latency**.

### Indexing Throughput (`BAAI/bge-small-en-v1.5`, `batch_size = 32`)

| Corpus & Backend | Files / Chunks | Chunking | Embedding Throughput | Store Write |
| --- | --- | --- | --- | --- |
| `examples/sample_docs` (Default CPU) | 5 files / 12 chunks | `2.7 ms` | `3,777.5 ms` (`3.2 chunks/s`) | `377.5 ms` |
| `tantivy-0.24.2/src/query` (Default CPU) | 55 files / 839 chunks | `526.5 ms` | `188,091.2 ms` (`4.5 chunks/s`) | `338.3 ms` |
| `tantivy-0.24.2/src/query` (`--features accelerate`) | 55 files / 839 chunks | `522.4 ms` | `115,861.8 ms` (`7.2 chunks/s`) | `321.5 ms` |
| `tantivy-0.24.2/src/query` (`--features metal --device metal`) | 55 files / 839 chunks | — | Runtime panic (`swap_remove index (is 0) should be < len (is 0)`) | — |
| `bench_corpus` (`tantivy` + `candle-core` + `candle-transformers`, `--features accelerate`) | 393 files / 7,532 chunks | `3,750.7 ms` | `1,056,035.8 ms` (`7.1 chunks/s`) | `379.9 ms` |

`bench_store` disk footprint: `vectors.rkyv` = `17.21 MB`, `tantivy/` = `1.99 MB`.

### Criterion Microbenchmarks (`cargo bench --offline`)

| Benchmark | Median Time |
| --- | --- |
| `dense_top_k_10k_x_384` (`k = 50`) | `269.39 µs` |
| `rrf_fuse_50_plus_50` (`top_n = 5`) | `4.48 µs` |
| `bm25_search_10k_chunks` (`k = 50`) | `225.54 µs` |
| `store_open_10k_chunks` | `1.14 ms` |
| `hybrid_retrieve_hash_10k_chunks` | `410.16 µs` |
| `chunk_500_markdown_files` | `7.95 ms` |

### Local LLM Inference (`Qwen/Qwen2.5-0.5B-Instruct-GGUF`, `Q4_K_M`, CPU)

- **Decode speed**: `25.5–32.8 tok/s`
- **Prompt evaluation speed**: `~50 tok/s` (`266 tok` in `4,996.6 ms`, `706 tok` in `14,122.1 ms`, `892 tok` in `18,093.5 ms`)

### Reproducing Benchmarks & Tests

```bash
# Unit + integration tests
cargo test --offline

# Cached BGE embedder smoke test (after `aether-rag download --embedder-only`)
cargo test --offline -- --ignored

# Criterion microbenchmarks
cargo bench --offline

# Process RSS & retrieval timing on an indexed store
/usr/bin/time -l ./target/release/aether-rag --store ./bench_store query "how does the query parser handle phrase queries" --no-llm
```

---

## CLI Subcommands & Flags Reference

Global flags:
`--config <FILE>`, `--store <DIR>`, `--device <auto|cpu|metal|cuda>`, `--embedder <bert|hash>`, `--llm-backend <candle|http|none>`, `--gguf-path <FILE>`, `--gguf-repo <REPO>`, `--gguf-file <FILE>`, `--llm-tokenizer-repo <REPO>`, `-v`

| Subcommand | Description |
| --- | --- |
| `index <DIR> [--out <DIR>] [--allow-download]` | Walk, chunk, embed, and write `vectors.rkyv` + `tantivy/` + `manifest.json` |
| `query "<PROMPT>" [--top-n N] [--no-llm] [--json]` | Run hybrid retrieval and optionally stream a grounded LLM response |
| `chat [--no-llm]` | Interactive offline REPL with 2-turn rolling history (`/sources`, `/exit`) |
| `serve [--host 127.0.0.1] [--port 8080]` | Start the Axum Web UI (`GET /`) and OpenAI-compatible HTTP/SSE API |
| `download [--embedder-only] [--llm-repo ...] [--llm-file ...] [--llm-tokenizer-repo ...]` | Pre-populate the local Hugging Face cache |
| `stats` | Display store metadata, file sizes, and `open_ms` |

---

## `aether.toml` Configuration Reference

AetherRAG loads `./aether.toml` automatically if present (or `--config <path>`). CLI flags override TOML values.

```toml
store_dir = "./rag_store"
device = "auto" # "auto" | "cpu" | "metal" | "cuda"

[chunk]
max_tokens = 384
overlap_tokens = 64
extensions = ["md", "markdown", "txt", "pdf", "rs", "py"]

[embedder]
kind = "bert" # "bert" | "hash"
repo = "BAAI/bge-small-en-v1.5"
# local_dir = "/path/to/local/bge"
pooling = "cls" # "cls" (default for BGE) | "mean"
query_prefix = "Represent this sentence for searching relevant passages: "
batch_size = 32
max_seq_len = 512
hash_dim = 384

[retrieval]
candidate_k = 50
top_n = 5
rrf_k = 60.0
bm25_weight = 1.0
dense_weight = 1.0

[llm]
backend = "candle" # "candle" | "http" | "none"
gguf_repo = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
gguf_file = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
# gguf_path = "/path/to/model.gguf"
tokenizer_repo = "Qwen/Qwen2.5-1.5B-Instruct"
# tokenizer_path = "/path/to/tokenizer.json"
http_base_url = "http://localhost:11434/v1"
http_model = "qwen2.5:1.5b"
max_context_tokens = 4096
max_new_tokens = 512
temperature = 0.2
top_p = 0.9
repeat_penalty = 1.1
seed = 42
```

---

## HTTP & OpenAI SDK Examples

### `curl` Endpoints
```bash
# Health check
curl -sS http://127.0.0.1:8080/health

# Hybrid retrieval (BM25 + Dense + RRF)
curl -sS -X POST http://127.0.0.1:8080/v1/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"query":"RPLiDAR baud rate","top_n":3}'

# OpenAI-compatible non-streaming completion
curl -sS -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "What is the RPLiDAR A1M8 baud rate?"}],
    "stream": false,
    "top_n": 2,
    "max_tokens": 128
  }'

# OpenAI-compatible SSE streaming completion
curl -sS -N -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "What is the RPLiDAR A1M8 baud rate?"}],
    "stream": true,
    "top_n": 2,
    "max_tokens": 128
  }'
```

### Python `openai` Client Drop-In
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="offline")

resp = client.chat.completions.create(
    model="aether-rag",
    messages=[{"role": "user", "content": "How is SLAM configured for indoor navigation?"}],
    stream=False,
)
print(resp.choices[0].message.content)
```

---

## Feature Flags

| Flag | Default | Description |
| --- | --- | --- |
| `cpu` | Yes | Pure-Rust CPU execution |
| `pdf` | Yes | PDF text extraction via `pdf-extract` (disable with `--no-default-features --features cpu`) |
| `accelerate` | No | Apple Accelerate BLAS/vDSP acceleration (recommended on Apple Silicon) |
| `metal` | No | Apple Metal GPU backend for Candle |
| `cuda` | No | NVIDIA CUDA backend for Candle |

---

## Known Limitations

1. **Heuristic Code Chunking**: Uses regex boundaries on column-0 Rust/Python definitions rather than a `tree-sitter` AST parser.
2. **No `nomic-embed` Architecture**: Supports BERT/BGE/MiniLM architectures (`BertModel`); `nomic-embed-text-v1.5` requires rotary/SwiGLU extensions not included here.
3. **Full Re-Index Only**: `index` rebuilds `vectors.rkyv` and `tantivy/` from scratch; incremental upserts/deletes are not supported.
4. **Small Verification LLM Quality**: `Qwen2.5-0.5B-Instruct-Q4_K_M` produces terse answers and may omit inline `[path:start-end]` citations on multi-chunk prompts; larger GGUF models (`1.5B`–`8B`) or local `http` servers (e.g., Ollama) give stronger citation adherence.
5. **CPU Prompt Eval & Metal Runtime**: CPU prompt evaluation runs at `~50 tok/s` (~10–14 s for a 500–700 token prompt). On macOS, `--features accelerate` is recommended; `--features metal` compiles cleanly (`14.1 MB`) but panicked at runtime during BGE embedding under sandboxed macOS execution (`swap_remove index (is 0) should be < len (is 0)`).

---

## License

Released under the [MIT License](LICENSE).
