use aether_rag::config::{ChunkConfig, EmbedderConfig, RetrievalConfig};
use aether_rag::embedder::{BertEmbedder, Embedder, HashEmbedder};
use aether_rag::generator::build_messages;
use aether_rag::ingest::{WhitespaceCounter, chunk_files, collect_files};
use aether_rag::retriever::Retriever;
use aether_rag::store::{Manifest, Store, build_store};
use candle_core::Device;
use std::collections::HashSet;
use std::fs;
use tempfile::TempDir;

fn write_corpus(root: &std::path::Path) {
    fs::create_dir_all(root.join("drone")).unwrap();
    fs::create_dir_all(root.join("nav")).unwrap();
    fs::create_dir_all(root.join("src")).unwrap();

    fs::write(root.join(".gitignore"), "secret.md\n").unwrap();
    fs::write(
        root.join("secret.md"),
        "# Classified\nDo not index secret_token_xyz.\n",
    )
    .unwrap();

    fs::write(
        root.join("drone/sensors.md"),
        "# Hardware Sensors\n\n## IMU\nBMI088 runs over SPI at 10 MHz.\n\n## RPLiDAR A1M8\nConnect TX/RX to UART2 and configure baud rate 115200 with 5V motor PWM.\n",
    )
    .unwrap();

    fs::write(
        root.join("nav/slam.md"),
        "# Navigation\n\n## Indoor navigation\nEnable 2D SLAM with a 0.05m occupancy grid resolution, scan matching window 0.5m, and loop closure enabled.\n",
    )
    .unwrap();

    fs::write(
        root.join("src/avoid.rs"),
        "/// Compute steering adjustment to avoid obstacles in front of the drone.\npub fn avoid_obstacles(ranges_m: &[f32], min_clearance: f32) -> f32 {\n    let blocked = ranges_m.iter().any(|&r| r < min_clearance);\n    if blocked { 0.45 } else { 0.0 }\n}\n",
    )
    .unwrap();

    fs::write(
        root.join("notes.txt"),
        "Pre-flight checklist: verify propeller nuts and battery voltage above 22.8V.\n",
    )
    .unwrap();
}

#[test]
fn end_to_end_index_and_hybrid_retrieval() {
    let corpus = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    write_corpus(corpus.path());

    let chunk_cfg = ChunkConfig {
        max_tokens: 64,
        overlap_tokens: 8,
        extensions: vec!["md".into(), "rs".into(), "txt".into()],
    };
    let files = collect_files(corpus.path(), &chunk_cfg.extensions).unwrap();
    let chunks = chunk_files(corpus.path(), &files, &WhitespaceCounter, &chunk_cfg);

    // .gitignore must exclude secret.md.
    assert!(
        chunks.iter().all(|c| !c.path.contains("secret.md")),
        "secret.md should be ignored by .gitignore"
    );

    let embedder = HashEmbedder::new(384);
    let texts: Vec<&str> = chunks.iter().map(|c| c.text.as_str()).collect();
    let embeddings = embedder.embed_documents(&texts).unwrap();
    let unique_files: HashSet<&str> = chunks.iter().map(|c| c.path.as_str()).collect();

    let manifest = Manifest {
        model_id: embedder.model_id(),
        dim: embedder.dim(),
        pooling: "hash".to_string(),
        max_tokens: chunk_cfg.max_tokens,
        overlap_tokens: chunk_cfg.overlap_tokens,
        source_root: corpus.path().to_string_lossy().to_string(),
        num_chunks: chunks.len(),
        num_files: unique_files.len(),
        created_unix: 0,
        aether_version: "0.1.0".to_string(),
    };

    build_store(
        store_dir.path(),
        &chunks,
        embeddings,
        embedder.dim(),
        &manifest,
    )
    .unwrap();

    let store = Store::open(store_dir.path()).unwrap();
    assert!(store.open_ms < 50.0, "expected <50ms open, got {}", store.open_ms);

    // BM25-only exact technical identifier query.
    let bm25_hits = store.bm25_search("RPLiDAR A1M8 baud rate", 5).unwrap();
    assert!(!bm25_hits.is_empty());
    let bm25_top = store.chunk(bm25_hits[0].0);
    assert_eq!(bm25_top.path, "drone/sensors.md");

    let retriever = Retriever::new(store, Box::new(embedder), RetrievalConfig::default()).unwrap();

    // Fused hybrid query for exact sensor parameters.
    let (hits, _timings) = retriever.retrieve("RPLiDAR A1M8 baud rate").unwrap();
    assert!(!hits.is_empty());
    let top_chunk = retriever.store.chunk(hits[0].id);
    assert_eq!(top_chunk.path, "drone/sensors.md");
    assert!(top_chunk.text.contains("115200"));
    assert!(top_chunk.start_line <= 7 && top_chunk.end_line >= 7);

    // Query for obstacle avoidance must surface src/avoid.rs in top 3.
    let (avoid_hits, _) = retriever
        .retrieve("how does the drone avoid obstacles")
        .unwrap();
    let in_top3 = avoid_hits
        .iter()
        .take(3)
        .any(|h| retriever.store.chunk(h.id).path == "src/avoid.rs");
    assert!(in_top3, "expected src/avoid.rs in top 3 hits");

    // Prompt assembly must include [S1] path:start-end citation labels.
    let (messages, sources) = build_messages(
        "What is the RPLiDAR baud rate?",
        &hits,
        &retriever.store,
        &[],
        2048,
        256,
        &WhitespaceCounter,
    );
    assert!(!sources.is_empty());
    let user_msg = messages.last().unwrap();
    assert!(user_msg.content.contains("[S1] drone/sensors.md:"));
}

#[test]
#[ignore = "requires locally cached BAAI/bge-small-en-v1.5 weights"]
fn cached_bert_embedder_smoke_test() {
    let cfg = EmbedderConfig::default();
    let emb = BertEmbedder::load(&cfg, &Device::Cpu, true).unwrap();
    let q = emb.embed_query("how does the drone avoid obstacles").unwrap();
    assert_eq!(q.len(), 384);
}
