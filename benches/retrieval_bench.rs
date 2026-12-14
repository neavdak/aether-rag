use aether_rag::config::ChunkConfig;
use aether_rag::embedder::{Embedder, HashEmbedder};
use aether_rag::ingest::{WhitespaceCounter, chunk_files, collect_files};
use aether_rag::retriever::{RetrievalTimings, Retriever, dense_top_k, rrf_fuse};
use aether_rag::store::{Manifest, Store, build_store};
use criterion::{Criterion, black_box, criterion_group, criterion_main};
use std::fs;
use tempfile::TempDir;

fn make_synthetic_vectors(n: usize, dim: usize) -> Vec<f32> {
    let mut vecs = vec![0.0f32; n * dim];
    let mut seed: u64 = 0x1234_5678_9abc_def0;
    for chunk in vecs.chunks_exact_mut(dim) {
        let mut norm_sq = 0.0f32;
        for v in chunk.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let f = ((seed >> 33) as f32) / (u32::MAX as f32) - 0.5;
            *v = f;
            norm_sq += f * f;
        }
        let inv = norm_sq.sqrt().recip();
        for v in chunk.iter_mut() {
            *v *= inv;
        }
    }
    vecs
}

fn bench_dense_and_rrf(c: &mut Criterion) {
    let dim = 384;
    let n = 10_000;
    let emb = make_synthetic_vectors(n, dim);
    let q = make_synthetic_vectors(1, dim);

    c.bench_function("dense_top_k_10k_x_384", |b| {
        b.iter(|| dense_top_k(black_box(&emb), dim, black_box(&q), 50))
    });

    let bm25: Vec<(u32, f32)> = (0..50).map(|i| (i * 2, 10.0 - i as f32 * 0.1)).collect();
    let dense: Vec<(u32, f32)> = (0..50).map(|i| (i * 2 + 1, 0.9 - i as f32 * 0.01)).collect();
    c.bench_function("rrf_fuse_50_plus_50", |b| {
        b.iter(|| rrf_fuse(black_box(&bm25), black_box(&dense), 60.0, 1.0, 1.0, 5))
    });
}

fn bench_store_and_chunking(c: &mut Criterion) {
    let corpus_dir = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();

    // Generate 500 markdown docs (~20 chunks each = ~10k chunks).
    for i in 0..500 {
        let mut doc = format!("# Subsystem {i}\n\n");
        for j in 0..20 {
            doc.push_str(&format!(
                "## Module {j}\nParameter RPLiDAR_{i}_{j} baud 115200 slam indoor navigation obstacle avoidance.\n\n"
            ));
        }
        fs::write(corpus_dir.path().join(format!("doc_{i:03}.md")), doc).unwrap();
    }

    let chunk_cfg = ChunkConfig {
        max_tokens: 64,
        overlap_tokens: 8,
        extensions: vec!["md".into()],
    };
    let files = collect_files(corpus_dir.path(), &chunk_cfg.extensions).unwrap();

    c.bench_function("chunk_500_markdown_files", |b| {
        b.iter(|| chunk_files(corpus_dir.path(), black_box(&files), &WhitespaceCounter, &chunk_cfg))
    });

    let chunks = chunk_files(corpus_dir.path(), &files, &WhitespaceCounter, &chunk_cfg);
    let embedder = HashEmbedder::new(384);
    let texts: Vec<&str> = chunks.iter().map(|ch| ch.text.as_str()).collect();
    let embeddings = embedder.embed_documents(&texts).unwrap();
    let manifest = Manifest {
        model_id: embedder.model_id(),
        dim: embedder.dim(),
        pooling: "hash".to_string(),
        max_tokens: chunk_cfg.max_tokens,
        overlap_tokens: chunk_cfg.overlap_tokens,
        source_root: corpus_dir.path().to_string_lossy().to_string(),
        num_chunks: chunks.len(),
        num_files: files.len(),
        created_unix: 0,
        aether_version: "0.1.0".to_string(),
    };
    build_store(store_dir.path(), &chunks, embeddings, 384, &manifest).unwrap();

    c.bench_function("store_open_10k_chunks", |b| {
        b.iter(|| Store::open(black_box(store_dir.path())).unwrap())
    });

    let store = Store::open(store_dir.path()).unwrap();
    c.bench_function("bm25_search_10k_chunks", |b| {
        b.iter(|| store.bm25_search(black_box("RPLiDAR_42_3 baud 115200"), 50).unwrap())
    });

    let retriever = Retriever::new(
        store,
        Box::new(HashEmbedder::new(384)),
        aether_rag::config::RetrievalConfig::default(),
    )
    .unwrap();
    c.bench_function("hybrid_retrieve_hash_10k_chunks", |b| {
        b.iter(|| -> (Vec<_>, RetrievalTimings) {
            retriever
                .retrieve(black_box("indoor navigation obstacle avoidance"))
                .unwrap()
        })
    });
}

criterion_group!(benches, bench_dense_and_rrf, bench_store_and_chunking);
criterion_main!(benches);
