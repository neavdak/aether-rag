use crate::config::RetrievalConfig;
use crate::embedder::Embedder;
use crate::store::Store;
use anyhow::{Result, bail};
use rayon::prelude::*;
use serde::Serialize;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::time::Instant;

#[derive(Debug, Clone, Serialize)]
pub struct Hit {
    pub id: u32,
    pub score: f32,
    pub bm25_rank: Option<usize>,
    pub dense_rank: Option<usize>,
    pub bm25_score: Option<f32>,
    pub dense_score: Option<f32>,
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct RetrievalTimings {
    pub embed_ms: f64,
    pub bm25_ms: f64,
    pub dense_ms: f64,
    pub fuse_ms: f64,
    pub total_ms: f64,
}

#[derive(Debug, Clone, Copy)]
struct MinScored {
    id: u32,
    score: f32,
}

impl PartialEq for MinScored {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.score == other.score
    }
}
impl Eq for MinScored {}

impl PartialOrd for MinScored {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

// Reversed ordering so `BinaryHeap` acts as a min-heap (smallest score at the root;
// on ties, larger id is evicted first so smaller id wins).
impl Ord for MinScored {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.id.cmp(&other.id))
    }
}

/// 8-way unrolled dot product for SIMD auto-vectorization on NEON/AVX.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut acc4 = 0.0f32;
    let mut acc5 = 0.0f32;
    let mut acc6 = 0.0f32;
    let mut acc7 = 0.0f32;

    let (chunks_a, rem_a) = a.as_chunks::<8>();
    let (chunks_b, rem_b) = b.as_chunks::<8>();
    for (ca, cb) in chunks_a.iter().zip(chunks_b.iter()) {
        acc0 += ca[0] * cb[0];
        acc1 += ca[1] * cb[1];
        acc2 += ca[2] * cb[2];
        acc3 += ca[3] * cb[3];
        acc4 += ca[4] * cb[4];
        acc5 += ca[5] * cb[5];
        acc6 += ca[6] * cb[6];
        acc7 += ca[7] * cb[7];
    }

    let mut sum = (acc0 + acc1) + (acc2 + acc3) + (acc4 + acc5) + (acc6 + acc7);
    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        sum += x * y;
    }
    sum
}

/// Parallel brute-force cosine (dot-product) top-k search using bounded per-thread min-heaps.
pub fn dense_top_k(embeddings: &[f32], dim: usize, query: &[f32], k: usize) -> Vec<(u32, f32)> {
    if k == 0 || dim == 0 || embeddings.is_empty() || query.len() != dim {
        return Vec::new();
    }

    let merged = embeddings
        .par_chunks_exact(dim)
        .enumerate()
        .fold(
            || BinaryHeap::<MinScored>::with_capacity(k + 1),
            |mut heap, (idx, vec)| {
                let score = dot(vec, query);
                let item = MinScored {
                    id: idx as u32,
                    score,
                };
                if heap.len() < k {
                    heap.push(item);
                } else if let Some(&worst) = heap.peek()
                    && item < worst
                {
                    // Note: `MinScored` has reversed Ord, so `item < worst` means `item` is better.
                    heap.pop();
                    heap.push(item);
                }
                heap
            },
        )
        .reduce(
            || BinaryHeap::<MinScored>::with_capacity(k + 1),
            |mut a, b| {
                for item in b {
                    if a.len() < k {
                        a.push(item);
                    } else if let Some(&worst) = a.peek()
                        && item < worst
                    {
                        a.pop();
                        a.push(item);
                    }
                }
                a
            },
        );

    let mut out: Vec<(u32, f32)> = merged.into_iter().map(|m| (m.id, m.score)).collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}

/// Reciprocal Rank Fusion over BM25 and dense ranked candidate lists (1-based ranks).
pub fn rrf_fuse(
    bm25: &[(u32, f32)],
    dense: &[(u32, f32)],
    rrf_k: f32,
    w_bm25: f32,
    w_dense: f32,
    top_n: usize,
) -> Vec<Hit> {
    if top_n == 0 {
        return Vec::new();
    }
    let mut map: HashMap<u32, Hit> = HashMap::with_capacity(bm25.len() + dense.len());

    for (idx, &(id, score)) in bm25.iter().enumerate() {
        let rank = idx + 1;
        let contrib = w_bm25 / (rrf_k + rank as f32);
        let entry = map.entry(id).or_insert(Hit {
            id,
            score: 0.0,
            bm25_rank: None,
            dense_rank: None,
            bm25_score: None,
            dense_score: None,
        });
        entry.score += contrib;
        entry.bm25_rank = Some(rank);
        entry.bm25_score = Some(score);
    }

    for (idx, &(id, score)) in dense.iter().enumerate() {
        let rank = idx + 1;
        let contrib = w_dense / (rrf_k + rank as f32);
        let entry = map.entry(id).or_insert(Hit {
            id,
            score: 0.0,
            bm25_rank: None,
            dense_rank: None,
            bm25_score: None,
            dense_score: None,
        });
        entry.score += contrib;
        entry.dense_rank = Some(rank);
        entry.dense_score = Some(score);
    }

    let mut hits: Vec<Hit> = map.into_values().collect();
    hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
    hits.truncate(top_n);
    hits
}

/// Hybrid BM25 + dense vector retriever.
pub struct Retriever {
    pub store: Store,
    pub embedder: Box<dyn Embedder>,
    pub cfg: RetrievalConfig,
}

impl Retriever {
    pub fn new(store: Store, embedder: Box<dyn Embedder>, cfg: RetrievalConfig) -> Result<Self> {
        if store.manifest.model_id != embedder.model_id() {
            bail!(
                "Store embedder mismatch: store was indexed with '{}' (dim {}), \
                 but current embedder is '{}' (dim {}).",
                store.manifest.model_id,
                store.manifest.dim,
                embedder.model_id(),
                embedder.dim()
            );
        }
        if store.dim() != embedder.dim() {
            bail!(
                "Store dimension mismatch: store dim={}, embedder dim={}",
                store.dim(),
                embedder.dim()
            );
        }
        Ok(Self {
            store,
            embedder,
            cfg,
        })
    }

    pub fn retrieve(&self, query: &str) -> Result<(Vec<Hit>, RetrievalTimings)> {
        self.retrieve_top_n(query, self.cfg.top_n)
    }

    pub fn retrieve_top_n(
        &self,
        query: &str,
        top_n: usize,
    ) -> Result<(Vec<Hit>, RetrievalTimings)> {
        let total_t0 = Instant::now();
        let candidate_k = self.cfg.candidate_k.max(top_n);

        type DenseBranch = Result<(Vec<(u32, f32)>, f64, f64)>;
        let (bm25_res, dense_res) = rayon::join(
            || -> Result<(Vec<(u32, f32)>, f64)> {
                let t0 = Instant::now();
                let hits = self.store.bm25_search(query, candidate_k)?;
                Ok((hits, t0.elapsed().as_secs_f64() * 1000.0))
            },
            || -> DenseBranch {
                let t_embed = Instant::now();
                let q_vec = self.embedder.embed_query(query)?;
                let embed_ms = t_embed.elapsed().as_secs_f64() * 1000.0;

                let t_dense = Instant::now();
                let emb = self.store.embeddings();
                let hits = dense_top_k(&emb, self.store.dim(), &q_vec, candidate_k);
                let dense_ms = t_dense.elapsed().as_secs_f64() * 1000.0;
                Ok((hits, embed_ms, dense_ms))
            },
        );

        let (bm25_hits, bm25_ms) = bm25_res?;
        let (dense_hits, embed_ms, dense_ms) = dense_res?;

        let t_fuse = Instant::now();
        let fused = rrf_fuse(
            &bm25_hits,
            &dense_hits,
            self.cfg.rrf_k,
            self.cfg.bm25_weight,
            self.cfg.dense_weight,
            top_n,
        );
        let fuse_ms = t_fuse.elapsed().as_secs_f64() * 1000.0;
        let total_ms = total_t0.elapsed().as_secs_f64() * 1000.0;

        Ok((
            fused,
            RetrievalTimings {
                embed_ms,
                bm25_ms,
                dense_ms,
                fuse_ms,
                total_ms,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_matches_scalar() {
        let a: Vec<f32> = (0..19).map(|i| (i as f32) * 0.1 - 0.5).collect();
        let b: Vec<f32> = (0..19).map(|i| ((18 - i) as f32) * 0.07).collect();
        let expected: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let actual = dot(&a, &b);
        assert!((expected - actual).abs() < 1e-5);
    }

    #[test]
    fn dense_top_k_matches_naive_sort() {
        let dim = 16;
        let n = 100;
        let emb: Vec<f32> = (0..n * dim)
            .map(|i| ((i * 17 + 3) % 29) as f32 / 29.0)
            .collect();
        let query: Vec<f32> = (0..dim).map(|i| (i as f32) / dim as f32).collect();

        let fast = dense_top_k(&emb, dim, &query, 10);
        let mut naive: Vec<(u32, f32)> = emb
            .chunks_exact(dim)
            .enumerate()
            .map(|(i, v)| (i as u32, v.iter().zip(&query).map(|(a, b)| a * b).sum()))
            .collect();
        naive.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        naive.truncate(10);

        assert_eq!(fast.len(), 10);
        for (f, n) in fast.iter().zip(naive.iter()) {
            assert_eq!(f.0, n.0);
            assert!((f.1 - n.1).abs() < 1e-5);
        }
    }

    #[test]
    fn rrf_fuse_ordering_and_exact_score() {
        // Doc 2 appears in both at rank 2 (bm25) and rank 2 (dense) -> 1/62 + 1/62 = 2/62 = 0.032258064
        // Doc 1 appears only in bm25 at rank 1 -> 1/61 = 0.016393442
        // Doc 3 appears only in dense at rank 1 -> 1/61 = 0.016393442
        let bm25 = vec![(1, 5.0), (2, 4.0)];
        let dense = vec![(3, 0.9), (2, 0.8)];
        let hits = rrf_fuse(&bm25, &dense, 60.0, 1.0, 1.0, 5);
        assert_eq!(hits.len(), 3);
        assert_eq!(hits[0].id, 2);
        assert!((hits[0].score - (2.0 / 62.0)).abs() < 1e-6);
        assert_eq!(hits[0].bm25_rank, Some(2));
        assert_eq!(hits[0].dense_rank, Some(2));
        // Tie between 1 and 3 broken by id ascending -> 1 before 3
        assert_eq!(hits[1].id, 1);
        assert_eq!(hits[2].id, 3);
    }
}
