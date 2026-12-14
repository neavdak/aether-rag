use crate::config::EmbedderConfig;
use crate::hub::resolve_hf_file;
use crate::ingest::TokenCount;
use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config as BertConfig};
use std::path::PathBuf;
use std::sync::Arc;
use tokenizers::{PaddingParams, PaddingStrategy, Tokenizer, TruncationParams};

/// Dense vector embedder interface.
pub trait Embedder: Send + Sync {
    fn dim(&self) -> usize;
    fn model_id(&self) -> String;
    /// Embed document passages into a row-major `Vec<f32>` of length `texts.len() * self.dim()`.
    fn embed_documents(&self, texts: &[&str]) -> Result<Vec<f32>>;
    /// Embed a search query (applying any configured query prefix).
    fn embed_query(&self, query: &str) -> Result<Vec<f32>>;
}

/// Token counter backed by a Hugging Face tokenizer (without special tokens).
#[derive(Clone)]
pub struct HfTokenCounter {
    tokenizer: Arc<Tokenizer>,
}

impl HfTokenCounter {
    pub fn new(tokenizer: Arc<Tokenizer>) -> Self {
        Self { tokenizer }
    }
}

impl TokenCount for HfTokenCounter {
    fn count(&self, text: &str) -> usize {
        self.tokenizer
            .encode(text, false)
            .map(|enc| enc.len())
            .unwrap_or_else(|_| text.split_whitespace().count())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolingStrategy {
    Cls,
    Mean,
}

impl PoolingStrategy {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "cls" => Ok(Self::Cls),
            "mean" => Ok(Self::Mean),
            other => bail!("Unknown pooling strategy '{other}' (expected 'cls' or 'mean')"),
        }
    }
}

/// Candle BERT / BGE neural embedder.
pub struct BertEmbedder {
    model: BertModel,
    embed_tokenizer: Tokenizer,
    counter_tokenizer: Arc<Tokenizer>,
    device: Device,
    dim: usize,
    model_id: String,
    pooling: PoolingStrategy,
    query_prefix: String,
    batch_size: usize,
}

impl BertEmbedder {
    pub fn load(cfg: &EmbedderConfig, device: &Device, offline: bool) -> Result<Self> {
        let (config_path, tokenizer_path, weights_path) = resolve_bert_paths(cfg, offline)?;

        let config_raw = std::fs::read_to_string(&config_path)
            .with_context(|| format!("Failed to read {}", config_path.display()))?;
        let bert_cfg: BertConfig = serde_json::from_str(&config_raw)
            .with_context(|| format!("Failed to parse BERT config {}", config_path.display()))?;
        let dim = bert_cfg.hidden_size;

        let base_tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer {}: {e}", tokenizer_path.display()))?;
        let counter_tokenizer = Arc::new(base_tokenizer.clone());

        let mut embed_tokenizer = base_tokenizer;
        embed_tokenizer.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            ..Default::default()
        }));
        embed_tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: cfg.max_seq_len,
                ..Default::default()
            }))
            .map_err(|e| anyhow::anyhow!("Failed to configure tokenizer truncation: {e}"))?;

        // SAFETY: The safetensors file is read-only for the lifetime of the VarBuilder / model weights.
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[weights_path], DType::F32, device)
                .context("Failed to mmap BERT safetensors weights")?
        };
        let model = BertModel::load(vb, &bert_cfg).context("Failed to load BertModel weights")?;

        let pooling = PoolingStrategy::parse(&cfg.pooling)?;
        let model_id = if let Some(dir) = &cfg.local_dir {
            format!("local:{}", dir.display())
        } else {
            cfg.repo.clone()
        };

        Ok(Self {
            model,
            embed_tokenizer,
            counter_tokenizer,
            device: device.clone(),
            dim,
            model_id,
            pooling,
            query_prefix: cfg.query_prefix.clone(),
            batch_size: cfg.batch_size.max(1),
        })
    }

    /// Expose a tokenizer-accurate counter for document chunking.
    pub fn token_counter(&self) -> HfTokenCounter {
        HfTokenCounter::new(Arc::clone(&self.counter_tokenizer))
    }

    fn embed_batch(&self, batch: &[&str]) -> Result<Vec<Vec<f32>>> {
        let encodings = self
            .embed_tokenizer
            .encode_batch(batch.to_vec(), true)
            .map_err(|e| anyhow::anyhow!("Tokenization failed: {e}"))?;

        let bs = encodings.len();
        let seq_len = encodings.iter().map(|e| e.len()).max().unwrap_or(0);
        if seq_len == 0 {
            return Ok(vec![vec![0.0; self.dim]; bs]);
        }

        let mut ids_flat = Vec::with_capacity(bs * seq_len);
        let mut type_ids_flat = Vec::with_capacity(bs * seq_len);
        let mut mask_flat = Vec::with_capacity(bs * seq_len);

        for enc in &encodings {
            ids_flat.extend_from_slice(enc.get_ids());
            type_ids_flat.extend_from_slice(enc.get_type_ids());
            mask_flat.extend_from_slice(enc.get_attention_mask());
        }

        let input_ids = Tensor::from_vec(ids_flat, (bs, seq_len), &self.device)?;
        let token_type_ids = Tensor::from_vec(type_ids_flat, (bs, seq_len), &self.device)?;
        let attention_mask = Tensor::from_vec(mask_flat, (bs, seq_len), &self.device)?;

        let hidden = self
            .model
            .forward(&input_ids, &token_type_ids, Some(&attention_mask))?;

        let pooled = match self.pooling {
            PoolingStrategy::Cls => hidden.i((.., 0, ..))?,
            PoolingStrategy::Mean => {
                let mask_f = attention_mask.to_dtype(DType::F32)?.unsqueeze(2)?;
                let masked = hidden.broadcast_mul(&mask_f)?;
                let summed = masked.sum(1)?;
                let denom = mask_f.sum(1)?.clamp(1e-9, f64::MAX)?;
                summed.broadcast_div(&denom)?
            }
        };

        let norm = pooled
            .sqr()?
            .sum_keepdim(1)?
            .sqrt()?
            .clamp(1e-12, f64::MAX)?;
        let normalized = pooled.broadcast_div(&norm)?;
        Ok(normalized.to_vec2::<f32>()?)
    }
}

impl Embedder for BertEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn model_id(&self) -> String {
        self.model_id.clone()
    }

    fn embed_documents(&self, texts: &[&str]) -> Result<Vec<f32>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        // Sort longest-first to minimize padding waste per batch, then restore original order.
        let mut order: Vec<usize> = (0..texts.len()).collect();
        order.sort_by(|&a, &b| texts[b].len().cmp(&texts[a].len()));

        let mut out = vec![0.0f32; texts.len() * self.dim];
        let total_batches = order.len().div_ceil(self.batch_size);

        for (batch_idx, chunk_indices) in order.chunks(self.batch_size).enumerate() {
            if batch_idx > 0 && batch_idx % 10 == 0 {
                eprintln!(
                    "Embedding batch {batch_idx}/{total_batches} ({}/{} chunks)...",
                    batch_idx * self.batch_size,
                    texts.len()
                );
            }
            let batch_texts: Vec<&str> = chunk_indices.iter().map(|&i| texts[i]).collect();
            let vecs = self.embed_batch(&batch_texts)?;
            for (&orig_idx, vec) in chunk_indices.iter().zip(vecs.iter()) {
                let start = orig_idx * self.dim;
                out[start..start + self.dim].copy_from_slice(vec);
            }
        }

        Ok(out)
    }

    fn embed_query(&self, query: &str) -> Result<Vec<f32>> {
        if self.query_prefix.is_empty() {
            self.embed_documents(&[query])
        } else {
            let prefixed = format!("{}{}", self.query_prefix, query);
            self.embed_documents(&[prefixed.as_str()])
        }
    }
}

fn resolve_bert_paths(cfg: &EmbedderConfig, offline: bool) -> Result<(PathBuf, PathBuf, PathBuf)> {
    if let Some(dir) = &cfg.local_dir {
        let config_p = dir.join("config.json");
        let tok_p = dir.join("tokenizer.json");
        let weights_p = dir.join("model.safetensors");
        for p in [&config_p, &tok_p, &weights_p] {
            if !p.exists() {
                bail!("Missing local embedder file: {}", p.display());
            }
        }
        Ok((config_p, tok_p, weights_p))
    } else {
        let config_p = resolve_hf_file(&cfg.repo, "config.json", offline)?;
        let tok_p = resolve_hf_file(&cfg.repo, "tokenizer.json", offline)?;
        let weights_p = resolve_hf_file(&cfg.repo, "model.safetensors", offline)?;
        Ok((config_p, tok_p, weights_p))
    }
}

/// Deterministic FNV-1a feature-hashing embedder for offline tests and zero-model mode.
#[derive(Debug, Clone)]
pub struct HashEmbedder {
    dim: usize,
}

impl HashEmbedder {
    pub fn new(dim: usize) -> Self {
        Self { dim: dim.max(1) }
    }

    fn embed_one(&self, text: &str) -> Vec<f32> {
        let mut vec = vec![0.0f32; self.dim];
        let lower = text.to_ascii_lowercase();
        for tok in lower.split(|c: char| !c.is_alphanumeric()) {
            if tok.is_empty() {
                continue;
            }
            let h = fnv1a_64(tok.as_bytes());
            let bucket = (h % self.dim as u64) as usize;
            let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
            vec[bucket] += sign;
        }
        l2_normalize(&mut vec);
        vec
    }
}

impl Embedder for HashEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn model_id(&self) -> String {
        format!("hash-{}", self.dim)
    }

    fn embed_documents(&self, texts: &[&str]) -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(texts.len() * self.dim);
        for &t in texts {
            out.extend_from_slice(&self.embed_one(t));
        }
        Ok(out)
    }

    fn embed_query(&self, query: &str) -> Result<Vec<f32>> {
        Ok(self.embed_one(query))
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn l2_normalize(vec: &mut [f32]) {
    let norm_sq: f32 = vec.iter().map(|x| x * x).sum();
    if norm_sq > 1e-12 {
        let inv = norm_sq.sqrt().recip();
        for x in vec.iter_mut() {
            *x *= inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_embedder_deterministic_and_normalized() {
        let emb = HashEmbedder::new(128);
        let a = emb.embed_query("avoid obstacles with lidar").unwrap();
        let b = emb.embed_documents(&["avoid obstacles with lidar"]).unwrap();
        assert_eq!(a, b);
        let norm: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
    }
}
