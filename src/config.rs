use anyhow::{Context, Result, bail};
use candle_core::Device;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const DEFAULT_QUERY_PREFIX: &str = "Represent this sentence for searching relevant passages: ";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub store_dir: PathBuf,
    pub device: String,
    pub chunk: ChunkConfig,
    pub embedder: EmbedderConfig,
    pub retrieval: RetrievalConfig,
    pub llm: LlmConfig,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            store_dir: PathBuf::from("./rag_store"),
            device: "auto".to_string(),
            chunk: ChunkConfig::default(),
            embedder: EmbedderConfig::default(),
            retrieval: RetrievalConfig::default(),
            llm: LlmConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ChunkConfig {
    pub max_tokens: usize,
    pub overlap_tokens: usize,
    pub extensions: Vec<String>,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            max_tokens: 384,
            overlap_tokens: 64,
            extensions: vec![
                "md".to_string(),
                "markdown".to_string(),
                "txt".to_string(),
                "pdf".to_string(),
                "rs".to_string(),
                "py".to_string(),
            ],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EmbedderConfig {
    /// "bert" or "hash"
    pub kind: String,
    pub repo: String,
    pub local_dir: Option<PathBuf>,
    /// "cls" or "mean"
    pub pooling: String,
    pub query_prefix: String,
    pub batch_size: usize,
    pub max_seq_len: usize,
    pub hash_dim: usize,
}

impl Default for EmbedderConfig {
    fn default() -> Self {
        Self {
            kind: "bert".to_string(),
            repo: "BAAI/bge-small-en-v1.5".to_string(),
            local_dir: None,
            pooling: "cls".to_string(),
            query_prefix: DEFAULT_QUERY_PREFIX.to_string(),
            batch_size: 32,
            max_seq_len: 512,
            hash_dim: 384,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RetrievalConfig {
    pub candidate_k: usize,
    pub top_n: usize,
    pub rrf_k: f32,
    pub bm25_weight: f32,
    pub dense_weight: f32,
}

impl Default for RetrievalConfig {
    fn default() -> Self {
        Self {
            candidate_k: 50,
            top_n: 5,
            rrf_k: 60.0,
            bm25_weight: 1.0,
            dense_weight: 1.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LlmConfig {
    /// "candle", "http", or "none"
    pub backend: String,
    pub gguf_repo: String,
    pub gguf_file: String,
    pub gguf_path: Option<PathBuf>,
    pub tokenizer_repo: String,
    pub tokenizer_path: Option<PathBuf>,
    pub http_base_url: String,
    pub http_model: String,
    pub max_context_tokens: usize,
    pub max_new_tokens: usize,
    pub temperature: f64,
    pub top_p: f64,
    pub repeat_penalty: f32,
    pub seed: u64,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            backend: "candle".to_string(),
            gguf_repo: "Qwen/Qwen2.5-1.5B-Instruct-GGUF".to_string(),
            gguf_file: "qwen2.5-1.5b-instruct-q4_k_m.gguf".to_string(),
            gguf_path: None,
            tokenizer_repo: "Qwen/Qwen2.5-1.5B-Instruct".to_string(),
            tokenizer_path: None,
            http_base_url: "http://localhost:11434/v1".to_string(),
            http_model: "qwen2.5:1.5b".to_string(),
            max_context_tokens: 4096,
            max_new_tokens: 512,
            temperature: 0.2,
            top_p: 0.9,
            repeat_penalty: 1.1,
            seed: 42,
        }
    }
}

impl Config {
    /// Load configuration from an explicit path, or `./aether.toml` if present,
    /// falling back to defaults.
    pub fn load(path: Option<&Path>) -> Result<Self> {
        match path {
            Some(p) => {
                let raw = std::fs::read_to_string(p)
                    .with_context(|| format!("Failed to read config file {}", p.display()))?;
                toml::from_str(&raw)
                    .with_context(|| format!("Failed to parse TOML config {}", p.display()))
            }
            None => {
                let default_path = Path::new("aether.toml");
                if default_path.exists() {
                    let raw = std::fs::read_to_string(default_path)
                        .context("Failed to read ./aether.toml")?;
                    toml::from_str(&raw).context("Failed to parse ./aether.toml")
                } else {
                    Ok(Self::default())
                }
            }
        }
    }
}

/// Select a Candle compute device (`auto`, `cpu`, `metal`, `cuda`).
pub fn select_device(spec: &str) -> Result<Device> {
    match spec.to_ascii_lowercase().as_str() {
        "auto" => {
            if let Ok(dev) = Device::cuda_if_available(0)
                && dev.is_cuda()
            {
                return Ok(dev);
            }
            if let Ok(dev) = Device::new_metal(0) {
                return Ok(dev);
            }
            Ok(Device::Cpu)
        }
        "cpu" => Ok(Device::Cpu),
        "metal" => Device::new_metal(0).context("Metal device requested but unavailable"),
        "cuda" => {
            let dev = Device::cuda_if_available(0).context("CUDA device initialization failed")?;
            if !dev.is_cuda() {
                bail!("CUDA device requested, but binary was built without CUDA or no GPU is available");
            }
            Ok(dev)
        }
        other => bail!("Unknown device '{other}' (expected auto, cpu, metal, or cuda)"),
    }
}
