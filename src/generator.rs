use crate::config::LlmConfig;
use crate::hub::resolve_hf_file;
use crate::ingest::TokenCount;
use crate::retriever::Hit;
use crate::store::Store;
use anyhow::{Context, Result, bail};
use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};
use candle_transformers::generation::LogitsProcessor;
use candle_transformers::models::{quantized_llama, quantized_qwen2, quantized_qwen3};
use candle_transformers::utils::apply_repeat_penalty;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::time::{Duration, Instant};
use tokenizers::Tokenizer;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct GenParams {
    pub max_new_tokens: usize,
    pub temperature: f64,
    pub top_p: f64,
    pub repeat_penalty: f32,
    pub seed: u64,
}

impl From<&LlmConfig> for GenParams {
    fn from(cfg: &LlmConfig) -> Self {
        Self {
            max_new_tokens: cfg.max_new_tokens,
            temperature: cfg.temperature,
            top_p: cfg.top_p,
            repeat_penalty: cfg.repeat_penalty,
            seed: cfg.seed,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct GenStats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub prompt_eval_ms: f64,
    pub gen_ms: f64,
    pub tokens_per_sec: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SourceRef {
    pub label: String,
    pub path: String,
    pub start_line: u32,
    pub end_line: u32,
    pub heading: String,
    pub score: f32,
}

/// Streaming LLM generation backend.
pub trait Generator: Send {
    fn generate(
        &mut self,
        messages: &[ChatMessage],
        params: &GenParams,
        on_token: &mut dyn FnMut(&str) -> Result<bool>,
    ) -> Result<GenStats>;

    fn name(&self) -> String;
}

const SYSTEM_PROMPT: &str = "\
You are AetherRAG, an offline technical assistant. Answer ONLY using the provided context snippets. \
If the provided context does not contain enough information to answer the question, reply: \
\"I don't know based on the provided documents.\" \
Cite every factual claim inline using `[path:start_line-end_line]`. Be concise and accurate.";

/// Assemble system prompt, conversation history, grounded context blocks, and user question
/// while respecting the context token budget.
pub fn build_messages(
    question: &str,
    hits: &[Hit],
    store: &Store,
    history: &[ChatMessage],
    max_ctx_tokens: usize,
    max_new_tokens: usize,
    counter: &dyn TokenCount,
) -> (Vec<ChatMessage>, Vec<SourceRef>) {
    let budget = max_ctx_tokens
        .saturating_sub(max_new_tokens)
        .saturating_sub(256);

    let mut used = counter.count(SYSTEM_PROMPT) + counter.count(question) + 16;

    // Fit recent history turns while leaving space for context.
    let mut kept_history: Vec<ChatMessage> = Vec::new();
    for msg in history.iter().rev() {
        if msg.role == "system" {
            continue;
        }
        let cost = counter.count(&msg.content) + 8;
        if used + cost > budget / 2 && !kept_history.is_empty() {
            break;
        }
        if used + cost <= budget {
            used += cost;
            kept_history.push(msg.clone());
        }
    }
    kept_history.reverse();

    let mut context_blocks = Vec::new();
    let mut sources = Vec::new();

    for (idx, hit) in hits.iter().enumerate() {
        let view = store.chunk(hit.id);
        let label = format!("S{}", idx + 1);
        let header = if view.heading.is_empty() {
            format!("[{label}] {}:{}-{}", view.path, view.start_line, view.end_line)
        } else {
            format!(
                "[{label}] {}:{}-{} — {}",
                view.path, view.start_line, view.end_line, view.heading
            )
        };
        let block = format!("{header}\n{}", view.text);
        let block_tokens = counter.count(&block) + 4;
        if !context_blocks.is_empty() && used + block_tokens > budget {
            break;
        }
        used += block_tokens;
        context_blocks.push(block);
        sources.push(SourceRef {
            label,
            path: view.path.to_string(),
            start_line: view.start_line,
            end_line: view.end_line,
            heading: view.heading.to_string(),
            score: hit.score,
        });
    }

    let user_content = if context_blocks.is_empty() {
        format!("Context:\n(No matching documents found.)\n\nQuestion: {question}")
    } else {
        format!(
            "Context:\n{}\n\nQuestion: {question}",
            context_blocks.join("\n\n---\n\n")
        )
    };

    let mut messages = Vec::with_capacity(2 + kept_history.len());
    messages.push(ChatMessage {
        role: "system".to_string(),
        content: SYSTEM_PROMPT.to_string(),
    });
    messages.extend(kept_history);
    messages.push(ChatMessage {
        role: "user".to_string(),
        content: user_content,
    });

    (messages, sources)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GgufArch {
    Qwen2,
    Qwen3,
    Llama,
}

enum GgufModel {
    Qwen2(quantized_qwen2::ModelWeights),
    Qwen3(quantized_qwen3::ModelWeights),
    Llama(quantized_llama::ModelWeights),
}

impl GgufModel {
    fn reset_kv_cache(&mut self) {
        if let Self::Qwen3(m) = self {
            m.clear_kv_cache();
        }
        // `quantized_qwen2` and `quantized_llama` reset their KV caches automatically
        // whenever `forward(..., 0)` is called with `index_pos == 0`.
    }

    fn forward(&mut self, input: &Tensor, index_pos: usize) -> candle_core::Result<Tensor> {
        match self {
            Self::Qwen2(m) => m.forward(input, index_pos),
            Self::Qwen3(m) => m.forward(input, index_pos),
            Self::Llama(m) => m.forward(input, index_pos),
        }
    }
}

/// In-process quantized GGUF generator backed by Candle.
pub struct CandleGguf {
    model: GgufModel,
    arch: GgufArch,
    tokenizer: Tokenizer,
    device: Device,
    eos_ids: Vec<u32>,
    model_name: String,
}

impl CandleGguf {
    pub fn load(cfg: &LlmConfig, device: &Device, offline: bool) -> Result<Self> {
        let gguf_path = match &cfg.gguf_path {
            Some(p) => p.clone(),
            None => resolve_hf_file(&cfg.gguf_repo, &cfg.gguf_file, offline)?,
        };
        let tok_path = match &cfg.tokenizer_path {
            Some(p) => p.clone(),
            None => resolve_hf_file(&cfg.tokenizer_repo, "tokenizer.json", offline)?,
        };

        let mut file = File::open(&gguf_path)
            .with_context(|| format!("Failed to open GGUF file {}", gguf_path.display()))?;
        let ct = gguf_file::Content::read(&mut file)
            .with_context(|| format!("Failed to parse GGUF header {}", gguf_path.display()))?;

        let arch_str = ct
            .metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_else(|| "llama".to_string());

        let (arch, model) = match arch_str.as_str() {
            "qwen2" => (
                GgufArch::Qwen2,
                GgufModel::Qwen2(quantized_qwen2::ModelWeights::from_gguf(
                    ct, &mut file, device,
                )?),
            ),
            "qwen3" => (
                GgufArch::Qwen3,
                GgufModel::Qwen3(quantized_qwen3::ModelWeights::from_gguf(
                    ct, &mut file, device,
                )?),
            ),
            "llama" => (
                GgufArch::Llama,
                GgufModel::Llama(quantized_llama::ModelWeights::from_gguf(
                    ct, &mut file, device,
                )?),
            ),
            other => bail!(
                "Unsupported GGUF architecture '{other}'. Supported architectures: qwen2, qwen3, llama."
            ),
        };

        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("Failed to load LLM tokenizer {}: {e}", tok_path.display()))?;

        let eos_candidates = ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>"];
        let eos_ids: Vec<u32> = eos_candidates
            .iter()
            .filter_map(|tok| tokenizer.token_to_id(tok))
            .collect();

        tracing::debug!("Loaded GGUF arch='{arch_str}', eos_ids={eos_ids:?}");

        let model_name = gguf_path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| cfg.gguf_file.clone());

        Ok(Self {
            model,
            arch,
            tokenizer,
            device: device.clone(),
            eos_ids,
            model_name,
        })
    }

    fn format_prompt(&self, messages: &[ChatMessage]) -> String {
        let mut out = String::new();
        match self.arch {
            GgufArch::Qwen2 | GgufArch::Qwen3 => {
                for m in messages {
                    out.push_str("<|im_start|>");
                    out.push_str(&m.role);
                    out.push('\n');
                    out.push_str(&m.content);
                    out.push_str("<|im_end|>\n");
                }
                out.push_str("<|im_start|>assistant\n");
                if self.arch == GgufArch::Qwen3 {
                    // Disable verbose thinking block on Qwen3 models by prefilling an empty think tag.
                    out.push_str("<think>\n\n</think>\n\n");
                }
            }
            GgufArch::Llama => {
                out.push_str("<|begin_of_text|>");
                for m in messages {
                    out.push_str("<|start_header_id|>");
                    out.push_str(&m.role);
                    out.push_str("<|end_header_id|>\n\n");
                    out.push_str(&m.content);
                    out.push_str("<|eot_id|>");
                }
                out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
        }
        out
    }
}

impl Generator for CandleGguf {
    fn name(&self) -> String {
        format!("candle:{}", self.model_name)
    }

    fn generate(
        &mut self,
        messages: &[ChatMessage],
        params: &GenParams,
        on_token: &mut dyn FnMut(&str) -> Result<bool>,
    ) -> Result<GenStats> {
        let prompt = self.format_prompt(messages);
        let encoding = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|e| anyhow::anyhow!("LLM prompt tokenization failed: {e}"))?;
        let prompt_tokens = encoding.get_ids();
        tracing::debug!(
            "Prompt tokens len={}, head={:?}, tail={:?}",
            prompt_tokens.len(),
            &prompt_tokens[..prompt_tokens.len().min(12)],
            &prompt_tokens[prompt_tokens.len().saturating_sub(12)..]
        );
        if prompt_tokens.is_empty() {
            bail!("Formatted LLM prompt produced 0 tokens");
        }

        self.model.reset_kv_cache();

        let t_prompt = Instant::now();
        let input = Tensor::new(prompt_tokens, &self.device)?.unsqueeze(0)?;
        let mut logits = self.model.forward(&input, 0)?.squeeze(0)?;
        let prompt_eval_ms = t_prompt.elapsed().as_secs_f64() * 1000.0;

        let temp = if params.temperature <= 0.0 {
            None
        } else {
            Some(params.temperature)
        };
        let top_p = if params.top_p > 0.0 && params.top_p < 1.0 {
            Some(params.top_p)
        } else {
            None
        };
        let mut logits_processor = LogitsProcessor::new(params.seed, temp, top_p);

        let mut generated: Vec<u32> = Vec::with_capacity(params.max_new_tokens);
        let mut emitted_bytes = 0usize;
        let t_gen = Instant::now();

        for step in 0..params.max_new_tokens {
            let logits_for_sample = if (params.repeat_penalty - 1.0).abs() > 1e-4 && !generated.is_empty() {
                let start = generated.len().saturating_sub(64);
                apply_repeat_penalty(&logits, params.repeat_penalty, &generated[start..])?
            } else {
                logits.clone()
            };

            let next_token = logits_processor.sample(&logits_for_sample)?;
            if self.eos_ids.contains(&next_token) {
                break;
            }
            generated.push(next_token);

            let decoded = self
                .tokenizer
                .decode(&generated, true)
                .map_err(|e| anyhow::anyhow!("Token decode failed: {e}"))?;
            if !decoded.ends_with('\u{FFFD}') && decoded.len() > emitted_bytes {
                let delta = &decoded[emitted_bytes..];
                emitted_bytes = decoded.len();
                if !on_token(delta)? {
                    break;
                }
            }

            if step + 1 < params.max_new_tokens {
                let next_input = Tensor::new(&[next_token], &self.device)?.unsqueeze(0)?;
                logits = self
                    .model
                    .forward(&next_input, prompt_tokens.len() + step)?
                    .squeeze(0)?;
            }
        }

        // Flush any trailing valid UTF-8 characters.
        if !generated.is_empty() {
            let decoded = self
                .tokenizer
                .decode(&generated, true)
                .map_err(|e| anyhow::anyhow!("Final token decode failed: {e}"))?;
            if !decoded.ends_with('\u{FFFD}') && decoded.len() > emitted_bytes {
                let _ = on_token(&decoded[emitted_bytes..])?;
            }
        }

        let gen_ms = t_gen.elapsed().as_secs_f64() * 1000.0;
        let completion_tokens = generated.len();
        let tokens_per_sec = if gen_ms > 0.0 {
            (completion_tokens as f64) / (gen_ms / 1000.0)
        } else {
            0.0
        };

        Ok(GenStats {
            prompt_tokens: prompt_tokens.len(),
            completion_tokens,
            prompt_eval_ms,
            gen_ms,
            tokens_per_sec,
        })
    }
}

/// OpenAI-compatible streaming HTTP generator (e.g. Ollama, llama-server, LM Studio).
pub struct HttpOpenAi {
    client: reqwest::blocking::Client,
    base_url: String,
    model: String,
}

impl HttpOpenAi {
    pub fn new(base_url: &str, model: &str) -> Result<Self> {
        let client = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(180))
            .build()?;
        Ok(Self {
            client,
            base_url: base_url.trim_end_matches('/').to_string(),
            model: model.to_string(),
        })
    }
}

#[derive(Deserialize)]
struct StreamChunk {
    choices: Vec<StreamChoice>,
}

#[derive(Deserialize)]
struct StreamChoice {
    delta: StreamDelta,
}

#[derive(Deserialize)]
struct StreamDelta {
    content: Option<String>,
}

impl Generator for HttpOpenAi {
    fn name(&self) -> String {
        format!("http:{}", self.model)
    }

    fn generate(
        &mut self,
        messages: &[ChatMessage],
        params: &GenParams,
        on_token: &mut dyn FnMut(&str) -> Result<bool>,
    ) -> Result<GenStats> {
        let url = format!("{}/chat/completions", self.base_url);
        let body = serde_json::json!({
            "model": self.model,
            "messages": messages,
            "stream": true,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "max_tokens": params.max_new_tokens,
        });

        let t0 = Instant::now();
        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .with_context(|| format!("Failed to connect to local LLM endpoint {url}"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().unwrap_or_default();
            bail!("HTTP LLM error {status}: {text}");
        }

        let reader = BufReader::new(resp);
        let mut completion_tokens = 0usize;
        let mut first_token_ms = None;

        for line_res in reader.lines() {
            let line = line_res?;
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data == "[DONE]" {
                break;
            }
            if let Ok(chunk) = serde_json::from_str::<StreamChunk>(data) {
                for choice in chunk.choices {
                    if let Some(content) = choice.delta.content
                        && !content.is_empty()
                    {
                        if first_token_ms.is_none() {
                            first_token_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                        }
                        completion_tokens += 1;
                        if !on_token(&content)? {
                            let gen_ms = t0.elapsed().as_secs_f64() * 1000.0;
                            return Ok(GenStats {
                                prompt_tokens: 0,
                                completion_tokens,
                                prompt_eval_ms: first_token_ms.unwrap_or(gen_ms),
                                gen_ms,
                                tokens_per_sec: if gen_ms > 0.0 {
                                    completion_tokens as f64 / (gen_ms / 1000.0)
                                } else {
                                    0.0
                                },
                            });
                        }
                    }
                }
            }
        }

        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let prompt_eval_ms = first_token_ms.unwrap_or(total_ms);
        let gen_ms = (total_ms - prompt_eval_ms).max(1.0);
        Ok(GenStats {
            prompt_tokens: 0,
            completion_tokens,
            prompt_eval_ms,
            gen_ms,
            tokens_per_sec: completion_tokens as f64 / (gen_ms / 1000.0),
        })
    }
}

/// Construct the configured generator backend (`candle`, `http`, or `none`).
pub fn make_generator(
    cfg: &LlmConfig,
    device: &Device,
    offline: bool,
) -> Result<Option<Box<dyn Generator>>> {
    match cfg.backend.to_ascii_lowercase().as_str() {
        "none" => Ok(None),
        "candle" => {
            let g = CandleGguf::load(cfg, device, offline)?;
            Ok(Some(Box::new(g)))
        }
        "http" => {
            let g = HttpOpenAi::new(&cfg.http_base_url, &cfg.http_model)?;
            Ok(Some(Box::new(g)))
        }
        other => bail!("Unknown llm.backend '{other}' (expected candle, http, or none)"),
    }
}
