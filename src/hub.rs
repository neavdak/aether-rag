use anyhow::{Context, Result, bail};
use hf_hub::{Cache, api::sync::Api};
use std::path::PathBuf;

/// Resolve a file from a Hugging Face repository.
///
/// Checks the local HF cache first. Only downloads from the Hugging Face Hub
/// when `offline` is `false`.
pub fn resolve_hf_file(repo: &str, file: &str, offline: bool) -> Result<PathBuf> {
    let cache = Cache::from_env();
    let cache_repo = cache.model(repo.to_string());
    if let Some(path) = cache_repo.get(file) {
        return Ok(path);
    }

    if offline {
        bail!(
            "Model file '{file}' for repo '{repo}' not found in local cache ({}). \
             Run `aether-rag download` first or pass `--allow-download` during indexing.",
            cache.path().display()
        );
    }

    tracing::info!("Downloading {repo}/{file} from Hugging Face Hub...");
    let api = Api::new().context("Failed to initialize Hugging Face API client")?;
    let path = api
        .model(repo.to_string())
        .get(file)
        .with_context(|| format!("Failed to download '{file}' from repo '{repo}'"))?;
    Ok(path)
}
