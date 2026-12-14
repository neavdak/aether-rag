use crate::ingest::{Chunk, DocKind};
use anyhow::{Context, Result, bail};
use memmap2::{Mmap, MmapOptions};
use rkyv::{Archive, Deserialize as RkyvDeserialize, Serialize as RkyvSerialize, rancor};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::time::Instant;
use tantivy::collector::TopDocs;
use tantivy::query::QueryParser;
use tantivy::schema::{FAST, Field, INDEXED, STORED, Schema, TEXT, Value};
use tantivy::{Index, IndexReader, IndexWriter, TantivyDocument};

pub const STORE_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub model_id: String,
    pub dim: usize,
    pub pooling: String,
    pub max_tokens: usize,
    pub overlap_tokens: usize,
    pub source_root: String,
    pub num_chunks: usize,
    pub num_files: usize,
    pub created_unix: u64,
    pub aether_version: String,
}

#[derive(Archive, RkyvSerialize, RkyvDeserialize, Debug, Clone)]
pub struct ChunkRecord {
    pub id: u32,
    pub path: String,
    pub heading: String,
    pub start_line: u32,
    pub end_line: u32,
    pub kind: u8,
    pub text: String,
}

#[derive(Archive, RkyvSerialize, RkyvDeserialize, Debug)]
pub struct VectorIndex {
    pub version: u32,
    pub dim: u32,
    pub model_id: String,
    pub chunks: Vec<ChunkRecord>,
    pub embeddings: Vec<f32>,
}

/// Borrowed view over a zero-copy archived chunk.
#[derive(Debug, Clone, Copy)]
pub struct ChunkView<'a> {
    pub id: u32,
    pub path: &'a str,
    pub heading: &'a str,
    pub start_line: u32,
    pub end_line: u32,
    pub kind: DocKind,
    pub text: &'a str,
}

#[derive(Clone, Copy)]
struct TantivyFields {
    chunk_id: Field,
    text: Field,
    heading: Field,
    path: Field,
}

fn build_tantivy_schema() -> (Schema, TantivyFields) {
    let mut builder = Schema::builder();
    let chunk_id = builder.add_u64_field("chunk_id", INDEXED | STORED | FAST);
    let text = builder.add_text_field("text", TEXT);
    let heading = builder.add_text_field("heading", TEXT);
    let path = builder.add_text_field("path", TEXT);
    let schema = builder.build();
    (
        schema,
        TantivyFields {
            chunk_id,
            text,
            heading,
            path,
        },
    )
}

/// Persist chunks, embeddings, Tantivy BM25 index, and manifest to `out_dir`.
pub fn build_store(
    out_dir: &Path,
    chunks: &[Chunk],
    embeddings: Vec<f32>,
    dim: usize,
    manifest: &Manifest,
) -> Result<()> {
    if embeddings.len() != chunks.len() * dim {
        bail!(
            "Embedding length mismatch: expected {} ({} * {}), got {}",
            chunks.len() * dim,
            chunks.len(),
            dim,
            embeddings.len()
        );
    }

    std::fs::create_dir_all(out_dir)
        .with_context(|| format!("Failed to create store dir {}", out_dir.display()))?;

    let tantivy_dir = out_dir.join("tantivy");
    if tantivy_dir.exists() {
        std::fs::remove_dir_all(&tantivy_dir)
            .with_context(|| format!("Failed to clean {}", tantivy_dir.display()))?;
    }
    std::fs::create_dir_all(&tantivy_dir)?;

    let (schema, fields) = build_tantivy_schema();
    let index = Index::create_in_dir(&tantivy_dir, schema)?;
    let mut writer: IndexWriter = index.writer(100_000_000)?;

    let mut records = Vec::with_capacity(chunks.len());
    for (idx, chunk) in chunks.iter().enumerate() {
        let id = idx as u32;
        let mut doc = TantivyDocument::new();
        doc.add_u64(fields.chunk_id, id as u64);
        doc.add_text(fields.text, &chunk.text);
        doc.add_text(fields.heading, &chunk.heading);
        doc.add_text(fields.path, &chunk.path);
        writer.add_document(doc)?;

        records.push(ChunkRecord {
            id,
            path: chunk.path.clone(),
            heading: chunk.heading.clone(),
            start_line: chunk.start_line,
            end_line: chunk.end_line,
            kind: chunk.kind as u8,
            text: chunk.text.clone(),
        });
    }
    writer.commit()?;

    let vector_index = VectorIndex {
        version: STORE_VERSION,
        dim: dim as u32,
        model_id: manifest.model_id.clone(),
        chunks: records,
        embeddings,
    };

    let bytes = rkyv::to_bytes::<rancor::Error>(&vector_index)
        .map_err(|e| anyhow::anyhow!("rkyv serialization failed: {e}"))?;

    let tmp_path = out_dir.join("vectors.rkyv.tmp");
    let final_path = out_dir.join("vectors.rkyv");
    {
        let mut file = File::create(&tmp_path)
            .with_context(|| format!("Failed to create {}", tmp_path.display()))?;
        file.write_all(&bytes)?;
        file.sync_all()?;
    }
    std::fs::rename(&tmp_path, &final_path)?;

    let manifest_json = serde_json::to_string_pretty(manifest)?;
    let manifest_path = out_dir.join("manifest.json");
    std::fs::write(&manifest_path, manifest_json)
        .with_context(|| format!("Failed to write {}", manifest_path.display()))?;

    Ok(())
}

/// Memory-mapped hybrid vector + Tantivy BM25 store.
pub struct Store {
    mmap: Mmap,
    index: Index,
    reader: IndexReader,
    fields: TantivyFields,
    pub manifest: Manifest,
    pub open_ms: f64,
}

impl Store {
    pub fn open(dir: &Path) -> Result<Self> {
        let t0 = Instant::now();

        let manifest_path = dir.join("manifest.json");
        let manifest_raw = std::fs::read_to_string(&manifest_path)
            .with_context(|| format!("Failed to read store manifest {}", manifest_path.display()))?;
        let manifest: Manifest = serde_json::from_str(&manifest_raw)
            .with_context(|| format!("Failed to parse {}", manifest_path.display()))?;

        let vectors_path = dir.join("vectors.rkyv");
        let file = File::open(&vectors_path)
            .with_context(|| format!("Failed to open {}", vectors_path.display()))?;
        // SAFETY: The store file is read-only during Store's lifetime and validated immediately below.
        let mmap = unsafe { MmapOptions::new().map(&file)? };

        // Validate the entire archived buffer once at open time so subsequent accesses
        // via `access_unchecked` are guaranteed memory-safe and bounds-checked.
        let archived = rkyv::access::<ArchivedVectorIndex, rancor::Error>(&mmap)
            .map_err(|e| anyhow::anyhow!("Corrupt vectors.rkyv archive: {e}"))?;
        if archived.version.to_native() != STORE_VERSION {
            bail!(
                "Unsupported store version {} (expected {STORE_VERSION})",
                archived.version.to_native()
            );
        }

        let tantivy_dir = dir.join("tantivy");
        let index = Index::open_in_dir(&tantivy_dir)
            .with_context(|| format!("Failed to open Tantivy index {}", tantivy_dir.display()))?;
        let schema = index.schema();
        let fields = TantivyFields {
            chunk_id: schema.get_field("chunk_id")?,
            text: schema.get_field("text")?,
            heading: schema.get_field("heading")?,
            path: schema.get_field("path")?,
        };
        let reader = index.reader()?;
        let open_ms = t0.elapsed().as_secs_f64() * 1000.0;

        Ok(Self {
            mmap,
            index,
            reader,
            fields,
            manifest,
            open_ms,
        })
    }

    #[inline]
    fn archived(&self) -> &ArchivedVectorIndex {
        // SAFETY: `self.mmap` was validated once with `rkyv::access` in `Store::open`
        // and the backing mapping is immutable.
        unsafe { rkyv::access_unchecked::<ArchivedVectorIndex>(&self.mmap) }
    }

    pub fn dim(&self) -> usize {
        self.archived().dim.to_native() as usize
    }

    pub fn num_chunks(&self) -> usize {
        self.archived().chunks.len()
    }

    pub fn chunk(&self, id: u32) -> ChunkView<'_> {
        let rec = &self.archived().chunks[id as usize];
        ChunkView {
            id: rec.id.to_native(),
            path: rec.path.as_str(),
            heading: rec.heading.as_str(),
            start_line: rec.start_line.to_native(),
            end_line: rec.end_line.to_native(),
            kind: DocKind::from_u8(rec.kind),
            text: rec.text.as_str(),
        }
    }

    /// Zero-copy slice of row-major L2-normalized embeddings on little-endian targets.
    pub fn embeddings(&self) -> Cow<'_, [f32]> {
        let raw = self.archived().embeddings.as_slice();
        #[cfg(target_endian = "little")]
        {
            const _: () = assert!(
                std::mem::size_of::<rkyv::rend::f32_le>() == std::mem::size_of::<f32>()
            );
            const _: () = assert!(
                std::mem::align_of::<rkyv::rend::f32_le>() == std::mem::align_of::<f32>()
            );
            // SAFETY: On little-endian targets, `f32_le` has identical size, alignment, and bit
            // representation to `f32`, and `raw` is properly aligned from rkyv validation.
            let slice = unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const f32, raw.len()) };
            Cow::Borrowed(slice)
        }
        #[cfg(target_endian = "big")]
        {
            Cow::Owned(raw.iter().map(|v| v.to_native()).collect())
        }
    }

    /// Run a BM25 keyword search over `text`, `heading`, and `path`.
    pub fn bm25_search(&self, query: &str, k: usize) -> Result<Vec<(u32, f32)>> {
        if k == 0 || query.trim().is_empty() {
            return Ok(Vec::new());
        }
        let searcher = self.reader.searcher();
        let parser = QueryParser::for_index(
            &self.index,
            vec![self.fields.text, self.fields.heading, self.fields.path],
        );
        let (parsed, _errs) = parser.parse_query_lenient(query);
        let top_docs = searcher.search(&parsed, &TopDocs::with_limit(k))?;

        let mut results = Vec::with_capacity(top_docs.len());
        for (score, doc_addr) in top_docs {
            let doc: TantivyDocument = searcher.doc(doc_addr)?;
            if let Some(val) = doc.get_first(self.fields.chunk_id).and_then(|v| v.as_u64()) {
                results.push((val as u32, score));
            }
        }
        Ok(results)
    }
}
