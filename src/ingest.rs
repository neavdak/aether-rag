use crate::config::ChunkConfig;
use anyhow::Result;
use ignore::WalkBuilder;
use rayon::prelude::*;
use regex::Regex;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

/// Abstraction for counting tokens during chunking.
pub trait TokenCount: Send + Sync {
    fn count(&self, text: &str) -> usize;
}

/// Simple whitespace token counter for tests and hash-embedder mode.
#[derive(Debug, Default, Clone, Copy)]
pub struct WhitespaceCounter;

impl TokenCount for WhitespaceCounter {
    fn count(&self, text: &str) -> usize {
        text.split_whitespace().count()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DocKind {
    Markdown = 0,
    Code = 1,
    Text = 2,
    Pdf = 3,
}

impl DocKind {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Markdown,
            1 => Self::Code,
            3 => Self::Pdf,
            _ => Self::Text,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Markdown => "markdown",
            Self::Code => "code",
            Self::Text => "text",
            Self::Pdf => "pdf",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk {
    pub path: String,
    pub heading: String,
    pub start_line: u32,
    pub end_line: u32,
    pub text: String,
    pub kind: DocKind,
}

/// Recursively collect matching files under `root`, respecting `.gitignore` and hidden files.
pub fn collect_files(root: &Path, extensions: &[String]) -> Result<Vec<PathBuf>> {
    let ext_set: HashSet<String> = extensions
        .iter()
        .map(|e| e.trim_start_matches('.').to_ascii_lowercase())
        .collect();

    if root.is_file() {
        return Ok(vec![root.to_path_buf()]);
    }

    let mut files = Vec::new();
    for entry in WalkBuilder::new(root).require_git(false).build() {
        match entry {
            Ok(dent) => {
                if !dent.file_type().is_some_and(|ft| ft.is_file()) {
                    continue;
                }
                let path = dent.path();
                if let Some(ext) = path.extension().and_then(|s| s.to_str())
                    && ext_set.contains(&ext.to_ascii_lowercase())
                {
                    files.push(path.to_path_buf());
                }
            }
            Err(err) => {
                tracing::warn!("Skipping unreadable directory entry: {err}");
            }
        }
    }
    files.sort();
    Ok(files)
}

/// Chunk all `files` in parallel using Rayon and return deterministic `(path, start_line)` order.
pub fn chunk_files(
    root: &Path,
    files: &[PathBuf],
    counter: &dyn TokenCount,
    cfg: &ChunkConfig,
) -> Vec<Chunk> {
    let mut chunks: Vec<Chunk> = files
        .par_iter()
        .flat_map(|file| chunk_single_file(root, file, counter, cfg))
        .collect();

    chunks.sort_by(|a, b| a.path.cmp(&b.path).then_with(|| a.start_line.cmp(&b.start_line)));
    chunks
}

fn rel_path_string(root: &Path, file: &Path) -> String {
    let rel = if root.is_file() {
        file.file_name().map(Path::new).unwrap_or(file)
    } else {
        file.strip_prefix(root).unwrap_or(file)
    };
    rel.to_string_lossy().replace('\\', "/")
}

fn chunk_single_file(
    root: &Path,
    file: &Path,
    counter: &dyn TokenCount,
    cfg: &ChunkConfig,
) -> Vec<Chunk> {
    let rel_path = rel_path_string(root, file);
    let ext = file
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if ext == "pdf" {
        return chunk_pdf_file(file, &rel_path, counter, cfg);
    }

    let raw = match std::fs::read(file) {
        Ok(b) => b,
        Err(err) => {
            tracing::warn!("Skipping unreadable file {}: {err}", file.display());
            return Vec::new();
        }
    };
    let text = match String::from_utf8(raw) {
        Ok(s) => s,
        Err(_) => {
            tracing::warn!("Skipping non-UTF-8 file {}", file.display());
            return Vec::new();
        }
    };

    match ext.as_str() {
        "md" | "markdown" => chunk_markdown(&rel_path, &text, counter, cfg),
        "rs" => chunk_code(&rel_path, &text, CodeLang::Rust, counter, cfg),
        "py" => chunk_code(&rel_path, &text, CodeLang::Python, counter, cfg),
        _ => chunk_plain_text(&rel_path, &text, DocKind::Text, counter, cfg),
    }
}

#[cfg(feature = "pdf")]
fn chunk_pdf_file(
    file: &Path,
    rel_path: &str,
    counter: &dyn TokenCount,
    cfg: &ChunkConfig,
) -> Vec<Chunk> {
    match pdf_extract::extract_text(file) {
        Ok(text) => chunk_plain_text(rel_path, &text, DocKind::Pdf, counter, cfg),
        Err(err) => {
            tracing::warn!("Skipping unreadable PDF {}: {err}", file.display());
            Vec::new()
        }
    }
}

#[cfg(not(feature = "pdf"))]
fn chunk_pdf_file(
    file: &Path,
    _rel_path: &str,
    _counter: &dyn TokenCount,
    _cfg: &ChunkConfig,
) -> Vec<Chunk> {
    tracing::warn!(
        "PDF support is disabled (built without `pdf` feature); skipping {}",
        file.display()
    );
    Vec::new()
}

/// A line-indexed logical unit (paragraph, fenced code block, table, or code item).
#[derive(Debug, Clone)]
struct Block<'a> {
    start_line: u32, // 1-based
    lines: Vec<&'a str>,
}

/// A single source line paired with its 1-based line number.
#[derive(Debug, Clone, Copy)]
struct NumberedLine<'a> {
    line_no: u32,
    text: &'a str,
}

fn split_lines_numbered(text: &str) -> Vec<NumberedLine<'_>> {
    text.lines()
        .enumerate()
        .map(|(idx, line)| NumberedLine {
            line_no: (idx + 1) as u32,
            text: line,
        })
        .collect()
}

fn chunk_plain_text(
    rel_path: &str,
    text: &str,
    kind: DocKind,
    counter: &dyn TokenCount,
    cfg: &ChunkConfig,
) -> Vec<Chunk> {
    let lines = split_lines_numbered(text);
    let blocks = split_paragraph_blocks(&lines);
    pack_blocks(rel_path, "", kind, &blocks, counter, cfg)
}

fn parse_fence_open(trimmed: &str) -> Option<(char, usize)> {
    let first = trimmed.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let count = trimmed.chars().take_while(|&c| c == first).count();
    if count >= 3 {
        Some((first, count))
    } else {
        None
    }
}

fn is_fence_close(trimmed: &str, ch: char, min_len: usize) -> bool {
    let count = trimmed.chars().take_while(|&c| c == ch).count();
    count >= min_len && trimmed[count..].trim().is_empty()
}

fn parse_markdown_heading(line: &str) -> Option<(usize, String)> {
    let trimmed = line.trim_start();
    let level = trimmed.chars().take_while(|&c| c == '#').count();
    if (1..=6).contains(&level) {
        let rest = &trimmed[level..];
        if rest.starts_with(' ') || rest.starts_with('\t') {
            let title = rest.trim().trim_end_matches('#').trim();
            if !title.is_empty() {
                return Some((level, title.to_string()));
            }
        }
    }
    None
}

fn chunk_markdown(
    rel_path: &str,
    text: &str,
    counter: &dyn TokenCount,
    cfg: &ChunkConfig,
) -> Vec<Chunk> {
    let lines = split_lines_numbered(text);
    let mut sections: Vec<(String, Vec<Block<'_>>)> = Vec::new();
    let mut heading_stack: Vec<(usize, String)> = Vec::new();
    let mut current_heading = String::new();
    let mut current_lines: Vec<NumberedLine<'_>> = Vec::new();
    let mut fence: Option<(char, usize)> = None;

    for &nl in &lines {
        let trimmed = nl.text.trim_start();
        if let Some((f_ch, f_len)) = fence {
            current_lines.push(nl);
            if is_fence_close(trimmed, f_ch, f_len) {
                fence = None;
            }
            continue;
        }

        if let Some(f) = parse_fence_open(trimmed) {
            fence = Some(f);
            current_lines.push(nl);
            continue;
        }

        if let Some((level, title)) = parse_markdown_heading(nl.text) {
            if !current_lines.is_empty() {
                let blocks = split_markdown_blocks(&current_lines);
                if !is_heading_only_section(&blocks) {
                    sections.push((current_heading.clone(), blocks));
                }
                current_lines.clear();
            }
            while let Some((top_lvl, _)) = heading_stack.last() {
                if *top_lvl >= level {
                    heading_stack.pop();
                } else {
                    break;
                }
            }
            heading_stack.push((level, title));
            current_heading = heading_stack
                .iter()
                .map(|(_, t)| t.as_str())
                .collect::<Vec<_>>()
                .join(" > ");
            current_lines.push(nl);
        } else {
            current_lines.push(nl);
        }
    }

    if !current_lines.is_empty() {
        let blocks = split_markdown_blocks(&current_lines);
        if !is_heading_only_section(&blocks) {
            sections.push((current_heading, blocks));
        }
    }

    let mut out = Vec::new();
    for (heading, blocks) in sections {
        out.extend(pack_blocks(
            rel_path,
            &heading,
            DocKind::Markdown,
            &blocks,
            counter,
            cfg,
        ));
    }
    out
}

fn is_heading_only_section(blocks: &[Block<'_>]) -> bool {
    if blocks.is_empty() {
        return true;
    }
    blocks.len() == 1
        && blocks[0].lines.len() == 1
        && parse_markdown_heading(blocks[0].lines[0]).is_some()
}

fn split_markdown_blocks<'a>(lines: &[NumberedLine<'a>]) -> Vec<Block<'a>> {
    let mut blocks = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        if lines[i].text.trim().is_empty() {
            i += 1;
            continue;
        }
        let trimmed = lines[i].text.trim_start();

        // Fenced code block as a single atomic block.
        if let Some((f_ch, f_len)) = parse_fence_open(trimmed) {
            let start_line = lines[i].line_no;
            let mut block_lines = vec![lines[i].text];
            i += 1;
            while i < lines.len() {
                block_lines.push(lines[i].text);
                let t = lines[i].text.trim_start();
                i += 1;
                if is_fence_close(t, f_ch, f_len) {
                    break;
                }
            }
            blocks.push(Block {
                start_line,
                lines: block_lines,
            });
            continue;
        }

        // Contiguous Markdown table lines.
        if trimmed.starts_with('|') {
            let start_line = lines[i].line_no;
            let mut block_lines = Vec::new();
            while i < lines.len() && lines[i].text.trim_start().starts_with('|') {
                block_lines.push(lines[i].text);
                i += 1;
            }
            blocks.push(Block {
                start_line,
                lines: block_lines,
            });
            continue;
        }

        // Regular paragraph until blank line, fence, or table.
        let start_line = lines[i].line_no;
        let mut block_lines = Vec::new();
        while i < lines.len() {
            let t = lines[i].text.trim_start();
            if lines[i].text.trim().is_empty()
                || parse_fence_open(t).is_some()
                || t.starts_with('|')
            {
                break;
            }
            block_lines.push(lines[i].text);
            i += 1;
        }
        blocks.push(Block {
            start_line,
            lines: block_lines,
        });
    }
    blocks
}

fn split_paragraph_blocks<'a>(lines: &[NumberedLine<'a>]) -> Vec<Block<'a>> {
    let mut blocks = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        if lines[i].text.trim().is_empty() {
            i += 1;
            continue;
        }
        let start_line = lines[i].line_no;
        let mut block_lines = Vec::new();
        while i < lines.len() && !lines[i].text.trim().is_empty() {
            block_lines.push(lines[i].text);
            i += 1;
        }
        blocks.push(Block {
            start_line,
            lines: block_lines,
        });
    }
    blocks
}

#[derive(Clone, Copy)]
enum CodeLang {
    Rust,
    Python,
}

static RUST_ITEM_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(pub(\([^)]*\))?\s+)?(async\s+)?(unsafe\s+)?(fn|struct|enum|trait|impl|mod|const|static|type|macro_rules!)\b").unwrap()
});
static PY_ITEM_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(async\s+)?def\s+|^class\s+").unwrap());

fn is_code_boundary(line: &str, lang: CodeLang) -> bool {
    // Column-0 top-level definitions only (no leading whitespace).
    if line.starts_with(' ') || line.starts_with('\t') {
        return false;
    }
    match lang {
        CodeLang::Rust => RUST_ITEM_RE.is_match(line),
        CodeLang::Python => PY_ITEM_RE.is_match(line),
    }
}

fn is_attached_trivia(line: &str, lang: CodeLang) -> bool {
    let t = line.trim_start();
    match lang {
        CodeLang::Rust => t.starts_with("#[") || t.starts_with("///") || t.starts_with("//!"),
        CodeLang::Python => t.starts_with('@') || t.starts_with('#'),
    }
}

fn chunk_code(
    rel_path: &str,
    text: &str,
    lang: CodeLang,
    counter: &dyn TokenCount,
    cfg: &ChunkConfig,
) -> Vec<Chunk> {
    let lines = split_lines_numbered(text);
    if lines.is_empty() {
        return Vec::new();
    }

    // Find boundary indices, pulling preceding contiguous trivia lines into each item.
    let mut boundaries: Vec<(usize, String)> = Vec::new();
    for (idx, nl) in lines.iter().enumerate() {
        if is_code_boundary(nl.text, lang) {
            let mut start = idx;
            while start > 0 && is_attached_trivia(lines[start - 1].text, lang) {
                // Ensure we don't cross an earlier item's boundary.
                if boundaries.last().is_some_and(|(b, _)| start - 1 <= *b) {
                    break;
                }
                start -= 1;
            }
            let heading = nl.text.trim().trim_end_matches('{').trim().to_string();
            boundaries.push((start, heading));
        }
    }

    if boundaries.is_empty() {
        return chunk_plain_text(rel_path, text, DocKind::Code, counter, cfg);
    }

    let mut sections: Vec<(String, Vec<Block<'_>>)> = Vec::new();
    if boundaries[0].0 > 0 {
        let preamble = &lines[..boundaries[0].0];
        let blocks = split_paragraph_blocks(preamble);
        if !blocks.is_empty() {
            sections.push(("module preamble".to_string(), blocks));
        }
    }

    for w in 0..boundaries.len() {
        let start = boundaries[w].0;
        let end = if w + 1 < boundaries.len() {
            boundaries[w + 1].0
        } else {
            lines.len()
        };
        let slice = &lines[start..end];
        let trimmed_slice = trim_empty_edges(slice);
        if trimmed_slice.is_empty() {
            continue;
        }
        let block = Block {
            start_line: trimmed_slice[0].line_no,
            lines: trimmed_slice.iter().map(|l| l.text).collect(),
        };
        sections.push((boundaries[w].1.clone(), vec![block]));
    }

    let mut out = Vec::new();
    for (heading, blocks) in sections {
        out.extend(pack_blocks(
            rel_path,
            &heading,
            DocKind::Code,
            &blocks,
            counter,
            cfg,
        ));
    }
    out
}

fn trim_empty_edges<'a>(lines: &'a [NumberedLine<'a>]) -> &'a [NumberedLine<'a>] {
    let mut start = 0;
    while start < lines.len() && lines[start].text.trim().is_empty() {
        start += 1;
    }
    let mut end = lines.len();
    while end > start && lines[end - 1].text.trim().is_empty() {
        end -= 1;
    }
    &lines[start..end]
}

fn format_chunk_text(heading: &str, body_lines: &[&str]) -> String {
    let body = body_lines.join("\n");
    if heading.is_empty() {
        body
    } else {
        format!("{heading}\n{body}")
    }
}

fn pack_blocks(
    rel_path: &str,
    heading: &str,
    kind: DocKind,
    blocks: &[Block<'_>],
    counter: &dyn TokenCount,
    cfg: &ChunkConfig,
) -> Vec<Chunk> {
    let max_tokens = cfg.max_tokens.max(1);
    let overlap_tokens = cfg.overlap_tokens.min(max_tokens.saturating_sub(1));
    let heading_tokens = if heading.is_empty() {
        0
    } else {
        counter.count(heading)
    };
    let body_budget = max_tokens.saturating_sub(heading_tokens).max(1);

    // Flatten blocks into line-level entries if a single block exceeds body_budget,
    // keeping blocks intact whenever they fit.
    let mut units: Vec<Vec<NumberedLine<'_>>> = Vec::with_capacity(blocks.len());
    for block in blocks {
        let block_text = block.lines.join("\n");
        if counter.count(&block_text) <= body_budget {
            let nls = block
                .lines
                .iter()
                .enumerate()
                .map(|(i, &t)| NumberedLine {
                    line_no: block.start_line + i as u32,
                    text: t,
                })
                .collect();
            units.push(nls);
        } else {
            for (i, &line) in block.lines.iter().enumerate() {
                units.push(vec![NumberedLine {
                    line_no: block.start_line + i as u32,
                    text: line,
                }]);
            }
        }
    }

    let mut chunks = Vec::new();
    let mut current: Vec<NumberedLine<'_>> = Vec::new();
    let mut overlap_len: usize = 0;

    let flush_chunk = |current: &[NumberedLine<'_>], out: &mut Vec<Chunk>| {
        if current.is_empty() {
            return;
        }
        let body_lines: Vec<&str> = current.iter().map(|l| l.text).collect();
        let body_joined = body_lines.join("\n");
        if body_joined.trim().is_empty() {
            return;
        }
        let text = format_chunk_text(heading, &body_lines);
        out.push(Chunk {
            path: rel_path.to_string(),
            heading: heading.to_string(),
            start_line: current.first().unwrap().line_no,
            end_line: current.last().unwrap().line_no,
            text,
            kind,
        });
    };

    for unit in units {
        // Check if adding this whole unit fits within `max_tokens`.
        let mut candidate_lines: Vec<&str> = current.iter().map(|l| l.text).collect();
        candidate_lines.extend(unit.iter().map(|l| l.text));
        let candidate_text = format_chunk_text(heading, &candidate_lines);

        if counter.count(&candidate_text) <= max_tokens {
            current.extend(unit);
            continue;
        }

        // Current buffer doesn't have room for `unit`.
        // Only flush if `current` actually contains new lines beyond the carried overlap,
        // or if it's empty and `unit` itself is oversized.
        if current.len() > overlap_len {
            flush_chunk(&current, &mut chunks);
            current = trailing_overlap(&current, overlap_tokens, counter);
            overlap_len = current.len();
        } else if !current.is_empty() {
            // Overlap alone leaves no room for `unit`; drop overlap so we make progress.
            current.clear();
            overlap_len = 0;
        }

        // Try fitting `unit` with the overlap buffer.
        let mut retry_lines: Vec<&str> = current.iter().map(|l| l.text).collect();
        retry_lines.extend(unit.iter().map(|l| l.text));
        let retry_text = format_chunk_text(heading, &retry_lines);

        if counter.count(&retry_text) <= max_tokens {
            current.extend(unit);
            continue;
        }

        // Drop overlap and check `unit` alone.
        current.clear();
        overlap_len = 0;

        let unit_lines: Vec<&str> = unit.iter().map(|l| l.text).collect();
        let unit_text = format_chunk_text(heading, &unit_lines);
        if counter.count(&unit_text) <= max_tokens {
            current.extend(unit);
            continue;
        }

        // `unit` is a single oversized line: hard-split by characters via binary search.
        for nl in unit {
            for piece in split_long_line(nl.text, body_budget, counter) {
                if piece.trim().is_empty() {
                    continue;
                }
                let text = format_chunk_text(heading, &[piece]);
                chunks.push(Chunk {
                    path: rel_path.to_string(),
                    heading: heading.to_string(),
                    start_line: nl.line_no,
                    end_line: nl.line_no,
                    text,
                    kind,
                });
            }
        }
    }

    if current.len() > overlap_len || (overlap_len == 0 && !current.is_empty()) {
        flush_chunk(&current, &mut chunks);
    }

    chunks
}

fn trailing_overlap<'a>(
    lines: &[NumberedLine<'a>],
    overlap_tokens: usize,
    counter: &dyn TokenCount,
) -> Vec<NumberedLine<'a>> {
    if overlap_tokens == 0 || lines.is_empty() {
        return Vec::new();
    }
    let mut start = lines.len();
    for i in (0..lines.len()).rev() {
        let slice_text = lines[i..]
            .iter()
            .map(|l| l.text)
            .collect::<Vec<_>>()
            .join("\n");
        if counter.count(&slice_text) <= overlap_tokens {
            start = i;
        } else {
            break;
        }
    }
    lines[start..].to_vec()
}

fn split_long_line<'a>(line: &'a str, budget: usize, counter: &dyn TokenCount) -> Vec<&'a str> {
    let mut pieces = Vec::new();
    let mut start = 0;
    while start < line.len() {
        let rest = &line[start..];
        if counter.count(rest) <= budget {
            pieces.push(rest);
            break;
        }
        // Binary search on char boundary indices for the longest prefix within `budget`.
        let boundaries: Vec<usize> = rest.char_indices().map(|(i, _)| i).chain([rest.len()]).collect();
        let mut lo = 1usize;
        let mut hi = boundaries.len() - 1;
        let mut best = 1usize;
        while lo <= hi {
            let mid = (lo + hi) / 2;
            let slice = &rest[..boundaries[mid]];
            if counter.count(slice) <= budget {
                best = mid;
                lo = mid + 1;
            } else {
                if mid == 0 {
                    break;
                }
                hi = mid - 1;
            }
        }
        let end = boundaries[best].max(boundaries[1]);
        pieces.push(&rest[..end]);
        start += end;
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markdown_breadcrumbs_fence_and_lines() {
        let md = "\
# Drone Hardware
Intro paragraph here.

## Sensors
### RPLiDAR A1M8
Baud rate is 115200 over UART.

```rust
fn sample() {
    let baud = 115200;
    println!(\"{}\", baud);
}
```
";
        let cfg = ChunkConfig {
            max_tokens: 64,
            overlap_tokens: 8,
            extensions: vec!["md".into()],
        };
        let chunks = chunk_markdown("drone/sensors.md", md, &WhitespaceCounter, &cfg);
        assert!(chunks.len() >= 2);
        assert_eq!(chunks[0].heading, "Drone Hardware");
        assert_eq!(chunks[0].start_line, 1);

        let lidar = chunks
            .iter()
            .find(|c| c.text.contains("115200 over UART"))
            .expect("RPLiDAR chunk");
        assert_eq!(lidar.heading, "Drone Hardware > Sensors > RPLiDAR A1M8");
        assert!(lidar.text.contains("fn sample()"));
        assert!(lidar.start_line <= 6 && lidar.end_line >= 12);
    }

    #[test]
    fn overlap_is_carried_between_chunks() {
        let mut text = String::from("# Section\n");
        for i in 1..=20 {
            text.push_str(&format!("line_{i} alpha beta gamma delta\n\n"));
        }
        let cfg = ChunkConfig {
            max_tokens: 20,
            overlap_tokens: 6,
            extensions: vec!["md".into()],
        };
        let chunks = chunk_markdown("doc.md", &text, &WhitespaceCounter, &cfg);
        assert!(chunks.len() >= 3);
        let first_end_line = chunks[0].end_line;
        let second_start_line = chunks[1].start_line;
        assert!(
            second_start_line <= first_end_line,
            "expected overlap: first ended at {first_end_line}, second started at {second_start_line}"
        );
    }

    #[test]
    fn rust_code_boundaries_and_attributes() {
        let rs = "\
use std::io;

/// Avoid obstacles using lidar sectors.
#[inline]
pub fn avoid_obstacles(dist: f32) -> bool {
    dist < 1.5
}

pub struct Navigator {
    pub speed: f32,
}
";
        let cfg = ChunkConfig {
            max_tokens: 64,
            overlap_tokens: 8,
            extensions: vec!["rs".into()],
        };
        let chunks = chunk_code("src/avoid.rs", rs, CodeLang::Rust, &WhitespaceCounter, &cfg);
        let fn_chunk = chunks
            .iter()
            .find(|c| c.text.contains("avoid_obstacles"))
            .expect("fn chunk");
        assert!(fn_chunk.text.contains("Avoid obstacles"));
        assert!(fn_chunk.text.contains("#[inline]"));
        assert_eq!(fn_chunk.heading, "pub fn avoid_obstacles(dist: f32) -> bool");
        assert_eq!(fn_chunk.start_line, 3);
        assert_eq!(fn_chunk.end_line, 7);

        let struct_chunk = chunks
            .iter()
            .find(|c| c.text.contains("Navigator"))
            .expect("struct chunk");
        assert_eq!(struct_chunk.heading, "pub struct Navigator");
    }
}
