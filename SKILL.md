---
name: doc-to-markdown
description: "Convert any document to clean, structured Markdown and optionally run a full RAG pipeline (chunk → embed → vector store → query). Supports PDF, Word, PowerPoint, Excel, CSV, HTML, RTF, EPUB, OpenDocument, JSON, XML, plain text. Use whenever the user wants to extract content from documents, convert to markdown, chunk documents for AI, build a vector store, create embeddings, or set up retrieval-augmented generation. Triggers: 'convert to markdown', 'chunk this document', 'vectorize', 'RAG pipeline', 'embed this PDF', 'load into vector store', 'build a knowledge base'. Preferred over partial extraction methods."
---

# Universal Document → Markdown + RAG Pipeline

Two tools in one skill:
1. **doc_to_md.py** — Convert any document into clean, structured Markdown
2. **rag_pipeline.py** — Full RAG pipeline: Document → Chunks → Embeddings → Vector Store → Query

## Supported Formats

| Category | Extensions | Method |
|----------|-----------|--------|
| PDF | `.pdf` | PyMuPDF/pymupdf4llm (fast) or Docling (high-accuracy) |
| Word | `.docx`, `.doc` | mammoth + metadata extraction |
| Presentations | `.pptx`, `.ppt` | python-pptx with slide/notes/image extraction |
| Spreadsheets | `.xlsx`, `.xls`, `.csv`, `.tsv` | openpyxl / csv module → Markdown tables |
| OpenDocument | `.odt`, `.ods`, `.odp` | LibreOffice conversion → native handler |
| Web | `.html`, `.htm` | markdownify or regex fallback |
| Rich Text | `.rtf` | LibreOffice → docx → mammoth |
| eBooks | `.epub` | pandoc or ZIP/HTML fallback |
| Structured | `.json`, `.xml` | Pretty-print / pass-through |
| Plain Text | `.txt`, `.md` | Pass-through with frontmatter |

## What Gets Preserved

The converter preserves document structure and formatting:
- **Headings** — detected by font size / semantic tags, converted to `#` hierarchy
- **Tables** — full Markdown table syntax with alignment
- **Lists** — ordered and unordered, with nesting
- **Bold / Italic / Code** — inline formatting
- **Images** — extracted to `images/` folder, referenced with relative paths
- **Slide structure** — slide boundaries, titles, speaker notes (presentations)
- **Sheet structure** — per-sheet tables with row/column counts (spreadsheets)
- **Multi-column layouts** — correct reading order (PDFs)
- **Metadata** — author, title, page count, extraction timestamp (YAML frontmatter)

## Environment Setup

The skill installs dependencies automatically on first use. For manual setup:

```bash
# Core dependencies (covers PDF + DOCX + PPTX + XLSX)
pip install pymupdf pymupdf4llm mammoth python-pptx openpyxl markdownify --break-system-packages

# Optional: high-accuracy PDF table extraction
pip install docling docling-core --break-system-packages
```

LibreOffice is needed for legacy formats (`.doc`, `.ppt`, `.xls`, `.rtf`, `.odt`, `.ods`, `.odp`):
```bash
apt install -y libreoffice-core   # Linux
# or: brew install --cask libreoffice   # macOS
```

## Quick Start

```bash
# Convert any supported document
python <SKILL_DIR>/scripts/doc_to_md.py "/path/to/document.pdf"
python <SKILL_DIR>/scripts/doc_to_md.py "/path/to/report.docx"
python <SKILL_DIR>/scripts/doc_to_md.py "/path/to/slides.pptx" --slide-notes
python <SKILL_DIR>/scripts/doc_to_md.py "/path/to/data.xlsx" --all-sheets

# Output: document.md (same directory as input) + images/ folder if applicable
```

Replace `<SKILL_DIR>` with the actual skill installation path (e.g., `~/.claude/skills/doc-to-markdown` or wherever the skill is located). If running from Claude.ai, use the full path to the script.

## Standard Workflow

When a user provides a document and wants full content in context:

### Step 1: Install dependencies if needed
```bash
pip install pymupdf pymupdf4llm mammoth python-pptx openpyxl markdownify --break-system-packages -q
```

### Step 2: Convert the document
```bash
python <SKILL_DIR>/scripts/doc_to_md.py "/path/to/file.ext"
```

The script auto-detects the format from the file extension and selects the right converter.

### Step 3: Read the output
```bash
cat "/path/to/file.md"
```

The Markdown output includes YAML frontmatter with source metadata, making it easy to track provenance.

## Options Reference

```
Usage: doc_to_md.py <input_file> [output.md] [options]

General:
  --no-images          Skip image extraction
  --no-cache           Bypass cache for this run
  --no-progress        Disable progress indicators
  --output-dir DIR     Write output to specified directory

PDF-specific:
  --docling / --accurate   Use Docling AI for complex tables (~1s/page)
  --ocr                    Force OCR for scanned documents

Spreadsheet-specific:
  --sheet NAME         Convert only this sheet
  --all-sheets         Convert all sheets (default: active sheet only)

Presentation-specific:
  --slide-notes        Include speaker notes in output

Cache management:
  --clear-cache        Clear cache for this specific file
  --clear-all-cache    Clear entire cache directory
  --cache-stats        Show cache usage statistics
```

## Caching

Documents are **aggressively cached** using content-hash keys. The first extraction may take a moment (especially for large PDFs), but every subsequent request is instant.

- **Cache location**: `~/.cache/doc-to-markdown/<hash>/`
- **Invalidation**: Automatic when file content changes (hash-based)
- **Contents**: `metadata.json`, `full_output.md`, and `images/` directory

## When to Use Each Mode

| Scenario | Recommended approach |
|----------|---------------------|
| General document → markdown | Default (no flags needed) |
| PDF with complex/borderless tables | `--docling` |
| Scanned PDF (image-only pages) | `--ocr` |
| Large spreadsheet, specific sheet | `--sheet "Sheet Name"` |
| Full workbook context | `--all-sheets` |
| Presentation with context | `--slide-notes` |
| Quick re-extraction | Just run again (cache handles it) |
| File changed, need fresh extraction | `--clear-cache` then run |

## Output Format

Every converted document gets consistent YAML frontmatter:

```yaml
---
source: document.pdf
total_pages: 42
format: pdf
mode: pymupdf
images_extracted: 7
extracted_at: 2025-06-15T10:30:00
---
```

Followed by clean Markdown with preserved structure, tables, and image references.

## Image Handling

When images are extracted (default for PDF, DOCX, PPTX):
1. Saved to cache directory
2. Copied to `images/` next to the output `.md` file  
3. Referenced with relative paths: `![description](images/filename.png)`

When the extracted markdown contains image references and the user asks about visual content (charts, diagrams, figures), view the image files directly before answering.

## Troubleshooting

**Missing dependencies**: The script auto-installs missing Python packages. If that fails, run the manual setup commands above.

**LibreOffice not found**: Required only for legacy formats. Install it or convert `.doc`→`.docx` etc. manually first.

**Poor PDF table quality**: Try `--docling` mode for AI-powered table extraction.

**Encoding issues**: The converter uses `errors="replace"` for resilient text handling. If output has replacement characters, the source may have unusual encoding.

**Large files**: For very large spreadsheets or PDFs (100+ pages), the conversion may take a minute on first run. Subsequent runs use cache.

---

# RAG Pipeline (rag_pipeline.py)

The RAG pipeline takes documents through all five stages needed for retrieval-augmented generation:

```
Document → ① Convert → ② Chunk → ③ Embed → ④ Store → ⑤ Query
```

## Quick Start

```bash
# Install core + embedding dependencies
pip install pymupdf pymupdf4llm mammoth python-pptx openpyxl markdownify sentence-transformers --break-system-packages

# Ingest a document (converts, chunks, embeds, stores — all in one command)
python <SKILL_DIR>/scripts/rag_pipeline.py ingest document.pdf

# Query your knowledge base
python <SKILL_DIR>/scripts/rag_pipeline.py query "What are the key findings?"

# Just chunk without embedding (for inspection or custom pipelines)
python <SKILL_DIR>/scripts/rag_pipeline.py chunk document.pdf

# List everything in the store
python <SKILL_DIR>/scripts/rag_pipeline.py list

# Remove a document
python <SKILL_DIR>/scripts/rag_pipeline.py delete document.pdf
```

## Pipeline Stages Explained

### Stage 1: Convert
Delegates to `doc_to_md.py`. Any supported format → structured Markdown.

### Stage 2: Chunk (Semantic Splitting)
Splits the markdown into AI-ready segments. The chunker is structure-aware:
- **Respects heading boundaries** — never splits mid-section if avoidable
- **Preserves tables intact** — tables stay in one chunk
- **Paragraph-first splitting** — when a section is too long, splits on paragraph boundaries, then sentence boundaries, then word boundaries as last resort
- **Configurable overlap** — adjacent chunks share overlapping tokens so context isn't lost at boundaries
- **Heading breadcrumbs** — each chunk carries its heading path (e.g. `["Chapter 3", "Methods", "Data Collection"]`) so retrievers know where it came from
- **Tiny-chunk merging** — chunks below the minimum size get merged with neighbours sharing the same heading context

Default: 512 tokens/chunk with 50-token overlap. Adjustable via `--chunk-size` and `--chunk-overlap`.

### Stage 3: Embed
Generates vector embeddings for each chunk. Supported providers:

| Provider | Model | Dimensions | API Key Needed | Notes |
|----------|-------|-----------|----------------|-------|
| `sentence` | all-MiniLM-L6-v2 | 384 | No | Local, free, good default |
| `openai` | text-embedding-3-small | 1536 | OPENAI_API_KEY | Best quality/cost ratio |
| `voyage` | voyage-3 | 1024 | VOYAGE_API_KEY | Strong for code/technical |
| `cohere` | embed-english-v3.0 | 1024 | COHERE_API_KEY | Good multilingual support |
| `none` | — | — | No | Skip embedding (chunk only) |

### Stage 4: Store
Persists embeddings in a vector database. Supported backends:

| Store | Dependencies | Best For |
|-------|-------------|----------|
| `json` | None | Prototyping, small projects, no setup needed |
| `chromadb` | chromadb | Local production use, fast, reliable |
| `qdrant` | qdrant-client | Self-hosted or cloud, scales well |

### Stage 5: Query
Embeds a natural language question using the same provider, then retrieves the top-k most relevant chunks via cosine similarity. Outputs both human-readable results and LLM-ready XML context blocks.

## Command Reference

```
rag_pipeline.py ingest <file> [options]
  --provider {sentence,openai,voyage,cohere,none}  Embedding provider
  --store {json,chromadb,qdrant}                   Vector store backend
  --collection NAME                                Collection name (default: documents)
  --chunk-size N                                   Max tokens per chunk (default: 512)
  --chunk-overlap N                                Overlap tokens (default: 50)
  --docling                                        High-accuracy PDF tables
  --all-sheets                                     All spreadsheet sheets
  --slide-notes                                    Include presentation notes

rag_pipeline.py chunk <file> [options]
  --output / -o PATH     Output JSON path
  --quiet / -q           Skip preview

rag_pipeline.py query "question" [options]
  --top-k N              Results to return (default: 5)
  --llm-format           Also print XML context for LLM consumption

rag_pipeline.py list [options]
rag_pipeline.py delete <filename> [options]
```

## Output Formats

### Chunks JSON (from `chunk` or `ingest`)
Each chunk includes:
```json
{
  "id": "a1b2c3d4_chunk_0003",
  "text": "The actual chunk content...",
  "source_file": "report.pdf",
  "chunk_index": 3,
  "total_chunks": 42,
  "heading_path": ["Chapter 2", "Methods"],
  "page_hint": "page 7",
  "token_estimate": 485,
  "metadata": {"source": "report.pdf", "total_pages": "28"}
}
```

### LLM-Ready Context (from `query --llm-format`)
```xml
<retrieved_context>
<chunk index="1" source="report.pdf" section="Chapter 2 > Methods" relevance="0.89">
The actual chunk content that's most relevant to the question...
</chunk>
</retrieved_context>
```

This XML format can be dropped directly into any LLM's system or user prompt for grounded answers.

## Recommended Configurations

| Use Case | Command |
|----------|---------|
| Quick local prototype | `ingest doc.pdf` (defaults: sentence-transformers + json store) |
| Production with OpenAI | `ingest doc.pdf --provider openai --store chromadb` |
| Free, no API keys | `ingest doc.pdf --provider sentence --store json` |
| Just get chunks | `chunk doc.pdf --chunk-size 1024` |
| Multi-doc knowledge base | Run `ingest` on each file with same `--collection` |
| Technical/code docs | `ingest doc.pdf --provider voyage --store chromadb` |
