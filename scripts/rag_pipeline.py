#!/usr/bin/env python3
"""
RAG Pipeline: Document → Chunks → Embeddings → Vector Store
=============================================================
Complete Retrieval-Augmented Generation pipeline that takes any document,
converts it to markdown, splits it into semantically meaningful chunks,
generates embeddings, and stores them in a vector database.

Supports multiple embedding providers and vector stores out of the box.

PIPELINE STAGES:
  1. CONVERT  — Any document → structured Markdown (via doc_to_md.py)
  2. CHUNK    — Markdown → semantically meaningful segments
  3. EMBED    — Chunks → vector embeddings
  4. STORE    — Embeddings → vector database
  5. QUERY    — Natural language → relevant chunks (retrieval)

Usage:
  # Full pipeline: document → vector store
  python rag_pipeline.py ingest  document.pdf [options]

  # Query the vector store
  python rag_pipeline.py query "What are the key findings?" [options]

  # Just chunk a document (no embedding/storage)
  python rag_pipeline.py chunk  document.pdf [options]

  # List all ingested documents
  python rag_pipeline.py list [options]

  # Delete a document from the store
  python rag_pipeline.py delete document.pdf [options]

Embedding Providers:
  --provider openai          OpenAI text-embedding-3-small (default)
  --provider voyage          Voyage AI voyage-3
  --provider cohere          Cohere embed-english-v3.0
  --provider sentence        Local sentence-transformers (no API key needed)
  --provider none            Skip embedding (just chunk)

Vector Stores:
  --store chromadb           ChromaDB local persistent store (default)
  --store json               Simple JSON file store (no dependencies)
  --store qdrant             Qdrant (local or remote)
  --store pinecone           Pinecone (cloud)

Environment Variables:
  OPENAI_API_KEY             For OpenAI embeddings
  VOYAGE_API_KEY             For Voyage AI embeddings
  COHERE_API_KEY             For Cohere embeddings
  QDRANT_URL                 Qdrant server URL (default: localhost:6333)
  PINECONE_API_KEY           For Pinecone
  PINECONE_ENVIRONMENT       Pinecone environment
"""

import sys
import os
import json
import hashlib
import re
import argparse
import subprocess
import time
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional
from datetime import datetime, timezone

# ─── Constants ───────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).parent.resolve()
DOC_TO_MD_SCRIPT = SCRIPT_DIR / "doc_to_md.py"
RAG_DATA_DIR = Path.home() / ".cache" / "doc-to-markdown" / "rag"
DEFAULT_COLLECTION = "documents"

# ─── Data Structures ────────────────────────────────────────────────────────

@dataclass
class Chunk:
    """A semantically meaningful piece of a document."""
    id: str
    text: str
    source_file: str
    chunk_index: int
    total_chunks: int
    heading_path: list  # e.g. ["Chapter 1", "Section 1.2", "Subsection"]
    page_hint: Optional[str] = None  # approximate page if available
    char_start: int = 0
    char_end: int = 0
    token_estimate: int = 0
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


@dataclass
class EmbeddedChunk:
    """A chunk with its vector embedding."""
    chunk: Chunk
    embedding: list  # float vector
    model: str
    dimension: int


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 1: CONVERT (delegates to doc_to_md.py)
# ═══════════════════════════════════════════════════════════════════════════════

def convert_document(file_path: Path, args) -> str:
    """Convert any document to markdown using doc_to_md.py."""
    if not DOC_TO_MD_SCRIPT.exists():
        raise FileNotFoundError(
            f"doc_to_md.py not found at {DOC_TO_MD_SCRIPT}. "
            f"Ensure it's in the same scripts/ directory."
        )

    cmd = [sys.executable, str(DOC_TO_MD_SCRIPT), str(file_path)]
    if hasattr(args, 'docling') and args.docling:
        cmd.append("--docling")
    if hasattr(args, 'all_sheets') and args.all_sheets:
        cmd.append("--all-sheets")
    if hasattr(args, 'slide_notes') and args.slide_notes:
        cmd.append("--slide-notes")

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(f"Conversion failed: {result.stderr}")

    # Read the generated markdown
    md_path = file_path.parent / f"{file_path.stem}.md"
    if not md_path.exists():
        raise FileNotFoundError(f"Expected markdown output at {md_path}")

    return md_path.read_text()


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 2: CHUNK — Semantic splitting that respects document structure
# ═══════════════════════════════════════════════════════════════════════════════

def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token for English."""
    return max(1, len(text) // 4)


def extract_frontmatter(md_text: str) -> tuple:
    """Separate YAML frontmatter from body."""
    if md_text.startswith("---"):
        end = md_text.find("---", 3)
        if end != -1:
            frontmatter = md_text[3:end].strip()
            body = md_text[end + 3:].strip()
            meta = {}
            for line in frontmatter.split("\n"):
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip()
            return meta, body
    return {}, md_text


def split_into_sections(md_text: str) -> list:
    """
    Split markdown into sections based on headings.
    Returns list of (heading_level, heading_text, section_body).
    """
    # Match markdown headings: # H1, ## H2, ### H3, etc.
    heading_pattern = re.compile(r'^(#{1,6})\s+(.+)$', re.MULTILINE)

    sections = []
    last_end = 0
    last_level = 0
    last_heading = ""

    for match in heading_pattern.finditer(md_text):
        # Save the section before this heading
        if last_end > 0 or match.start() > 0:
            body = md_text[last_end:match.start()].strip()
            if body:
                sections.append((last_level, last_heading, body))

        last_level = len(match.group(1))
        last_heading = match.group(2).strip()
        last_end = match.end()

    # Don't forget the last section
    remaining = md_text[last_end:].strip()
    if remaining:
        sections.append((last_level, last_heading, remaining))

    # If no headings found, return the whole text as one section
    if not sections:
        sections = [(0, "", md_text.strip())]

    return sections


def split_long_text(text: str, max_tokens: int, overlap_tokens: int) -> list:
    """
    Split text that exceeds max_tokens into smaller pieces.
    Splits on paragraph boundaries first, then sentence boundaries, then hard-wraps.
    Includes overlap between chunks for context continuity.
    """
    if estimate_tokens(text) <= max_tokens:
        return [text]

    chunks = []

    # Try splitting on double newlines (paragraphs) first
    paragraphs = re.split(r'\n\n+', text)

    current_chunk = ""
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        candidate = (current_chunk + "\n\n" + para).strip() if current_chunk else para

        if estimate_tokens(candidate) <= max_tokens:
            current_chunk = candidate
        else:
            if current_chunk:
                chunks.append(current_chunk)
                # Overlap: carry some of the previous chunk's end
                if overlap_tokens > 0:
                    overlap_chars = overlap_tokens * 4
                    overlap_text = current_chunk[-overlap_chars:] if len(current_chunk) > overlap_chars else ""
                    current_chunk = (overlap_text + "\n\n" + para).strip()
                else:
                    current_chunk = para
            else:
                # Single paragraph too long — split on sentences
                sentences = re.split(r'(?<=[.!?])\s+', para)
                for sent in sentences:
                    candidate = (current_chunk + " " + sent).strip() if current_chunk else sent
                    if estimate_tokens(candidate) <= max_tokens:
                        current_chunk = candidate
                    else:
                        if current_chunk:
                            chunks.append(current_chunk)
                        # If a single sentence is too long, hard-wrap it
                        if estimate_tokens(sent) > max_tokens:
                            words = sent.split()
                            current_chunk = ""
                            for word in words:
                                candidate = (current_chunk + " " + word).strip() if current_chunk else word
                                if estimate_tokens(candidate) <= max_tokens:
                                    current_chunk = candidate
                                else:
                                    if current_chunk:
                                        chunks.append(current_chunk)
                                    current_chunk = word
                        else:
                            current_chunk = sent

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def chunk_markdown(
    md_text: str,
    source_file: str,
    max_tokens: int = 512,
    overlap_tokens: int = 50,
    min_chunk_tokens: int = 30,
) -> list:
    """
    Main chunking function. Splits markdown into semantically meaningful chunks.

    Strategy:
    1. Extract frontmatter metadata
    2. Split on headings to get semantic sections
    3. Keep small sections intact (even if below min — they're semantic units)
    4. Split large sections on paragraph/sentence boundaries with overlap
    5. Merge very tiny adjacent chunks if they share the same heading context
    6. Track heading path for each chunk (breadcrumb context)

    Args:
        md_text: Full markdown text
        source_file: Original filename for metadata
        max_tokens: Maximum tokens per chunk (default 512)
        overlap_tokens: Token overlap between split chunks (default 50)
        min_chunk_tokens: Minimum chunk size before merging (default 30)

    Returns:
        List of Chunk objects
    """
    meta, body = extract_frontmatter(md_text)

    sections = split_into_sections(body)

    # Build heading path tracker
    heading_stack = []  # [(level, text), ...]
    chunks = []
    char_offset = 0

    for level, heading, section_body in sections:
        # Update heading stack
        if level > 0:
            # Pop headings at same or deeper level
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, heading))

        heading_path = [h[1] for h in heading_stack]

        # Check for page hints (<!-- Page N --> comments)
        page_match = re.search(r'<!--\s*Page\s+(\d+)\s*-->', section_body)
        page_hint = f"page {page_match.group(1)}" if page_match else None

        # Add heading as prefix for context
        heading_prefix = f"{'#' * level} {heading}\n\n" if heading else ""
        full_text = heading_prefix + section_body

        # Split if too long
        text_pieces = split_long_text(full_text, max_tokens, overlap_tokens)

        for piece in text_pieces:
            piece = piece.strip()
            if not piece:
                continue

            char_start = char_offset
            char_end = char_offset + len(piece)
            char_offset = char_end

            chunk = Chunk(
                id="",  # assigned below
                text=piece,
                source_file=source_file,
                chunk_index=0,  # assigned below
                total_chunks=0,  # assigned below
                heading_path=heading_path.copy(),
                page_hint=page_hint,
                char_start=char_start,
                char_end=char_end,
                token_estimate=estimate_tokens(piece),
                metadata=meta.copy(),
            )
            chunks.append(chunk)

    # Merge tiny chunks with same heading context
    merged = []
    i = 0
    while i < len(chunks):
        current = chunks[i]
        if current.token_estimate < min_chunk_tokens and i + 1 < len(chunks):
            next_chunk = chunks[i + 1]
            if next_chunk.heading_path == current.heading_path:
                combined_text = current.text + "\n\n" + next_chunk.text
                if estimate_tokens(combined_text) <= max_tokens:
                    current.text = combined_text
                    current.char_end = next_chunk.char_end
                    current.token_estimate = estimate_tokens(combined_text)
                    i += 2
                    merged.append(current)
                    continue
        merged.append(current)
        i += 1

    # Assign final IDs and indices
    file_hash = hashlib.md5(source_file.encode()).hexdigest()[:8]
    total = len(merged)
    for idx, chunk in enumerate(merged):
        chunk.chunk_index = idx
        chunk.total_chunks = total
        chunk.id = f"{file_hash}_chunk_{idx:04d}"

    return merged


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 3: EMBED — Generate vector embeddings for each chunk
# ═══════════════════════════════════════════════════════════════════════════════

class EmbeddingProvider:
    """Base class for embedding providers."""
    name = "base"
    dimension = 0
    model = ""

    def embed_batch(self, texts: list) -> list:
        raise NotImplementedError


class OpenAIEmbedder(EmbeddingProvider):
    """OpenAI text-embedding-3-small (1536 dimensions)."""
    name = "openai"
    model = "text-embedding-3-small"
    dimension = 1536

    def __init__(self):
        self.api_key = os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("Set OPENAI_API_KEY environment variable")

    def embed_batch(self, texts: list, batch_size: int = 100) -> list:
        try:
            import openai
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "openai", "--break-system-packages", "-q"])
            import openai

        client = openai.OpenAI(api_key=self.api_key)
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = client.embeddings.create(model=self.model, input=batch)
            for item in response.data:
                all_embeddings.append(item.embedding)

        return all_embeddings


class VoyageEmbedder(EmbeddingProvider):
    """Voyage AI voyage-3 (1024 dimensions)."""
    name = "voyage"
    model = "voyage-3"
    dimension = 1024

    def __init__(self):
        self.api_key = os.environ.get("VOYAGE_API_KEY")
        if not self.api_key:
            raise ValueError("Set VOYAGE_API_KEY environment variable")

    def embed_batch(self, texts: list, batch_size: int = 128) -> list:
        try:
            import voyageai
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "voyageai", "--break-system-packages", "-q"])
            import voyageai

        client = voyageai.Client(api_key=self.api_key)
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            result = client.embed(batch, model=self.model, input_type="document")
            all_embeddings.extend(result.embeddings)

        return all_embeddings


class CohereEmbedder(EmbeddingProvider):
    """Cohere embed-english-v3.0 (1024 dimensions)."""
    name = "cohere"
    model = "embed-english-v3.0"
    dimension = 1024

    def __init__(self):
        self.api_key = os.environ.get("COHERE_API_KEY")
        if not self.api_key:
            raise ValueError("Set COHERE_API_KEY environment variable")

    def embed_batch(self, texts: list, batch_size: int = 96) -> list:
        try:
            import cohere
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "cohere", "--break-system-packages", "-q"])
            import cohere

        client = cohere.Client(self.api_key)
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = client.embed(
                texts=batch,
                model=self.model,
                input_type="search_document",
            )
            all_embeddings.extend(response.embeddings)

        return all_embeddings


class SentenceTransformerEmbedder(EmbeddingProvider):
    """Local sentence-transformers (no API key needed)."""
    name = "sentence"
    model = "all-MiniLM-L6-v2"
    dimension = 384

    def __init__(self):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install",
                "sentence-transformers", "--break-system-packages", "-q"
            ])
            from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.model)

    def embed_batch(self, texts: list, batch_size: int = 64) -> list:
        embeddings = self._model.encode(texts, batch_size=batch_size, show_progress_bar=True)
        return [emb.tolist() for emb in embeddings]


class NoEmbedder(EmbeddingProvider):
    """Dummy embedder — skips embedding, used for chunk-only mode."""
    name = "none"
    model = "none"
    dimension = 0

    def embed_batch(self, texts: list) -> list:
        return [[] for _ in texts]


EMBEDDERS = {
    "openai": OpenAIEmbedder,
    "voyage": VoyageEmbedder,
    "cohere": CohereEmbedder,
    "sentence": SentenceTransformerEmbedder,
    "none": NoEmbedder,
}


def get_embedder(provider: str) -> EmbeddingProvider:
    cls = EMBEDDERS.get(provider)
    if not cls:
        raise ValueError(f"Unknown provider '{provider}'. Options: {', '.join(EMBEDDERS.keys())}")
    return cls()


def embed_chunks(chunks: list, provider: EmbeddingProvider) -> list:
    """Generate embeddings for all chunks."""
    texts = [c.text for c in chunks]
    print(f"  Generating embeddings with {provider.name} ({provider.model})...")
    start = time.time()
    embeddings = provider.embed_batch(texts)
    elapsed = time.time() - start
    print(f"  ✓ Embedded {len(chunks)} chunks in {elapsed:.1f}s ({provider.dimension}d vectors)")

    return [
        EmbeddedChunk(
            chunk=chunk,
            embedding=emb,
            model=provider.model,
            dimension=provider.dimension,
        )
        for chunk, emb in zip(chunks, embeddings)
    ]


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 4: STORE — Vector database backends
# ═══════════════════════════════════════════════════════════════════════════════

class VectorStore:
    """Base class for vector stores."""
    name = "base"

    def add(self, embedded_chunks: list, collection: str):
        raise NotImplementedError

    def query(self, embedding: list, collection: str, top_k: int = 5) -> list:
        raise NotImplementedError

    def delete_by_source(self, source_file: str, collection: str):
        raise NotImplementedError

    def list_sources(self, collection: str) -> list:
        raise NotImplementedError


class JSONVectorStore(VectorStore):
    """
    Simple JSON file-based vector store. No dependencies needed.
    Good for small projects, prototyping, and testing.
    Uses brute-force cosine similarity for search.
    """
    name = "json"

    def __init__(self):
        self.store_dir = RAG_DATA_DIR / "json_store"
        self.store_dir.mkdir(parents=True, exist_ok=True)

    def _store_path(self, collection: str) -> Path:
        return self.store_dir / f"{collection}.json"

    def _load(self, collection: str) -> dict:
        path = self._store_path(collection)
        if path.exists():
            return json.loads(path.read_text())
        return {"chunks": [], "metadata": {}}

    def _save(self, collection: str, data: dict):
        self._store_path(collection).write_text(json.dumps(data, indent=2))

    def add(self, embedded_chunks: list, collection: str):
        data = self._load(collection)
        for ec in embedded_chunks:
            entry = {
                "id": ec.chunk.id,
                "text": ec.chunk.text,
                "embedding": ec.embedding,
                "source_file": ec.chunk.source_file,
                "chunk_index": ec.chunk.chunk_index,
                "heading_path": ec.chunk.heading_path,
                "page_hint": ec.chunk.page_hint,
                "token_estimate": ec.chunk.token_estimate,
                "model": ec.model,
                "dimension": ec.dimension,
                "metadata": ec.chunk.metadata,
            }
            # Replace if same ID exists
            data["chunks"] = [c for c in data["chunks"] if c["id"] != entry["id"]]
            data["chunks"].append(entry)

        data["metadata"]["last_updated"] = datetime.now(timezone.utc).isoformat()
        data["metadata"]["total_chunks"] = len(data["chunks"])
        self._save(collection, data)

    def query(self, embedding: list, collection: str, top_k: int = 5) -> list:
        data = self._load(collection)
        if not data["chunks"] or not embedding:
            return []

        # Cosine similarity
        import math

        def cosine_sim(a, b):
            dot = sum(x * y for x, y in zip(a, b))
            norm_a = math.sqrt(sum(x * x for x in a))
            norm_b = math.sqrt(sum(x * x for x in b))
            if norm_a == 0 or norm_b == 0:
                return 0.0
            return dot / (norm_a * norm_b)

        scored = []
        for chunk_data in data["chunks"]:
            if chunk_data.get("embedding"):
                score = cosine_sim(embedding, chunk_data["embedding"])
                scored.append((score, chunk_data))

        scored.sort(key=lambda x: x[0], reverse=True)

        results = []
        for score, chunk_data in scored[:top_k]:
            results.append({
                "text": chunk_data["text"],
                "score": round(score, 4),
                "source_file": chunk_data["source_file"],
                "heading_path": chunk_data["heading_path"],
                "page_hint": chunk_data.get("page_hint"),
                "chunk_index": chunk_data["chunk_index"],
            })
        return results

    def delete_by_source(self, source_file: str, collection: str):
        data = self._load(collection)
        before = len(data["chunks"])
        data["chunks"] = [c for c in data["chunks"] if c["source_file"] != source_file]
        after = len(data["chunks"])
        data["metadata"]["total_chunks"] = after
        self._save(collection, data)
        return before - after

    def list_sources(self, collection: str) -> list:
        data = self._load(collection)
        sources = {}
        for c in data["chunks"]:
            src = c["source_file"]
            if src not in sources:
                sources[src] = {"file": src, "chunks": 0, "tokens": 0}
            sources[src]["chunks"] += 1
            sources[src]["tokens"] += c.get("token_estimate", 0)
        return list(sources.values())


class ChromaDBStore(VectorStore):
    """ChromaDB persistent local vector store."""
    name = "chromadb"

    def __init__(self):
        try:
            import chromadb
        except ImportError:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install",
                "chromadb", "--break-system-packages", "-q"
            ])
            import chromadb

        persist_dir = str(RAG_DATA_DIR / "chromadb")
        self.client = chromadb.PersistentClient(path=persist_dir)

    def _get_collection(self, collection: str):
        import chromadb
        return self.client.get_or_create_collection(
            name=collection,
            metadata={"hnsw:space": "cosine"}
        )

    def add(self, embedded_chunks: list, collection: str):
        col = self._get_collection(collection)

        ids = [ec.chunk.id for ec in embedded_chunks]
        embeddings = [ec.embedding for ec in embedded_chunks]
        documents = [ec.chunk.text for ec in embedded_chunks]
        metadatas = [
            {
                "source_file": ec.chunk.source_file,
                "chunk_index": ec.chunk.chunk_index,
                "heading_path": json.dumps(ec.chunk.heading_path),
                "page_hint": ec.chunk.page_hint or "",
                "token_estimate": ec.chunk.token_estimate,
                "model": ec.model,
            }
            for ec in embedded_chunks
        ]

        # Upsert in batches of 500
        batch_size = 500
        for i in range(0, len(ids), batch_size):
            col.upsert(
                ids=ids[i:i+batch_size],
                embeddings=embeddings[i:i+batch_size],
                documents=documents[i:i+batch_size],
                metadatas=metadatas[i:i+batch_size],
            )

    def query(self, embedding: list, collection: str, top_k: int = 5) -> list:
        col = self._get_collection(collection)
        results = col.query(query_embeddings=[embedding], n_results=top_k)

        output = []
        for i in range(len(results["ids"][0])):
            meta = results["metadatas"][0][i]
            output.append({
                "text": results["documents"][0][i],
                "score": round(1 - results["distances"][0][i], 4),  # cosine distance → similarity
                "source_file": meta.get("source_file", ""),
                "heading_path": json.loads(meta.get("heading_path", "[]")),
                "page_hint": meta.get("page_hint") or None,
                "chunk_index": meta.get("chunk_index", 0),
            })
        return output

    def delete_by_source(self, source_file: str, collection: str):
        col = self._get_collection(collection)
        # Get all IDs for this source
        results = col.get(where={"source_file": source_file})
        if results["ids"]:
            col.delete(ids=results["ids"])
            return len(results["ids"])
        return 0

    def list_sources(self, collection: str) -> list:
        col = self._get_collection(collection)
        all_data = col.get(include=["metadatas"])
        sources = {}
        for meta in all_data["metadatas"]:
            src = meta.get("source_file", "unknown")
            if src not in sources:
                sources[src] = {"file": src, "chunks": 0, "tokens": 0}
            sources[src]["chunks"] += 1
            sources[src]["tokens"] += meta.get("token_estimate", 0)
        return list(sources.values())


class QdrantStore(VectorStore):
    """Qdrant vector store (local or remote)."""
    name = "qdrant"

    def __init__(self):
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import VectorParams, Distance
        except ImportError:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install",
                "qdrant-client", "--break-system-packages", "-q"
            ])
            from qdrant_client import QdrantClient

        url = os.environ.get("QDRANT_URL", "localhost:6333")
        if url.startswith("http"):
            self.client = QdrantClient(url=url)
        else:
            # Local file-based storage
            self.client = QdrantClient(path=str(RAG_DATA_DIR / "qdrant"))

    def _ensure_collection(self, collection: str, dimension: int):
        from qdrant_client.models import VectorParams, Distance
        collections = [c.name for c in self.client.get_collections().collections]
        if collection not in collections:
            self.client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
            )

    def add(self, embedded_chunks: list, collection: str):
        from qdrant_client.models import PointStruct
        if not embedded_chunks:
            return
        dim = embedded_chunks[0].dimension
        self._ensure_collection(collection, dim)

        points = []
        for i, ec in enumerate(embedded_chunks):
            points.append(PointStruct(
                id=i,
                vector=ec.embedding,
                payload={
                    "chunk_id": ec.chunk.id,
                    "text": ec.chunk.text,
                    "source_file": ec.chunk.source_file,
                    "chunk_index": ec.chunk.chunk_index,
                    "heading_path": ec.chunk.heading_path,
                    "page_hint": ec.chunk.page_hint,
                    "token_estimate": ec.chunk.token_estimate,
                }
            ))

        self.client.upsert(collection_name=collection, points=points)

    def query(self, embedding: list, collection: str, top_k: int = 5) -> list:
        results = self.client.search(
            collection_name=collection,
            query_vector=embedding,
            limit=top_k,
        )
        return [
            {
                "text": hit.payload.get("text", ""),
                "score": round(hit.score, 4),
                "source_file": hit.payload.get("source_file", ""),
                "heading_path": hit.payload.get("heading_path", []),
                "page_hint": hit.payload.get("page_hint"),
                "chunk_index": hit.payload.get("chunk_index", 0),
            }
            for hit in results
        ]

    def delete_by_source(self, source_file: str, collection: str):
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        self.client.delete(
            collection_name=collection,
            points_filter=Filter(must=[
                FieldCondition(key="source_file", match=MatchValue(value=source_file))
            ]),
        )

    def list_sources(self, collection: str) -> list:
        results = self.client.scroll(collection_name=collection, limit=10000)[0]
        sources = {}
        for point in results:
            src = point.payload.get("source_file", "unknown")
            if src not in sources:
                sources[src] = {"file": src, "chunks": 0, "tokens": 0}
            sources[src]["chunks"] += 1
            sources[src]["tokens"] += point.payload.get("token_estimate", 0)
        return list(sources.values())


STORES = {
    "json": JSONVectorStore,
    "chromadb": ChromaDBStore,
    "qdrant": QdrantStore,
}


def get_store(store_name: str) -> VectorStore:
    cls = STORES.get(store_name)
    if not cls:
        raise ValueError(f"Unknown store '{store_name}'. Options: {', '.join(STORES.keys())}")
    return cls()


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 5: QUERY — Retrieve relevant chunks for a question
# ═══════════════════════════════════════════════════════════════════════════════

def query_store(
    question: str,
    provider: EmbeddingProvider,
    store: VectorStore,
    collection: str,
    top_k: int = 5,
) -> list:
    """Embed a question and retrieve the most relevant chunks."""
    print(f"  Embedding query...")
    query_embedding = provider.embed_batch([question])[0]
    print(f"  Searching {collection}...")
    results = store.query(query_embedding, collection, top_k=top_k)
    return results


def format_results_for_llm(results: list) -> str:
    """Format retrieved chunks into a context block an LLM can consume."""
    if not results:
        return "No relevant context found."

    parts = ["<retrieved_context>"]
    for i, r in enumerate(results, 1):
        heading = " > ".join(r["heading_path"]) if r["heading_path"] else "Document"
        source = r["source_file"]
        score = r["score"]
        page = f" ({r['page_hint']})" if r.get("page_hint") else ""
        parts.append(f'<chunk index="{i}" source="{source}" section="{heading}"{page} relevance="{score}">')
        parts.append(r["text"])
        parts.append("</chunk>")
    parts.append("</retrieved_context>")
    return "\n".join(parts)


# ═══════════════════════════════════════════════════════════════════════════════
# CLI COMMANDS
# ═══════════════════════════════════════════════════════════════════════════════

def cmd_ingest(args):
    """Full pipeline: document → chunks → embeddings → vector store."""
    file_path = Path(args.file).resolve()
    if not file_path.exists():
        print(f"ERROR: File not found: {file_path}", file=sys.stderr)
        sys.exit(1)

    print(f"═══ RAG PIPELINE: {file_path.name} ═══\n")

    # Stage 1: Convert
    print("① CONVERT: Document → Markdown")
    md_text = convert_document(file_path, args)
    print(f"  ✓ {len(md_text):,} characters of markdown\n")

    # Stage 2: Chunk
    print("② CHUNK: Markdown → Semantic segments")
    chunks = chunk_markdown(
        md_text,
        source_file=file_path.name,
        max_tokens=args.chunk_size,
        overlap_tokens=args.chunk_overlap,
    )
    total_tokens = sum(c.token_estimate for c in chunks)
    print(f"  ✓ {len(chunks)} chunks (avg {total_tokens // len(chunks)} tokens/chunk)\n")

    # Stage 3: Embed
    print("③ EMBED: Chunks → Vector embeddings")
    provider = get_embedder(args.provider)
    embedded = embed_chunks(chunks, provider)
    print()

    # Stage 4: Store
    if provider.name != "none":
        print("④ STORE: Embeddings → Vector database")
        store = get_store(args.store)
        store.add(embedded, args.collection)
        print(f"  ✓ Stored in {store.name} (collection: {args.collection})\n")

    # Summary
    print("═══ COMPLETE ═══")
    print(f"  Source:     {file_path.name}")
    print(f"  Chunks:     {len(chunks)}")
    print(f"  Tokens:     ~{total_tokens:,}")
    print(f"  Embedder:   {provider.model} ({provider.dimension}d)")
    if provider.name != "none":
        print(f"  Store:      {args.store} → {args.collection}")

    # Also save chunks as JSON for inspection
    chunks_path = file_path.parent / f"{file_path.stem}_chunks.json"
    chunks_data = [c.to_dict() for c in chunks]
    chunks_path.write_text(json.dumps(chunks_data, indent=2))
    print(f"  Chunks JSON: {chunks_path}")


def cmd_chunk(args):
    """Just chunk a document without embedding or storing."""
    file_path = Path(args.file).resolve()
    if not file_path.exists():
        print(f"ERROR: File not found: {file_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Converting {file_path.name}...")
    md_text = convert_document(file_path, args)

    print(f"Chunking ({args.chunk_size} max tokens, {args.chunk_overlap} overlap)...")
    chunks = chunk_markdown(
        md_text,
        source_file=file_path.name,
        max_tokens=args.chunk_size,
        overlap_tokens=args.chunk_overlap,
    )

    # Output
    output = [c.to_dict() for c in chunks]
    out_path = Path(args.output) if args.output else file_path.parent / f"{file_path.stem}_chunks.json"
    out_path.write_text(json.dumps(output, indent=2))

    total_tokens = sum(c.token_estimate for c in chunks)
    print(f"\n✓ {len(chunks)} chunks ({total_tokens:,} tokens total)")
    print(f"✓ Saved to: {out_path}")

    # Print preview
    if not args.quiet:
        print(f"\n{'─' * 60}")
        for c in chunks[:3]:
            heading = " > ".join(c.heading_path) if c.heading_path else "(top)"
            preview = c.text[:120].replace("\n", " ") + ("..." if len(c.text) > 120 else "")
            print(f"  [{c.chunk_index}] ({c.token_estimate} tok) {heading}")
            print(f"      {preview}")
        if len(chunks) > 3:
            print(f"  ... and {len(chunks) - 3} more chunks")


def cmd_query(args):
    """Query the vector store."""
    print(f"Querying: \"{args.question}\"\n")

    provider = get_embedder(args.provider)
    store = get_store(args.store)

    results = query_store(
        args.question, provider, store,
        collection=args.collection,
        top_k=args.top_k,
    )

    if not results:
        print("No results found.")
        return

    # Display results
    for i, r in enumerate(results, 1):
        heading = " > ".join(r["heading_path"]) if r["heading_path"] else "—"
        page = f" ({r['page_hint']})" if r.get("page_hint") else ""
        print(f"━━━ Result {i} (score: {r['score']}) ━━━")
        print(f"  Source: {r['source_file']}{page}")
        print(f"  Section: {heading}")
        print(f"  Text: {r['text'][:300]}{'...' if len(r['text']) > 300 else ''}")
        print()

    # Also print LLM-ready format
    if args.llm_format:
        print("\n═══ LLM-READY CONTEXT ═══")
        print(format_results_for_llm(results))


def cmd_list(args):
    """List all ingested documents."""
    store = get_store(args.store)
    sources = store.list_sources(args.collection)

    if not sources:
        print("No documents in the store.")
        return

    print(f"Documents in '{args.collection}' ({args.store}):\n")
    total_chunks = 0
    total_tokens = 0
    for s in sources:
        print(f"  {s['file']}: {s['chunks']} chunks (~{s['tokens']:,} tokens)")
        total_chunks += s["chunks"]
        total_tokens += s["tokens"]
    print(f"\n  Total: {len(sources)} documents, {total_chunks} chunks, ~{total_tokens:,} tokens")


def cmd_delete(args):
    """Delete a document from the store."""
    store = get_store(args.store)
    removed = store.delete_by_source(args.file, args.collection)
    print(f"Removed {removed} chunks for '{args.file}' from {args.collection}")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="RAG Pipeline: Document → Chunks → Embeddings → Vector Store",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", help="Pipeline command")

    # Shared arguments
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--provider", default="sentence", choices=EMBEDDERS.keys(),
                        help="Embedding provider (default: sentence)")
    shared.add_argument("--store", default="json", choices=STORES.keys(),
                        help="Vector store backend (default: json)")
    shared.add_argument("--collection", default=DEFAULT_COLLECTION,
                        help="Collection/namespace name (default: documents)")
    shared.add_argument("--chunk-size", type=int, default=512,
                        help="Max tokens per chunk (default: 512)")
    shared.add_argument("--chunk-overlap", type=int, default=50,
                        help="Token overlap between chunks (default: 50)")

    # ingest
    p_ingest = sub.add_parser("ingest", parents=[shared], help="Full pipeline: doc → vectors")
    p_ingest.add_argument("file", help="Document to ingest")
    p_ingest.add_argument("--docling", action="store_true", help="High-accuracy PDF tables")
    p_ingest.add_argument("--all-sheets", action="store_true", help="All spreadsheet sheets")
    p_ingest.add_argument("--slide-notes", action="store_true", help="Include slide notes")

    # chunk
    p_chunk = sub.add_parser("chunk", parents=[shared], help="Just chunk (no embed/store)")
    p_chunk.add_argument("file", help="Document to chunk")
    p_chunk.add_argument("--output", "-o", help="Output JSON path")
    p_chunk.add_argument("--quiet", "-q", action="store_true", help="No preview")
    p_chunk.add_argument("--docling", action="store_true")
    p_chunk.add_argument("--all-sheets", action="store_true")
    p_chunk.add_argument("--slide-notes", action="store_true")

    # query
    p_query = sub.add_parser("query", parents=[shared], help="Query the vector store")
    p_query.add_argument("question", help="Natural language question")
    p_query.add_argument("--top-k", type=int, default=5, help="Number of results (default: 5)")
    p_query.add_argument("--llm-format", action="store_true", help="Also print LLM-ready XML context")

    # list
    p_list = sub.add_parser("list", parents=[shared], help="List ingested documents")

    # delete
    p_delete = sub.add_parser("delete", parents=[shared], help="Delete a document from store")
    p_delete.add_argument("file", help="Source filename to delete")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    commands = {
        "ingest": cmd_ingest,
        "chunk": cmd_chunk,
        "query": cmd_query,
        "list": cmd_list,
        "delete": cmd_delete,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
