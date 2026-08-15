"""Document loading and chunking.

Documents are Markdown files with a YAML frontmatter block carrying
metadata (doc_id, title, category, doc_type, tags). Each document is
chunked by paragraph so retrieval can operate at chunk granularity while
`full_document_text` is preserved for the full-document retrieval mode.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel

FRONTMATTER_PATTERN = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)


class Document(BaseModel):
    doc_id: str
    title: str
    category: str
    doc_type: str
    tags: list[str] = []
    full_text: str
    source_path: str


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str
    metadata: dict


def parse_markdown_file(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8")
    match = FRONTMATTER_PATTERN.match(raw)
    if not match:
        raise ValueError(f"{path} is missing a YAML frontmatter block")

    frontmatter = yaml.safe_load(match.group(1)) or {}
    body = match.group(2).strip()

    required = {"doc_id", "title", "category", "doc_type"}
    missing = required - frontmatter.keys()
    if missing:
        raise ValueError(f"{path} frontmatter missing required keys: {missing}")

    return Document(
        doc_id=frontmatter["doc_id"],
        title=frontmatter["title"],
        category=frontmatter["category"],
        doc_type=frontmatter["doc_type"],
        tags=frontmatter.get("tags", []) or [],
        full_text=body,
        source_path=str(path),
    )


def load_documents(directory: Path) -> list[Document]:
    paths = sorted(directory.glob("*.md"))
    return [parse_markdown_file(p) for p in paths]


def chunk_document(document: Document, min_chunk_chars: int = 200) -> list[Chunk]:
    """Split a document's body into paragraph-level chunks.

    Short consecutive paragraphs (e.g. a heading followed by one line) are
    merged forward until a chunk clears `min_chunk_chars`, so we don't end
    up indexing near-empty fragments like a bare markdown heading on its own.
    """
    raw_paragraphs = [p.strip() for p in document.full_text.split("\n\n") if p.strip()]

    merged: list[str] = []
    buffer = ""
    for paragraph in raw_paragraphs:
        buffer = f"{buffer}\n\n{paragraph}".strip() if buffer else paragraph
        if len(buffer) >= min_chunk_chars:
            merged.append(buffer)
            buffer = ""
    if buffer:
        if merged:
            merged[-1] = f"{merged[-1]}\n\n{buffer}"
        else:
            merged.append(buffer)

    metadata = {
        "doc_id": document.doc_id,
        "title": document.title,
        "category": document.category,
        "doc_type": document.doc_type,
        "tags": document.tags,
    }

    return [
        Chunk(
            chunk_id=f"{document.doc_id}::chunk-{i}",
            doc_id=document.doc_id,
            chunk_index=i,
            text=text,
            metadata=metadata,
        )
        for i, text in enumerate(merged)
    ]


def load_and_chunk(directory: Path) -> tuple[list[Document], list[Chunk]]:
    documents = load_documents(directory)
    chunks = [c for doc in documents for c in chunk_document(doc)]
    return documents, chunks
