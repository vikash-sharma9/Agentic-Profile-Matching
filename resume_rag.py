"""RAG document-processing pipeline for resumes.

Loads resumes with the Milestone 1 file-system tools, chunks them
section-by-section (Header/Summary/Skills/Experience/Education),
embeds each chunk locally with sentence-transformers, extracts
structured metadata (name, skills, experience years, education), and
stores everything in a persistent ChromaDB collection for retrieval.

Usage:
    python resume_rag.py                 # (re)build the index from resumes/
    python resume_rag.py --no-reset       # add to the existing index instead
"""

from __future__ import annotations

import argparse
import os
import re
import time
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.api.models.Collection import Collection
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from fs_tools import SUPPORTED_EXTENSIONS, list_files, read_file

load_dotenv()

ROOT = Path(__file__).resolve().parent
RESUMES_DIR = "resumes"  # relative to cwd -- run scripts from the project root
CHROMA_DIR = str(ROOT / "chroma_db")
COLLECTION_NAME = "resumes"

EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# Resume sections we recognize as chunk boundaries. Order doesn't matter --
# matching is done per-line against this set.
KNOWN_SECTIONS = ["Summary", "Skills", "Experience", "Education"]
_SECTION_PATTERN = re.compile(
    r"^(" + "|".join(re.escape(s) for s in KNOWN_SECTIONS) + r")\s*:?\s*$",
    re.IGNORECASE,
)

# A section longer than this is further split into overlapping windows so no
# single chunk becomes too large for the embedding model / retrieval quality.
MAX_CHUNK_CHARS = 800
CHUNK_OVERLAP_CHARS = 100

_EXPERIENCE_PATTERN = re.compile(r"(\d+)\+?\s*years?\s+of\s+experience", re.IGNORECASE)
_SKILLS_SECTION_PATTERN = re.compile(
    r"Skills\s*:?\s*\n(.+?)(?:\n\s*\n|\n(?:" + "|".join(KNOWN_SECTIONS) + r")\s*:?\s*\n|$)",
    re.IGNORECASE | re.DOTALL,
)
_EDUCATION_SECTION_PATTERN = re.compile(r"Education\s*:?\s*\n(.+)", re.IGNORECASE | re.DOTALL)

_embedding_model: Optional[SentenceTransformer] = None


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_resume(text: str) -> list:
    """Split resume text into section-aware chunks.

    Returns a list of {"section": str, "text": str} dicts. Known resume
    sections (Summary, Skills, Experience, Education) are kept intact as a
    single chunk each; text before the first recognized section becomes a
    "Header" chunk (name/contact info). A section longer than
    MAX_CHUNK_CHARS is further split into overlapping windows.
    """
    sections: list = []
    current_label = "Header"
    current_lines: list = []

    for line in text.split("\n"):
        match = _SECTION_PATTERN.match(line.strip())
        if match:
            sections.append((current_label, current_lines))
            current_label = match.group(1).title()
            current_lines = []
        else:
            current_lines.append(line)
    sections.append((current_label, current_lines))

    chunks = []
    for label, section_lines in sections:
        section_text = "\n".join(section_lines).strip()
        if section_text:
            chunks.extend(_split_long_section(label, section_text))
    return chunks


def _split_long_section(label: str, text: str) -> list:
    if len(text) <= MAX_CHUNK_CHARS:
        return [{"section": label, "text": text}]

    pieces = []
    start = 0
    while start < len(text):
        end = min(start + MAX_CHUNK_CHARS, len(text))
        pieces.append({"section": label, "text": text[start:end]})
        if end == len(text):
            break
        start = end - CHUNK_OVERLAP_CHARS
    return pieces


# ---------------------------------------------------------------------------
# Metadata extraction
# ---------------------------------------------------------------------------

def extract_metadata(text: str, fallback_name: str) -> dict:
    """Extract structured fields from resume text.

    Returns dict with keys: name (str), skills (list[str]),
    experience_years (int | None), education (str).
    """
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    name = lines[0] if lines else fallback_name

    return {
        "name": name,
        "skills": _extract_skills(text),
        "experience_years": _extract_experience_years(text),
        "education": _extract_education(text),
    }


def _extract_skills(text: str) -> list:
    match = _SKILLS_SECTION_PATTERN.search(text)
    if not match:
        return []
    skills_line = match.group(1).strip().split("\n")[0]
    return [s.strip() for s in skills_line.split(",") if s.strip()]


def _extract_experience_years(text: str) -> Optional[int]:
    match = _EXPERIENCE_PATTERN.search(text)
    return int(match.group(1)) if match else None


def _extract_education(text: str) -> str:
    match = _EDUCATION_SECTION_PATTERN.search(text)
    if not match:
        return ""
    return match.group(1).strip().split("\n\n")[0].strip().replace("\n", " ")


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

def get_embedding_model() -> SentenceTransformer:
    """Load (and cache) the local sentence-transformers embedding model."""
    global _embedding_model
    if _embedding_model is None:
        # Once the model is cached locally, skip HuggingFace's online cache-check
        # (it can be slow/flaky) and load straight from disk. Falls back to an
        # online load automatically the first time, when nothing is cached yet.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        try:
            _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        except Exception:
            os.environ["HF_HUB_OFFLINE"] = "0"
            _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


def embed_texts(texts: list) -> list:
    """Embed a list of strings into normalized vectors (for cosine similarity)."""
    model = get_embedding_model()
    return model.encode(texts, show_progress_bar=False, normalize_embeddings=True).tolist()


# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------

def get_chroma_client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=CHROMA_DIR)


def get_collection(client: chromadb.ClientAPI) -> Collection:
    """Get (or create) the resumes collection, configured for cosine similarity."""
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


# ---------------------------------------------------------------------------
# Indexing pipeline
# ---------------------------------------------------------------------------

def build_index(resumes_dir: str = RESUMES_DIR, reset: bool = True) -> dict:
    """Load every resume in resumes_dir, chunk + embed + store it in ChromaDB.

    Returns dict with keys: indexed_resumes (int), total_chunks (int),
    errors (list of {file, error}).
    """
    client = get_chroma_client()
    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass  # collection didn't exist yet -- nothing to reset
    collection = get_collection(client)

    files = list_files(resumes_dir)
    indexed_resumes = 0
    total_chunks = 0
    errors = []

    for file_info in files:
        if file_info["extension"] not in SUPPORTED_EXTENSIONS:
            continue

        read_result = read_file(file_info["path"])
        if not read_result["success"]:
            errors.append({"file": file_info["path"], "error": read_result["error"]})
            continue

        content = read_result["content"]
        metadata = extract_metadata(content, file_info["name"])
        chunks = chunk_resume(content)
        if not chunks:
            continue

        documents = [chunk["text"] for chunk in chunks]
        embeddings = embed_texts(documents)
        ids = [f"{file_info['name']}::chunk{i}" for i in range(len(chunks))]
        chunk_metadatas = [
            {
                "resume_path": file_info["path"],
                "resume_name": file_info["name"],
                "candidate_name": metadata["name"],
                "section": chunk["section"],
                "chunk_index": i,
                "skills": ", ".join(metadata["skills"]),
                "experience_years": (
                    metadata["experience_years"] if metadata["experience_years"] is not None else -1
                ),
                "education": metadata["education"],
            }
            for i, chunk in enumerate(chunks)
        ]

        collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=chunk_metadatas)
        indexed_resumes += 1
        total_chunks += len(chunks)

    return {"indexed_resumes": indexed_resumes, "total_chunks": total_chunks, "errors": errors}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the resume vector index")
    parser.add_argument(
        "--no-reset",
        action="store_true",
        help="Add to the existing index instead of rebuilding it from scratch",
    )
    args = parser.parse_args()

    print(f"Loading embedding model '{EMBEDDING_MODEL_NAME}'...")
    get_embedding_model()

    print(f"Indexing resumes from '{RESUMES_DIR}'...")
    start = time.time()
    stats = build_index(reset=not args.no_reset)
    elapsed = time.time() - start

    print(
        f"Indexed {stats['indexed_resumes']} resumes into "
        f"{stats['total_chunks']} chunks in {elapsed:.2f}s."
    )
    if stats["errors"]:
        print(f"{len(stats['errors'])} file(s) failed to index:")
        for err in stats["errors"]:
            print(f"  {err['file']}: {err['error']}")


if __name__ == "__main__":
    main()
