"""Central configuration, loaded from environment variables / .env.

Nothing in this module ever hardcodes a secret. GEMINI_API_KEY is read from
the environment at call time and is never logged or included in any
response body -- see api.py for the redaction on the /config endpoint.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str | None
    gemini_model: str
    embedding_model: str
    chroma_persist_dir: str | None
    sample_docs_dir: Path
    eval_set_path: Path

    @property
    def gemini_enabled(self) -> bool:
        return bool(self.gemini_api_key)


def load_settings() -> Settings:
    return Settings(
        gemini_api_key=os.environ.get("GEMINI_API_KEY") or None,
        gemini_model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
        embedding_model=os.environ.get(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        chroma_persist_dir=os.environ.get("CHROMA_PERSIST_DIR") or None,
        sample_docs_dir=PROJECT_ROOT / "data" / "sample_docs",
        eval_set_path=PROJECT_ROOT / "data" / "eval" / "eval_set.json",
    )


settings = load_settings()
