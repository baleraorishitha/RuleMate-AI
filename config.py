"""Shared settings for RuleMate AI."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
PDF_PATH = ROOT / "data" / "KLH_Document.pdf"
DB_PATH = ROOT / "chroma_db"
COLLECTION = "academic_rules"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
# bge models expect this prefix on questions (not on passages).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# If one model is busy, retired or over quota, the next one is tried.
DEFAULT_GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-flash-latest",
    "gemini-3.5-flash-lite",
]
# Best first. In our tests the smallest model (20b) sometimes left out conditions.
DEFAULT_GROQ_MODELS = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]


def _setting(name: str) -> str:
    """Read .env every time, so a new key works without a restart."""
    load_dotenv(ROOT / ".env", override=True)
    return (os.getenv(name) or "").strip().strip("\"'")


def _models(name: str, defaults: list[str]) -> list[str]:
    chosen = _setting(name)
    return ([chosen] if chosen else []) + [m for m in defaults if m != chosen]


def gemini_api_key() -> str:
    return _setting("GEMINI_API_KEY")


def groq_api_key() -> str:
    return _setting("GROQ_API_KEY")


def gemini_models() -> list[str]:
    return _models("GEMINI_MODEL", DEFAULT_GEMINI_MODELS)


def groq_models() -> list[str]:
    return _models("GROQ_MODEL", DEFAULT_GROQ_MODELS)


def load_local_model(factory, name: str):
    """Load a Hugging Face model from the local cache; download it the first time."""
    try:
        return factory(name, local_files_only=True)
    except Exception:
        return factory(name)
