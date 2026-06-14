"""Configuration defaults for the lung sound RAG application."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent
DEFAULT_KNOWLEDGE_BASE = REPO_ROOT / "data" / "medical_knowledge_base.json"
DEFAULT_CHECKPOINT = REPO_ROOT / "best_model_fold_6.pth"
DEFAULT_INDEX_CACHE = REPO_ROOT / ".rag_index" / "openai_embeddings.json"

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv(REPO_ROOT / ".env")


CLASS_LABELS = [
    "Asthma",
    "Bronchiectasis",
    "Bronchiolitis",
    "COPD",
    "Healthy",
    "LRTI",
    "Pneumonia",
    "URTI",
]


@dataclass(frozen=True)
class ModelConfig:
    checkpoint_path: Path = DEFAULT_CHECKPOINT
    class_labels: tuple[str, ...] = tuple(CLASS_LABELS)
    input_size: int = 75
    n_mfcc: int = 75
    hidden_size: int = 128
    num_layers: int = 3
    dropout_prob: float = 0.5
    device: str = "auto"


@dataclass(frozen=True)
class AudioConfig:
    target_sample_rate: int = 1000
    segment_duration_seconds: float = 5.0
    n_mfcc: int = 75
    fmin_hz: int = 0
    fmax_hz: int = 500
    n_fft: int = 256
    hop_length: int = 128
    target_frames: int = 75
    min_partial_segment_coverage: float = 0.5


@dataclass(frozen=True)
class RAGConfig:
    knowledge_base_path: Path = DEFAULT_KNOWLEDGE_BASE
    index_cache_path: Path = DEFAULT_INDEX_CACHE
    embedding_model: str = "text-embedding-3-small"
    generation_model: str = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")
    use_openai_embeddings: bool = True
    use_openai_generation: bool = True
    top_k: int = 5


@dataclass(frozen=True)
class AppConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)
