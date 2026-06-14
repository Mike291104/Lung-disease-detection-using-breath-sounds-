"""Public data structures used by prediction, retrieval, and reporting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SegmentPrediction:
    segment_index: int
    predicted_disease: str
    confidence: float


@dataclass(frozen=True)
class PredictionResult:
    predicted_disease: str
    confidence: float
    class_probabilities: dict[str, float]
    segment_predictions: list[SegmentPrediction]
    audio_features: dict[str, Any]
    attention_summary: dict[str, Any]
    model_checkpoint: str
    waveform_preview: list[float] = field(default_factory=list)
    mfcc_preview: list[list[float]] = field(default_factory=list)


@dataclass(frozen=True)
class EvidenceChunk:
    disease: str
    source_title: str
    source_url: str
    source_type: str
    text: str
    similarity_score: float = 0.0
    chunk_id: str = ""


@dataclass(frozen=True)
class DiagnosisReport:
    prediction: str
    confidence: float
    important_audio_features: list[str]
    possible_symptoms: list[str]
    retrieved_evidence: list[EvidenceChunk]
    recommended_next_step: str
    disclaimer: str
    narrative: str = ""
    generated_by: str = "local-template"
