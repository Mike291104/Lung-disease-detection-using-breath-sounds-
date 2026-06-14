"""OpenAI-backed and local fallback report generation."""

from __future__ import annotations

import json
import os
from typing import Any, Optional

from .config import RAGConfig
from .schemas import DiagnosisReport, EvidenceChunk, PredictionResult


DISCLAIMER = (
    "This output is decision support for education and triage only. It is not a "
    "medical diagnosis and must not replace evaluation by a licensed clinician."
)


SYMPTOM_HINTS = {
    "Asthma": ["wheezing", "chest tightness", "cough", "shortness of breath"],
    "Bronchiectasis": ["chronic cough", "sputum production", "recurrent chest infections"],
    "Bronchiolitis": ["cough", "wheezing", "fast or difficult breathing"],
    "COPD": ["wheezing", "chronic cough", "mucus production", "shortness of breath"],
    "Healthy": ["no disease-specific symptom pattern inferred from the model output"],
    "LRTI": ["cough", "fever", "breathlessness", "chest discomfort"],
    "Pneumonia": ["fever", "cough", "chest pain", "shortness of breath"],
    "URTI": ["runny nose", "sore throat", "cough", "nasal congestion"],
}


NEXT_STEPS = {
    "Asthma": "Consult a clinician or pulmonologist and consider spirometry or peak-flow testing, especially if wheeze or breathlessness is present.",
    "Bronchiectasis": "Consult a pulmonologist; clinical evaluation may include chest imaging, sputum testing, and airway-clearance planning.",
    "Bronchiolitis": "Seek clinical review, especially for infants, older adults, or anyone with fast breathing, poor feeding, low oxygen, or worsening distress.",
    "COPD": "Consult a pulmonologist and consider spirometry testing to assess airflow obstruction and guide management.",
    "Healthy": "If symptoms are present or persistent, consult a clinician despite the low-risk model output.",
    "LRTI": "Consult a clinician for assessment; urgent care is appropriate for breathing difficulty, persistent fever, chest pain, or low oxygen.",
    "Pneumonia": "Seek prompt clinical evaluation; clinicians may consider examination, pulse oximetry, chest imaging, and infection testing.",
    "URTI": "Use supportive care for mild symptoms and contact a clinician if symptoms worsen, breathing becomes difficult, or fever persists.",
}


def generate_report(
    prediction: PredictionResult,
    evidence: list[EvidenceChunk],
    config: Optional[RAGConfig] = None,
) -> DiagnosisReport:
    config = config or RAGConfig()
    if config.use_openai_generation and os.getenv("OPENAI_API_KEY"):
        try:
            return _generate_openai_report(prediction, evidence, config)
        except Exception:
            return build_local_report(prediction, evidence, generated_by="local-template-after-openai-fallback")
    return build_local_report(prediction, evidence)


def build_local_report(
    prediction: PredictionResult,
    evidence: list[EvidenceChunk],
    generated_by: str = "local-template",
) -> DiagnosisReport:
    features = important_feature_sentences(prediction)
    symptoms = SYMPTOM_HINTS.get(prediction.predicted_disease, [])
    next_step = NEXT_STEPS.get(
        prediction.predicted_disease,
        "Consult a qualified clinician for correlation with symptoms, examination, and standard diagnostic testing.",
    )
    citations = ", ".join(_citation_label(item, index) for index, item in enumerate(evidence, start=1))
    narrative = (
        f"The model predicts {prediction.predicted_disease} with "
        f"{prediction.confidence:.0%} confidence. The retrieved evidence ({citations}) "
        f"should be interpreted as contextual support, not confirmation of disease."
    )
    return DiagnosisReport(
        prediction=prediction.predicted_disease,
        confidence=prediction.confidence,
        important_audio_features=features,
        possible_symptoms=symptoms,
        retrieved_evidence=evidence,
        recommended_next_step=next_step,
        disclaimer=DISCLAIMER,
        narrative=narrative,
        generated_by=generated_by,
    )


def important_feature_sentences(prediction: PredictionResult) -> list[str]:
    features = prediction.audio_features
    sentences = [
        f"Duration analyzed: {features.get('duration_seconds', 0)} seconds across {features.get('segment_count', 0)} segment(s).",
        f"RMS energy: {features.get('rms_energy', 0)} with peak amplitude {features.get('peak_amplitude', 0)}.",
        f"Estimated dominant frequency: {features.get('dominant_frequency_hz', 0)} Hz.",
    ]
    attention = prediction.attention_summary
    top_indices = attention.get("top_mfcc_indices") or []
    if top_indices:
        sentences.append(f"Highest attention MFCC coefficient positions: {', '.join(map(str, top_indices))}.")
    return sentences


def _generate_openai_report(
    prediction: PredictionResult,
    evidence: list[EvidenceChunk],
    config: RAGConfig,
) -> DiagnosisReport:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError(
            "openai is required for generated reports. Install dependencies with "
            "`python3 -m pip install -r requirements.txt`."
        ) from exc

    client = OpenAI()
    input_payload = {
        "prediction": {
            "disease": prediction.predicted_disease,
            "confidence": prediction.confidence,
            "audio_features": prediction.audio_features,
            "attention_summary": prediction.attention_summary,
            "class_probabilities": prediction.class_probabilities,
        },
        "evidence": [
            {
                "id": index,
                "disease": item.disease,
                "source_title": item.source_title,
                "source_url": item.source_url,
                "source_type": item.source_type,
                "text": item.text,
            }
            for index, item in enumerate(evidence, start=1)
        ],
        "required_disclaimer": DISCLAIMER,
    }
    instructions = (
        "You generate cautious clinical decision-support summaries for a student "
        "lung-sound classifier demo. Return JSON only with keys: "
        "important_audio_features, possible_symptoms, recommended_next_step, narrative. "
        "Do not claim a definitive diagnosis. Cite evidence by source title or URL in "
        "the narrative. Always preserve the required disclaimer concept."
    )
    response = client.responses.create(
        model=config.generation_model,
        instructions=instructions,
        input=json.dumps(input_payload),
    )
    parsed = _parse_json_response(response.output_text)
    if not parsed:
        raise ValueError("OpenAI report was not valid JSON")

    return DiagnosisReport(
        prediction=prediction.predicted_disease,
        confidence=prediction.confidence,
        important_audio_features=_string_list(parsed.get("important_audio_features")),
        possible_symptoms=_string_list(parsed.get("possible_symptoms")),
        retrieved_evidence=evidence,
        recommended_next_step=str(parsed.get("recommended_next_step") or NEXT_STEPS.get(prediction.predicted_disease, "")),
        disclaimer=DISCLAIMER,
        narrative=str(parsed.get("narrative") or ""),
        generated_by=f"openai:{config.generation_model}",
    )


def _parse_json_response(text: str) -> Optional[dict[str, Any]]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if stripped.lower().startswith("json"):
            stripped = stripped[4:].strip()
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if value:
        return [str(value)]
    return []


def _citation_label(item: EvidenceChunk, index: int) -> str:
    if item.source_title:
        return f"{index}. {item.source_title}"
    return f"{index}. {item.source_url}"
