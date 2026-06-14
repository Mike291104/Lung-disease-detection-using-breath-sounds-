"""Command-line prediction entrypoint.

Usage:
    python -m lung_rag_diagnosis.predict path/to/audio.wav --json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .config import ModelConfig, RAGConfig
from .predictor import LungSoundPredictor
from .rag import EvidenceRetriever, build_retrieval_query
from .report import generate_report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Predict lung disease from a respiratory sound file.")
    parser.add_argument("audio_path", type=Path, help="Path to a WAV/MP3/FLAC audio recording.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ModelConfig().checkpoint_path,
        help="Path to the trained PyTorch checkpoint.",
    )
    parser.add_argument(
        "--knowledge-base",
        type=Path,
        default=RAGConfig().knowledge_base_path,
        help="Path to the curated medical knowledge base JSON.",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    parser.add_argument(
        "--include-previews",
        action="store_true",
        help="Include waveform and MFCC preview arrays in JSON output.",
    )
    parser.add_argument(
        "--no-openai",
        action="store_true",
        help="Use local lexical retrieval and local report templates only.",
    )
    args = parser.parse_args(argv)

    model_config = ModelConfig(checkpoint_path=args.checkpoint)
    rag_config = RAGConfig(
        knowledge_base_path=args.knowledge_base,
        use_openai_embeddings=not args.no_openai,
        use_openai_generation=not args.no_openai,
    )

    predictor = LungSoundPredictor(model_config=model_config)
    prediction = predictor.predict_file(args.audio_path)
    retriever = EvidenceRetriever(config=rag_config)
    evidence = retriever.search(
        build_retrieval_query(prediction),
        predicted_disease=prediction.predicted_disease,
    )
    report = generate_report(prediction, evidence, config=rag_config)

    prediction_payload = asdict(prediction)
    if not args.include_previews:
        prediction_payload.pop("waveform_preview", None)
        prediction_payload.pop("mfcc_preview", None)

    payload = {
        "prediction": prediction_payload,
        "evidence": [asdict(item) for item in evidence],
        "report": asdict(report),
        "retrieval_mode": retriever.last_mode,
    }

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Prediction: {prediction.predicted_disease} ({prediction.confidence:.1%})")
        print(f"Retrieval mode: {retriever.last_mode}")
        print(report.narrative)
        print(f"Next step: {report.recommended_next_step}")
        print(report.disclaimer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
