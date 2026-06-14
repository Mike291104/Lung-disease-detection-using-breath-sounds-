"""Prediction wrapper for lung sound inference."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

from .audio import (
    AudioPreprocessConfig,
    compute_audio_features,
    downsample_preview,
    matrix_preview,
    preprocess_audio_file,
)
from .config import AudioConfig, ModelConfig
from .model import (
    create_lstm_attention_classifier,
    extract_state_dict,
    require_torch,
    validate_checkpoint_shape,
)
from .schemas import PredictionResult, SegmentPrediction


class LungSoundPredictor:
    """Load the trained model and run segment-level lung sound predictions."""

    def __init__(
        self,
        model_config: Optional[ModelConfig] = None,
        audio_config: Optional[Union[AudioConfig, AudioPreprocessConfig]] = None,
    ) -> None:
        self.model_config = model_config or ModelConfig()
        if audio_config is None:
            self.audio_config = AudioPreprocessConfig()
        elif isinstance(audio_config, AudioPreprocessConfig):
            self.audio_config = audio_config
        else:
            self.audio_config = AudioPreprocessConfig(
                target_sample_rate=audio_config.target_sample_rate,
                segment_duration_seconds=audio_config.segment_duration_seconds,
                n_mfcc=audio_config.n_mfcc,
                fmin_hz=audio_config.fmin_hz,
                fmax_hz=audio_config.fmax_hz,
                n_fft=audio_config.n_fft,
                hop_length=audio_config.hop_length,
                target_frames=audio_config.target_frames,
                min_partial_segment_coverage=audio_config.min_partial_segment_coverage,
            )
        self._model = None
        self._device = None

    @property
    def class_labels(self) -> tuple[str, ...]:
        return self.model_config.class_labels

    def load_model(self):
        torch, _ = require_torch()
        checkpoint_path = Path(self.model_config.checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

        if self.model_config.device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = self.model_config.device

        checkpoint = torch.load(str(checkpoint_path), map_location=device)
        state_dict = extract_state_dict(checkpoint)
        validate_checkpoint_shape(state_dict, expected_num_classes=len(self.class_labels))

        model = create_lstm_attention_classifier(
            input_size=self.model_config.input_size,
            hidden_size=self.model_config.hidden_size,
            num_layers=self.model_config.num_layers,
            num_classes=len(self.class_labels),
            dropout_prob=self.model_config.dropout_prob,
        )
        model.load_state_dict(state_dict, strict=True)
        model.to(device)
        model.eval()
        self._model = model
        self._device = device
        return model

    def predict_file(self, audio_path: Union[str, Path]) -> PredictionResult:
        torch, _ = require_torch()
        model = self._model or self.load_model()
        device = self._device or "cpu"

        mfcc_segments, waveform, sample_rate = preprocess_audio_file(audio_path, self.audio_config)
        inputs = torch.tensor(mfcc_segments, dtype=torch.float32).to(device)

        with torch.no_grad():
            logits, attention = model(inputs, return_attention=True)
            probabilities = torch.softmax(logits, dim=1)

        segment_probs = probabilities.detach().cpu().numpy()
        mean_probs = segment_probs.mean(axis=0)
        best_index = int(mean_probs.argmax())
        class_probabilities = {
            label: float(mean_probs[index]) for index, label in enumerate(self.class_labels)
        }

        segment_predictions = []
        for segment_index, probs in enumerate(segment_probs):
            segment_best = int(probs.argmax())
            segment_predictions.append(
                SegmentPrediction(
                    segment_index=segment_index,
                    predicted_disease=self.class_labels[segment_best],
                    confidence=float(probs[segment_best]),
                )
            )

        audio_features = compute_audio_features(
            waveform,
            sample_rate=sample_rate,
            mfcc_segments=mfcc_segments,
        )
        attention_summary = summarize_attention(attention.detach().cpu().numpy())

        return PredictionResult(
            predicted_disease=self.class_labels[best_index],
            confidence=float(mean_probs[best_index]),
            class_probabilities=class_probabilities,
            segment_predictions=segment_predictions,
            audio_features=audio_features,
            attention_summary=attention_summary,
            model_checkpoint=str(self.model_config.checkpoint_path),
            waveform_preview=downsample_preview(waveform),
            mfcc_preview=matrix_preview(mfcc_segments),
        )


def summarize_attention(attention_weights: Sequence[Sequence[float]]) -> dict[str, object]:
    """Summarize attention over the MFCC sequence axis."""

    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("numpy is required to summarize attention weights.") from exc

    weights = np.asarray(attention_weights, dtype=np.float32)
    if weights.size == 0:
        return {
            "top_mfcc_indices": [],
            "peak_attention": 0.0,
            "mean_attention": 0.0,
            "explanation": "No attention weights were produced.",
        }
    if weights.ndim == 1:
        mean_attention = weights
    else:
        mean_attention = weights.mean(axis=0)

    top_indices = np.argsort(mean_attention)[-5:][::-1]
    top_indices_list = [int(index) for index in top_indices]
    peak = float(mean_attention[top_indices[0]]) if len(top_indices) else 0.0
    mean = float(mean_attention.mean())
    return {
        "top_mfcc_indices": top_indices_list,
        "peak_attention": round(peak, 5),
        "mean_attention": round(mean, 5),
        "explanation": (
            "The model placed the strongest attention on these MFCC coefficient "
            "positions while combining segment-level evidence."
        ),
    }
