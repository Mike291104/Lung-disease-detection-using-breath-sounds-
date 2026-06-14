"""Bi-LSTM attention model definition and checkpoint helpers."""

from __future__ import annotations

from typing import Any


def require_torch():
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise ImportError(
            "torch is required for model inference. Install dependencies with "
            "`python3 -m pip install -r requirements.txt`."
        ) from exc
    return torch, nn


def create_lstm_attention_classifier(
    input_size: int,
    hidden_size: int,
    num_layers: int,
    num_classes: int,
    dropout_prob: float = 0.5,
):
    """Create the model architecture used in `Comp_code.ipynb`."""

    torch, nn = require_torch()

    class LSTMAttentionClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size,
                hidden_size,
                num_layers,
                batch_first=True,
                bidirectional=True,
            )
            self.dropout = nn.Dropout(dropout_prob)
            self.attention = nn.Linear(hidden_size * 2, 1)
            self.fc = nn.Linear(hidden_size * 2, num_classes)

        def forward(self, x: Any, return_attention: bool = False):
            lstm_out, _ = self.lstm(x)
            lstm_out = self.dropout(lstm_out)
            attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
            context_vector = torch.sum(attn_weights * lstm_out, dim=1)
            out = self.fc(context_vector)
            if return_attention:
                return out, attn_weights.squeeze(-1)
            return out

    return LSTMAttentionClassifier()


def extract_state_dict(checkpoint: Any) -> dict[str, Any]:
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a PyTorch state_dict or contain one")
    for key in ("state_dict", "model_state_dict", "model"):
        candidate = checkpoint.get(key)
        if isinstance(candidate, dict):
            return candidate
    return checkpoint


def validate_checkpoint_shape(state_dict: dict[str, Any], expected_num_classes: int) -> None:
    fc_weight = state_dict.get("fc.weight")
    if fc_weight is None or not hasattr(fc_weight, "shape"):
        raise ValueError("Checkpoint is missing `fc.weight`; cannot validate class count")
    actual_classes = int(fc_weight.shape[0])
    if actual_classes != expected_num_classes:
        raise ValueError(
            f"Checkpoint class count mismatch: expected {expected_num_classes}, "
            f"found {actual_classes}. Refusing to load the wrong architecture."
        )
