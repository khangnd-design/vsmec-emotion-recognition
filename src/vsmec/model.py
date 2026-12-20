"""Transformer emotion classifier with CLS + Mean + Max multi-pooling head."""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel

from .config import DEFAULT_MODEL_NAME, NUM_LABELS


class MultiPoolingHead(nn.Module):
    """Concatenates CLS, masked mean, and masked max token representations (3H -> H -> C)."""

    def __init__(self, hidden_size: int, num_labels: int = NUM_LABELS, dropout: float = 0.3) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 3, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden_size, num_labels),
        )

    def forward(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).float()
        cls_repr = last_hidden_state[:, 0, :]
        mean_repr = (last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        max_repr = (last_hidden_state * mask + (1.0 - mask) * -1e9).max(dim=1).values
        fused = torch.cat([cls_repr, mean_repr, max_repr], dim=-1)
        return self.head(fused)


class TransformerEmotionClassifier(nn.Module):
    """Pre-trained Vietnamese Transformer (PhoBERT / ViSoBERT) with MultiPoolingHead."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        num_labels: int = NUM_LABELS,
        dropout: float = 0.3,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.bert = backbone if backbone is not None else AutoModel.from_pretrained(model_name)
        hidden_size = int(self.bert.config.hidden_size)
        self.pooling_head = MultiPoolingHead(
            hidden_size=hidden_size,
            num_labels=num_labels,
            dropout=dropout,
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return self.pooling_head(outputs.last_hidden_state, attention_mask)
