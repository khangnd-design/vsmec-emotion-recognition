"""Dataset loading, validation, and class-weight computation for UIT-VSMEC."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import Dataset

from .config import LABEL2ID, NUM_LABELS


def load_split_dataframe(
    csv_path: Path,
    text_column: str = "Cleaned_Sentence",
    label_column: str = "Emotion",
) -> pd.DataFrame:
    """Load and validate a UIT-VSMEC split CSV file."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset split not found: {path}")

    df = pd.read_csv(path)
    missing_cols = {text_column, label_column} - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Missing required column(s) {sorted(missing_cols)} in {path}. "
            f"Found columns: {list(df.columns)}"
        )

    unknown_labels = set(df[label_column].dropna().unique()) - set(LABEL2ID.keys())
    if unknown_labels:
        raise ValueError(
            f"Unknown emotion label(s) {sorted(unknown_labels)} in {path}. "
            f"Expected subset of: {list(LABEL2ID.keys())}"
        )

    if df[label_column].isna().any():
        raise ValueError(f"Null labels detected in {path} column '{label_column}'.")

    return df


def compute_balanced_class_weights(labels: Sequence[int], num_labels: int = NUM_LABELS) -> torch.Tensor:
    """Compute inverse-frequency balanced class weights (Scenario KB3: Cost-Sensitive Learning)."""
    y = np.asarray(labels, dtype=np.int64)
    present_classes = np.unique(y)
    if len(present_classes) == 0:
        raise ValueError("Cannot compute class weights from an empty label sequence.")

    computed = compute_class_weight(
        class_weight="balanced",
        classes=present_classes,
        y=y,
    )
    weights = np.ones(num_labels, dtype=np.float32)
    for cls_idx, weight in zip(present_classes, computed):
        weights[int(cls_idx)] = float(weight)
    return torch.tensor(weights, dtype=torch.float32)


class VMSECDataset(Dataset):
    """PyTorch Dataset wrapping Vietnamese social media sentences and emotion labels."""

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: Any,
        max_len: int = 128,
        text_column: str = "Cleaned_Sentence",
        label_column: str = "Emotion",
    ) -> None:
        self.texts = df[text_column].fillna("").astype(str).tolist()
        self.labels = [LABEL2ID[label] for label in df[label_column].tolist()]
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }
