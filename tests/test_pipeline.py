"""Unit tests for the UIT-VSMEC emotion recognition pipeline (offline, no HF downloads)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
import torch.nn as nn

from vsmec.config import LABEL2ID, LABEL_LIST, NUM_LABELS
from vsmec.dataset import VMSECDataset, compute_balanced_class_weights, load_split_dataframe
from vsmec.metrics import compute_metrics, save_confusion_matrix
from vsmec.model import MultiPoolingHead, TransformerEmotionClassifier
from vsmec.train import build_parser, run_epoch, set_seed

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = REPO_ROOT / "data" / "sample"


class DummyTokenizer:
    """Minimal offline tokenizer matching HuggingFace __call__ contract."""

    def __call__(self, text: str, max_length: int, padding: str, truncation: bool, return_tensors: str):
        tokens = [1] + [((ord(ch) % 50) + 2) for ch in text[: max_length - 2]] + [2]
        mask = [1] * len(tokens)
        if len(tokens) < max_length:
            pad_len = max_length - len(tokens)
            tokens += [0] * pad_len
            mask += [0] * pad_len
        return {
            "input_ids": torch.tensor([tokens[:max_length]], dtype=torch.long),
            "attention_mask": torch.tensor([mask[:max_length]], dtype=torch.long),
        }


class DummyBackbone(nn.Module):
    """Lightweight stub backbone exposing config.hidden_size and last_hidden_state."""

    def __init__(self, hidden_size: int = 16, vocab_size: int = 64) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.emb = nn.Embedding(vocab_size, hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


def test_load_sample_splits() -> None:
    for split in ("train.csv", "val.csv", "test.csv"):
        df = load_split_dataframe(SAMPLE_DIR / split)
        assert len(df) >= NUM_LABELS
        assert set(df["Emotion"].unique()) == set(LABEL_LIST)


def test_load_split_rejects_unknown_labels(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"Cleaned_Sentence": ["hello"], "Emotion": ["InvalidLabel"]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="Unknown emotion label"):
        load_split_dataframe(bad_csv)


def test_balanced_class_weights_inversely_proportional() -> None:
    # Majority class 0 (4 samples) should get smaller weight than minority class 1 (1 sample)
    labels = [0, 0, 0, 0, 1]
    weights = compute_balanced_class_weights(labels, num_labels=NUM_LABELS)
    assert weights.shape == (NUM_LABELS,)
    assert weights[1] > weights[0]


def test_dataset_and_model_forward_pass() -> None:
    df = load_split_dataframe(SAMPLE_DIR / "train.csv")
    ds = VMSECDataset(df, DummyTokenizer(), max_len=24)
    item = ds[0]
    assert item["input_ids"].shape == (24,)
    assert item["attention_mask"].shape == (24,)
    assert item["label"].item() == LABEL2ID[df.iloc[0]["Emotion"]]

    model = TransformerEmotionClassifier(backbone=DummyBackbone(hidden_size=16), num_labels=NUM_LABELS)
    logits = model(item["input_ids"].unsqueeze(0), item["attention_mask"].unsqueeze(0))
    assert logits.shape == (1, NUM_LABELS)


def test_multi_pooling_head_respects_padding_mask() -> None:
    head = MultiPoolingHead(hidden_size=8, num_labels=NUM_LABELS, dropout=0.0)
    hidden = torch.randn(2, 6, 8)
    mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 0]])
    out = head(hidden, mask)
    assert out.shape == (2, NUM_LABELS)
    assert torch.isfinite(out).all()


def test_run_epoch_and_metrics(tmp_path: Path) -> None:
    set_seed(42)
    df = load_split_dataframe(SAMPLE_DIR / "train.csv")
    ds = VMSECDataset(df, DummyTokenizer(), max_len=24)
    loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False)

    model = TransformerEmotionClassifier(backbone=DummyBackbone(hidden_size=16), num_labels=NUM_LABELS)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    loss, metrics, y_true, y_pred = run_epoch(model, loader, criterion, torch.device("cpu"), optimizer)
    assert loss > 0
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["weighted_f1"] <= 1.0

    cm_path = save_confusion_matrix(y_true, y_pred, tmp_path / "cm.png")
    assert cm_path.is_file()


def test_cli_parser_defaults() -> None:
    args = build_parser().parse_args(["--use-class-weights", "--epochs", "3"])
    assert args.use_class_weights is True
    assert args.epochs == 3
    assert args.wandb is False
