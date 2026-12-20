"""Reproducible CLI training & evaluation script for UIT-VSMEC emotion recognition."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from dotenv import load_dotenv
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from .config import DEFAULT_MODEL_NAME, TrainingConfig
from .dataset import VMSECDataset, compute_balanced_class_weights, load_split_dataframe
from .metrics import compute_metrics, format_classification_report, save_confusion_matrix
from .model import TransformerEmotionClassifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: object | None = None,
    grad_clip: float = 1.0,
) -> Tuple[float, Dict[str, float], list[int], list[int]]:
    """Run one training or evaluation epoch."""
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    all_labels: list[int] = []
    all_preds: list[int] = []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            total_loss += float(loss.item()) * len(labels)
            preds = logits.argmax(dim=-1).detach().cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.detach().cpu().tolist())

    avg_loss = total_loss / max(len(all_labels), 1)
    metrics = compute_metrics(all_labels, all_preds)
    return avg_loss, metrics, all_labels, all_preds


def train_and_evaluate(cfg: TrainingConfig) -> Dict[str, float]:
    """Execute full train/val/test pipeline and save best model + evaluation artifacts."""
    load_dotenv()
    set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s | Model: %s", device, cfg.model_name)

    output_dir = Path(cfg.output_dir)
    best_dir = output_dir / "best_models"
    conf_dir = output_dir / "confusion_matrices"
    best_dir.mkdir(parents=True, exist_ok=True)
    conf_dir.mkdir(parents=True, exist_ok=True)

    train_df = load_split_dataframe(cfg.data_dir / "train.csv", cfg.text_column, cfg.label_column)
    val_df = load_split_dataframe(cfg.data_dir / "val.csv", cfg.text_column, cfg.label_column)
    test_df = load_split_dataframe(cfg.data_dir / "test.csv", cfg.text_column, cfg.label_column)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    train_ds = VMSECDataset(train_df, tokenizer, cfg.max_len, cfg.text_column, cfg.label_column)
    val_ds = VMSECDataset(val_df, tokenizer, cfg.max_len, cfg.text_column, cfg.label_column)
    test_ds = VMSECDataset(test_df, tokenizer, cfg.max_len, cfg.text_column, cfg.label_column)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    model = TransformerEmotionClassifier(model_name=cfg.model_name, dropout=cfg.dropout).to(device)

    class_weights = None
    if cfg.use_class_weights:
        class_weights = compute_balanced_class_weights(train_ds.labels).to(device)
        logger.info("Enabled cost-sensitive class weights: %s", class_weights.cpu().numpy().round(3).tolist())

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=cfg.label_smoothing)
    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    total_steps = max(len(train_loader) * cfg.epochs, 1)
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    wandb_run = None
    if cfg.use_wandb:
        api_key = os.getenv("WANDB_API_KEY")
        if not api_key:
            raise EnvironmentError("WANDB_API_KEY is not set. Add it to .env or pass --no-wandb.")
        import wandb

        wandb.login(key=api_key, relogin=True)
        wandb_run = wandb.init(
            project=cfg.wandb_project,
            entity=cfg.wandb_entity,
            config={
                "model_name": cfg.model_name,
                "learning_rate": cfg.learning_rate,
                "batch_size": cfg.batch_size,
                "weight_decay": cfg.weight_decay,
                "epochs": cfg.epochs,
                "use_class_weights": cfg.use_class_weights,
            },
        )

    best_val_f1 = -1.0
    patience_counter = 0
    best_model_path = best_dir / "best_model.pt"

    for epoch in range(1, cfg.epochs + 1):
        train_loss, train_m, _, _ = run_epoch(
            model, train_loader, criterion, device, optimizer, scheduler, cfg.grad_clip
        )
        val_loss, val_m, _, _ = run_epoch(model, val_loader, criterion, device)

        logger.info(
            "Epoch %d/%d | train_loss=%.4f w_f1=%.4f | val_loss=%.4f w_f1=%.4f macro_f1=%.4f",
            epoch,
            cfg.epochs,
            train_loss,
            train_m["weighted_f1"],
            val_loss,
            val_m["weighted_f1"],
            val_m["macro_f1"],
        )

        if wandb_run is not None:
            wandb_run.log({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **val_m})

        if val_m["weighted_f1"] > best_val_f1:
            best_val_f1 = val_m["weighted_f1"]
            patience_counter = 0
            torch.save(
                {"model_state_dict": model.state_dict(), "model_name": cfg.model_name},
                best_model_path,
            )
            logger.info("Saved new best checkpoint -> %s (val weighted_f1=%.4f)", best_model_path, best_val_f1)
        else:
            patience_counter += 1
            if patience_counter >= cfg.early_stop_patience:
                logger.info("Early stopping triggered after %d epochs without improvement.", patience_counter)
                break

    checkpoint = torch.load(best_model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_m, y_true, y_pred = run_epoch(model, test_loader, criterion, device)

    logger.info("Test Results: %s", json.dumps({"loss": round(test_loss, 4), **test_m}, indent=2))
    logger.info("\n%s", format_classification_report(y_true, y_pred))

    cm_path = save_confusion_matrix(y_true, y_pred, conf_dir / "test_confusion_matrix.png")
    metrics_path = output_dir / "test_metrics.json"
    metrics_path.write_text(json.dumps({"loss": test_loss, **test_m}, indent=2), encoding="utf-8")
    logger.info("Saved confusion matrix -> %s | metrics -> %s", cm_path, metrics_path)

    if wandb_run is not None:
        wandb_run.finish()

    return test_m


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train PhoBERT/ViSoBERT on UIT-VSMEC emotion classification.")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"), help="Directory containing train.csv, val.csv, test.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("./output/phobert_vsmec"), help="Output directory for checkpoints and metrics")
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME, help="HuggingFace backbone (e.g. vinai/phobert-base-v2 or uitnlp/visobert)")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--use-class-weights", action="store_true", help="Enable inverse-frequency class weights (KB3)")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging (requires WANDB_API_KEY in .env)")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = TrainingConfig(
        model_name=args.model_name,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        max_len=args.max_len,
        use_class_weights=args.use_class_weights,
        use_wandb=args.wandb,
        seed=args.seed,
    )
    train_and_evaluate(cfg)


if __name__ == "__main__":
    main()
