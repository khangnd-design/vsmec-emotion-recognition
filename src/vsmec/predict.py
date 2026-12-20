"""CLI inference script for trained UIT-VSMEC emotion recognition checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .config import DEFAULT_MODEL_NAME, ID2LABEL
from .model import TransformerEmotionClassifier


def predict_text(
    text: str,
    checkpoint_path: Path,
    model_name: str | None = None,
    max_len: int = 128,
) -> dict:
    """Predict emotion label and probabilities for a single Vietnamese sentence."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    resolved_model_name = model_name or ckpt.get("model_name", DEFAULT_MODEL_NAME)

    tokenizer = AutoTokenizer.from_pretrained(resolved_model_name)
    model = TransformerEmotionClassifier(model_name=resolved_model_name).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    enc = tokenizer(
        text,
        max_length=max_len,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(
            input_ids=enc["input_ids"].to(device),
            attention_mask=enc["attention_mask"].to(device),
        )
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().tolist()

    pred_id = int(torch.argmax(logits, dim=-1).item())
    return {
        "text": text,
        "predicted_emotion": ID2LABEL[pred_id],
        "confidence": round(probs[pred_id], 4),
        "probabilities": {ID2LABEL[i]: round(p, 4) for i, p in enumerate(probs)},
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict Vietnamese social media emotion from a checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to best_model.pt checkpoint")
    parser.add_argument("--text", type=str, required=True, help="Vietnamese input sentence")
    parser.add_argument("--model-name", type=str, default=None, help="Optional backbone override")
    parser.add_argument("--max-len", type=int, default=128)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    result = predict_text(args.text, args.checkpoint, args.model_name, args.max_len)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
