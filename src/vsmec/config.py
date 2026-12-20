"""Configuration and label definitions for UIT-VSMEC emotion recognition."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

LABEL_LIST: List[str] = [
    "Enjoyment",
    "Disgust",
    "Other",
    "Sadness",
    "Anger",
    "Fear",
    "Surprise",
]
NUM_LABELS: int = len(LABEL_LIST)
LABEL2ID: Dict[str, int] = {label: idx for idx, label in enumerate(LABEL_LIST)}
ID2LABEL: Dict[int, str] = {idx: label for label, idx in LABEL2ID.items()}

DEFAULT_MODEL_NAME: str = "vinai/phobert-base-v2"


@dataclass
class TrainingConfig:
    """Hyperparameters and paths matching the UIT-VSMEC experimental setup."""

    model_name: str = DEFAULT_MODEL_NAME
    data_dir: Path = Path("./data")
    output_dir: Path = Path("./output/phobert_vsmec")
    text_column: str = "Cleaned_Sentence"
    label_column: str = "Emotion"
    max_len: int = 128
    dropout: float = 0.3
    learning_rate: float = 5e-5
    batch_size: int = 16
    weight_decay: float = 0.01
    epochs: int = 10
    early_stop_patience: int = 2
    label_smoothing: float = 0.1
    grad_clip: float = 1.0
    warmup_ratio: float = 0.1
    use_class_weights: bool = False
    seed: int = 42
    use_wandb: bool = False
    wandb_project: str = "vsmec-emotion-recognition"
    wandb_entity: str | None = None
