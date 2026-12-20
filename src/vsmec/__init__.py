"""Data-centric & cost-sensitive Vietnamese emotion recognition on UIT-VSMEC."""

from .config import ID2LABEL, LABEL2ID, LABEL_LIST, TrainingConfig
from .dataset import VMSECDataset, compute_balanced_class_weights, load_split_dataframe
from .metrics import compute_metrics, save_confusion_matrix
from .model import MultiPoolingHead, TransformerEmotionClassifier

__all__ = [
    "ID2LABEL",
    "LABEL2ID",
    "LABEL_LIST",
    "MultiPoolingHead",
    "TrainingConfig",
    "TransformerEmotionClassifier",
    "VMSECDataset",
    "compute_balanced_class_weights",
    "compute_metrics",
    "load_split_dataframe",
    "save_confusion_matrix",
]
