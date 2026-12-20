# UIT-VSMEC Emotion Recognition — Data-Centric & Cost-Sensitive Learning

> **Data-centric and cost-sensitive emotion recognition for Vietnamese social media text** — systematically improves 7-class emotion classification on UIT-VSMEC using human-consensus label refinement, inverse-frequency class weighting, cleaned minority augmentation, and a `CLS + Mean + Max` multi-pooling Transformer architecture (PhoBERT / ViSoBERT).

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)

---

## Why This Exists

Vietnamese social media emotion classification on the UIT-VSMEC benchmark (6,927 sentences across 7 emotions) faces two severe data-level bottlenecks: a broad, ambiguous `Other` class (1,291 samples) that injects label noise, and heavy class imbalance where majority classes (`Enjoyment`, `Disgust`) vastly outnumber minority classes (`Fear`, `Surprise`). Instead of only swapping model architectures, this project applies a structured Data-Centric AI pipeline across four progressive experimental scenarios (KB1–KB4), backed by a full research paper, reproducible notebooks, and a modular Python training/inference CLI.

---

## Key Features

- **Four Progressive Data-Centric Scenarios (KB1–KB4):**
  - **KB1 (Original Raw Baseline):** Unmodified UIT-VSMEC 8:1:1 stratified split.
  - **KB2 (Manual Refinement via 3/4 Human Consensus):** 677 ambiguous `Other` samples reassigned by 4 independent annotators (`Enjoyment` +369, `Sadness` +176, `Disgust` +88, `Fear` +23, `Surprise` +21).
  - **KB3 (Cost-Sensitive Learning):** Inverse-frequency balanced class weights integrated into cross-entropy loss (`--use-class-weights`).
  - **KB4 (Cleaned Synthetic Augmentation):** Locked emotion-keyword synonym replacement for minority classes (`Anger`, `Fear`, `Surprise`) with manual post-filtering.
- **Multi-Pooling Transformer Head (`src/vsmec/model.py`):** Concatenates `CLS`, masked `Mean`, and masked `Max` token representations (`3H → H → 7`, `2304 → 768 → 7` for `vinai/phobert-base-v2`) with GELU activation, Dropout, Label Smoothing (`0.1`), AdamW, 10% linear warmup, and Early Stopping.
- **Reproducible Notebooks & CLI:** All 4 executed PhoBERT experiment notebooks in `notebooks/` plus modular `vsmec-train` / `vsmec-predict` CLI commands with optional Weights & Biases logging.
- **Automated Verification & CI:** Offline unit tests (`tests/test_pipeline.py`) and a leak-audit gate (`tests/test_sanitization_audit.py`) wired into GitHub Actions (`.github/workflows/ci.yml`).

---

## Experimental Results

### PhoBERT Notebooks (`notebooks/kb1`–`kb4`)

| Scenario | Notebook | Test Accuracy | Macro F1 | Weighted F1 |
| :--- | :--- | :---: | :---: | :---: |
| **KB1 — Original Raw** | `notebooks/kb1_vsmec_raw.ipynb` | `0.6840` | `0.6085` | `0.6753` |
| **KB2 — Refined `Other`** | `notebooks/kb2_vsmec_refined.ipynb` | `0.6216` | `0.5340` | `0.6143` |
| **KB3 — Cost-Sensitive** | `notebooks/kb3_vsmec_cost_sensitive.ipynb` | `0.5514` | `0.5125` | `0.5631` |
| **KB4 — Cleaned Augmented** | `notebooks/kb4_vsmec_augmented.ipynb` | **`0.7022`** | **`0.6724`** | **`0.6991`** |

### Cross-Architecture Benchmark Summary (from [Research Paper](paper/Enhancing_Emotion_Recognition_on_Vietnamese_Social_Media_via_Data_Centric_and_Cost_Sensitive_Learning.pdf), Table II)

| Model Architecture | Best Scenario | Accuracy | Weighted F1 | Macro F1 |
| :--- | :--- | :---: | :---: | :---: |
| **XGBoost** | KB3 — Weighted Cost-Sensitive | `0.7071` | **`0.7227`** | **`0.6877`** |
| **BiLSTM** | KB2 — Refined Subset | `0.6667` | `0.6600` | `0.5800` |
| **PhoBERT** (`vinai/phobert-base-v2`) | KB4 — Synthetically Augmented | `0.7022` | `0.6991` | `0.6724` |
| **ViSoBERT** | KB4 — Synthetically Augmented | **`0.7128`** | `0.7065` | `0.6447` |

---

## Tech Stack

- **Core ML / NLP:** PyTorch, HuggingFace Transformers (`4.46.3`), SentencePiece, scikit-learn
- **Data & Visualization:** Pandas, NumPy, Matplotlib, Seaborn
- **Experiment Tracking & Config:** Weights & Biases (`wandb`), `python-dotenv`
- **Testing & CI:** Pytest, GitHub Actions

---

## Quick Start

### Prerequisites

- Python `>= 3.10`
- CUDA GPU recommended for full UIT-VSMEC fine-tuning (CPU supported for smoke tests & inference)

### Installation

```bash
git clone https://github.com/khangnd-design/vsmec-emotion-recognition.git
cd vsmec-emotion-recognition

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

### Dataset Preparation

Place UIT-VSMEC splits (`train.csv`, `val.csv`, `test.csv`) in `data/` with two columns:
- `Cleaned_Sentence`: Vietnamese text sentence
- `Emotion`: one of `Enjoyment`, `Disgust`, `Other`, `Sadness`, `Anger`, `Fear`, `Surprise`

A synthetic schema-accurate fixture is included in `data/sample/` for quick local testing.

---

## Usage

### Train & Evaluate via CLI

```bash
# Baseline training (offline, no WandB required)
vsmec-train --data-dir data/sample --output-dir output/sample_run --epochs 2 --batch-size 4

# Cost-sensitive training (KB3) with inverse-frequency class weights and WandB logging
vsmec-train --data-dir data --output-dir output/phobert_kb3 --use-class-weights --wandb

# Train with ViSoBERT backbone instead of PhoBERT
vsmec-train --data-dir data --model-name uitnlp/visobert --output-dir output/visobert_run
```

### Run Inference

```bash
vsmec-predict \
  --checkpoint output/phobert_kb3/best_models/best_model.pt \
  --text "hôm nay đi chơi với bạn vui quá trời luôn"
```

### Run Tests

```bash
pytest -v
```

---

## Configuration

Copy `.env.example` to `.env` if you enable `--wandb` or run the Jupyter notebooks:

| Variable | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `WANDB_API_KEY` | Only with `--wandb` / notebooks | — | Weights & Biases API key for experiment logging |
| `WANDB_PROJECT` | No | `vsmec-emotion-recognition` | WandB project name |
| `WANDB_ENTITY` | No | `None` | Optional WandB team/user entity |

---

## Project Structure

```text
vsmec-emotion-recognition/
├── paper/
│   └── Enhancing_Emotion_Recognition_on_Vietnamese_Social_Media_via_Data_Centric_and_Cost_Sensitive_Learning.pdf
├── notebooks/
│   ├── kb1_vsmec_raw.ipynb
│   ├── kb2_vsmec_refined.ipynb
│   ├── kb3_vsmec_cost_sensitive.ipynb
│   └── kb4_vsmec_augmented.ipynb
├── src/vsmec/
│   ├── config.py          # Labels & TrainingConfig dataclass
│   ├── dataset.py         # VMSECDataset, CSV validation & class weights
│   ├── model.py           # TransformerEmotionClassifier (CLS+Mean+Max pooling)
│   ├── metrics.py         # Accuracy, Macro/Weighted F1 & confusion matrix plotting
│   ├── train.py           # vsmec-train CLI
│   └── predict.py         # vsmec-predict CLI
├── data/sample/           # Synthetic schema-accurate train/val/test fixtures
├── tests/                 # Offline pipeline unit tests & leak-audit gate
├── .github/workflows/ci.yml
├── pyproject.toml
├── requirements.txt
└── .env.example
```

---

## Citation

If you reference the methodology or results, please cite the accompanying study:

> Nguyen Duy Khang, Pham Le Thien Dan, Mai Tran Hao, and Tran Khoi Nguyen. *"Enhancing Emotion Recognition on Vietnamese Social Media via Data-Centric and Cost-Sensitive Learning."* Department of Artificial Intelligence, FPT University, Ho Chi Minh City, Viet Nam (2026).

---

## License

This project is licensed under the [MIT License](LICENSE).
