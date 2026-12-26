# UIT-VSMEC Emotion Recognition — Data-Centric & Cost-Sensitive Learning

> **Data-centric and cost-sensitive emotion recognition for Vietnamese social media text** — systematically improves 7-class emotion classification on UIT-VSMEC using human-consensus label refinement, inverse-frequency class weighting, cleaned minority augmentation, and a `CLS + Mean + Max` multi-pooling Transformer architecture (PhoBERT / ViSoBERT).

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)

---

## Why This Exists

Vietnamese social media emotion classification on the **UIT-VSMEC** benchmark (Ho et al., PACLING 2019 — 6,927 sentences across 7 emotions) faces two severe data-level bottlenecks: a broad, ambiguous `Other` class (1,291 samples) that injects label noise, and heavy class imbalance where majority classes (`Enjoyment`, `Disgust`) vastly outnumber minority classes (`Fear`, `Surprise`).

Instead of treating the benchmark as a black-box architecture race, this repository implements a **Data-Centric AI + Cost-Sensitive Learning + Hybrid Multi-Pooling** improvement pipeline over the original UIT-VSMEC baselines, backed by a 6-page research paper, 4 reproducible experiment notebooks (`KB1`–`KB4`), and a modular Python CLI.

---

## Methodological Improvements Over the Original Paper

| Component | Original UIT-VSMEC Baseline (Ho et al., 2019) | Our Improvement |
| :--- | :--- | :--- |
| **Label Quality (`Other` class)** | Raw 1,291 noisy `Other` samples kept unchanged | **KB2 — 3/4 Human Consensus:** 4 annotators reviewed `Other`; 677 ambiguous samples reassigned (`Enjoyment` +369, `Sadness` +176, `Disgust` +88, `Fear` +23, `Surprise` +21; `Other` reduced 1,291 → 614). |
| **Class Imbalance Loss** | Standard unweighted Cross-Entropy | **KB3 — Cost-Sensitive Loss:** Inverse-frequency balanced weights $w_c = \frac{N}{C \cdot N_c}$ combined with Label Smoothing ($\varepsilon = 0.1$) in multi-class Cross-Entropy (`--use-class-weights`). |
| **Minority Augmentation** | None | **KB4 — Cleaned Synthetic Augmentation:** Emotion-keyword-locked synonym replacement for minority classes (`Anger`, `Fear`, `Surprise`) with manual post-filtering (applied **only to train split**; val/test untouched to prevent leakage). |
| **Transformer Classification Head** | Standard `[CLS]` token linear classifier | **Hybrid Multi-Pooling (`src/vsmec/model.py`):** Concatenates `CLS`, masked `Mean`, and masked `Max` token states: $h_{\text{fused}} = [h_{\text{CLS}} \,\|\, h_{\text{mean}} \,\|\, h_{\text{max}}] \in \mathbb{R}^{3H} \to \mathbb{R}^{H} \text{ (GELU, Dropout)} \to \mathbb{R}^{7}$. |
| **Optimization & Regularization** | Fixed LR / basic fine-tuning | Grid-searched AdamW ($\eta \in \{2\text{e-}5, 3\text{e-}5, 5\text{e-}5\}$, weight decay $\in \{0.01, 0.1\}$), 10% linear warmup, gradient clipping (`1.0`), and Early Stopping on validation Macro F1 (`patience=2`). |

### Label Distribution Shift (Paper Table I)

| Emotion Label | Original (KB1) | Refined (KB2 / KB3 / KB4) | Shift ($\Delta$) |
| :--- | :---: | :---: | :---: |
| `Enjoyment` | 1,965 | 2,334 | `+369` |
| `Disgust` | 1,338 | 1,426 | `+88` |
| `Sadness` | 1,149 | 1,325 | `+176` |
| `Other` | 1,291 | 614 | `-677` |
| `Anger` | 480 | 480 | `0` |
| `Fear` | 395 | 418 | `+23` |
| `Surprise` | 309 | 330 | `+21` |
| **Total** | **6,927** | **6,927** | **0** |

---

## Experimental Results & Ablation Study

### 1. Comparison Against Original UIT-VSMEC Paper Baselines

| Method | Source | Weighted F1 | Macro F1 | Gain vs. Original Best (Bi-LSTM) |
| :--- | :--- | :---: | :---: | :---: |
| SVM (TF-IDF) | Ho et al. (2019) | `0.5548` | — | `-4.26%` |
| CNN | Ho et al. (2019) | `0.5753` | — | `-2.21%` |
| LSTM | Ho et al. (2019) | `0.5865` | — | `-1.09%` |
| Bi-LSTM *(Original Paper Best)* | Ho et al. (2019) | `0.5974` | — | *Baseline* |
| **BiLSTM + KB2 Refined** | **Ours (Paper Table II)** | `0.6600` | `0.5800` | **`+6.26%`** |
| **PhoBERT (`CLS+Mean+Max`) + KB4** | **Ours (Paper Table II / NB)** | `0.6991` | `0.6724` | **`+10.17%`** |
| **ViSoBERT + KB4** | **Ours (Paper Table II)** | `0.7065` | `0.6447` | **`+10.91%`** |
| **XGBoost + KB3 Cost-Sensitive** | **Ours (Paper Table II)** | **`0.7227`** | **`0.6877`** | **`+12.53%`** |

### 2. Full Cross-Architecture Ablation (from [Research Paper](paper/Enhancing_Emotion_Recognition_on_Vietnamese_Social_Media_via_Data_Centric_and_Cost_Sensitive_Learning.pdf), Table II)

| Model Architecture | Scenario | Accuracy | Weighted F1 | Macro F1 |
| :--- | :--- | :---: | :---: | :---: |
| **XGBoost** | KB1 — Original Raw | `0.5065` | `0.4667` | `0.3882` |
| | KB2 — Refined Subset | `0.7186` | `0.7168` | `0.6534` |
| | **KB3 — Weighted Cost-Sensitive** | `0.7071` | **`0.7227`** | **`0.6877`** |
| | KB4 — Synthetically Augmented | `0.5758` | `0.5782` | `0.5089` |
| **BiLSTM** | KB1 — Original Raw | `0.5541` | `0.5327` | `0.4571` |
| | **KB2 — Refined Subset** | `0.6667` | `0.6600` | `0.5800` |
| | KB3 — Weighted Cost-Sensitive | `0.6263` | `0.6346` | `0.6010` |
| | KB4 — Synthetically Augmented | `0.5397` | `0.5291` | `0.4519` |
| **PhoBERT** (`vinai/phobert-base-v2`) | KB1 — Original Raw *(Paper baseline)* | `0.5642` | `0.5510` | `0.4892` |
| | KB2 — Refined Subset | `0.6216` | `0.6143` | `0.5340` |
| | KB3 — Weighted Cost-Sensitive | `0.5514` | `0.5631` | `0.5125` |
| | **KB4 — Synthetically Augmented** | **`0.7022`** | **`0.6991`** | **`0.6724`** |
| **ViSoBERT** | KB1 — Original Raw | `0.7056` | `0.7037` | `0.6448` |
| | KB2 — Refined Subset | `0.7027` | `0.7038` | `0.6475` |
| | KB3 — Weighted Cost-Sensitive | `0.6941` | `0.6953` | `0.6389` |
| | **KB4 — Synthetically Augmented** | **`0.7128`** | **`0.7065`** | `0.6447` |

### 3. Reproducible PhoBERT Multi-Pooling Notebooks (`notebooks/kb1`–`kb4`)

| Scenario | Notebook | Test Accuracy | Macro F1 | Weighted F1 |
| :--- | :--- | :---: | :---: | :---: |
| **KB1 — Original Raw** *(Multi-Pooling run)* | `notebooks/kb1_vsmec_raw.ipynb` | `0.6840` | `0.6085` | `0.6753` |
| **KB2 — Refined `Other`** | `notebooks/kb2_vsmec_refined.ipynb` | `0.6216` | `0.5340` | `0.6143` |
| **KB3 — Cost-Sensitive** | `notebooks/kb3_vsmec_cost_sensitive.ipynb` | `0.5514` | `0.5125` | `0.5631` |
| **KB4 — Cleaned Augmented** | `notebooks/kb4_vsmec_augmented.ipynb` | **`0.7022`** | **`0.6724`** | **`0.6991`** |

> **Note on KB1 PhoBERT:** The executed `kb1_vsmec_raw.ipynb` uses the tuned `CLS + Mean + Max` Multi-Pooling head (`0.6840` Acc / `0.6753` W-F1), whereas Paper Table II reports the initial un-tuned PhoBERT KB1 run (`0.5642` Acc / `0.5510` W-F1). KB2–KB4 match Paper Table II exactly.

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

### Dataset & Pretrained Weights

- **UIT-VSMEC Dataset:** Due to academic dataset licensing, the full UIT-VSMEC corpus (Ho et al., PACLING 2019) is not redistributed in this repository. Obtain the official splits (`train.csv`, `val.csv`, `test.csv`) from the UIT-NLP research group and place them in `data/` with two columns:
  - `Cleaned_Sentence`: Vietnamese text sentence
  - `Emotion`: one of `Enjoyment`, `Disgust`, `Other`, `Sadness`, `Anger`, `Fear`, `Surprise`
- **Quick Local Smoke Test:** A synthetic schema-accurate fixture is included in `data/sample/` so you can run the CLI and unit tests immediately without downloading the full corpus.
- **Pretrained Backbones:** On first run, `transformers` automatically downloads `vinai/phobert-base-v2` (or `uitnlp/visobert`) weights from Hugging Face Hub.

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

If you reference this methodology or results, please cite both our study and the original UIT-VSMEC benchmark paper:

> Nguyen Duy Khang, Pham Le Thien Dan, Mai Tran Hao, and Tran Khoi Nguyen. *"Enhancing Emotion Recognition on Vietnamese Social Media via Data-Centric and Cost-Sensitive Learning."* Department of Artificial Intelligence, FPT University, Ho Chi Minh City, Viet Nam (2026).

> Vong Anh Ho, Duong Huynh-Cong Nguyen, Danh Hoang Nguyen, Linh Thi-Van Pham, Duc-Vu Nguyen, Kiet Van Nguyen, and Ngan Luu-Thuy Nguyen. *"Emotion Recognition for Vietnamese Social Media Text."* In Proceedings of PACLING 2019, Springer, pp. 315–327. doi:10.1007/978-981-15-6168-9_27.

---

## License

This project is licensed under the [MIT License](LICENSE).
