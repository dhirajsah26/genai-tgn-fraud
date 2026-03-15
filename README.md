# FraudTGN — Temporal Graph Neural Network for Fraud Detection

> **GenAI Genesis 2026 Hackathon Submission**  
> Canada's Largest AI Hackathon | University of Toronto | March 13–15, 2026

---

## Overview

FraudTGN detects fraudulent financial transactions using a **Temporal Graph Neural Network (TGNN)** on the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) dataset.

Rather than treating each transaction in isolation, the model builds a **dynamic graph** of payment cards, billing addresses, and devices — with transactions as time-stamped edges. A **TGN memory module** maintains per-node state over time, allowing the model to capture evolving fraud patterns that static models miss.

---

## How It Works

```
train_transaction.csv  ─┐
                         ├─► Graph Builder ─► TemporalData ─► FraudTGN ─► ROC-AUC
train_identity.csv     ─┘
```

1. **Graph Construction** — merge transaction + identity CSVs; create `Card→Address` and `Card→Device` edges sorted by timestamp.
2. **Node Mapping** — map string IDs (`card_4774`, `addr_490`) to integer indices.
3. **TemporalData** — PyG object with `src`, `dst`, `t`, `msg` (amount), `y` (fraud label).
4. **FraudTGN Model**:
   - `TGNMemory` — 128-dim per-node memory, updated only on real (positive) edges.
   - `TransformerConv` — 2-head graph attention over node embeddings.
   - `Linear` classifier — maps concatenated src+dst embeddings to a fraud probability.
5. **Training** — 80/20 temporal split; 1:1 negative sampling; memory written after backward pass.
6. **Evaluation** — ROC-AUC on temporally held-out validation set (~0.65–0.69 AUC).

---

## Quickstart (Google Colab)

1. Upload the `data/` folder to your Google Drive under `My Drive/GenAIGenesis/data/`.
2. Open `TGNN.ipynb` in [Google Colab](https://colab.research.google.com/).
3. Run the first two cells to install dependencies:
   ```bash
   pip install torch-scatter torch-sparse torch-cluster \
       -f https://data.pyg.org/whl/torch-2.2.0+cu121.html
   pip install torch-geometric
   ```
4. Mount your Google Drive when prompted.
5. Run all cells — training takes ~5–10 minutes on a T4 GPU.

---

## Local Setup

```bash
# Python 3.10+
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install torch-scatter torch-sparse torch-cluster \
    -f https://data.pyg.org/whl/torch-2.2.0+cu121.html
pip install torch-geometric pandas scikit-learn jupyter
```

Update the CSV paths in **Step 6** of `TGNN.ipynb` to point to your local `data/` folder, then:

```bash
jupyter notebook TGNN.ipynb
```

---

## Project Structure

```
GenAIGenesis/
├── TGNN.ipynb                        # Full model notebook
├── README.md                         # This file
├── SUBMISSION_WRITEUP.md             # Detailed write-up
├── GenAIGenesis_Final_Submission.docx # Formatted submission document
└── data/
    ├── train_transaction.csv
    ├── train_identity.csv
    ├── test_transaction.csv
    ├── test_identity.csv
    └── sample_submission.csv
```

---

## Tech Stack

| Category | Details |
|----------|---------|
| Language | Python 3.12 |
| Deep Learning | PyTorch, PyTorch Geometric |
| GNN | TransformerConv, TGNMemory, TemporalDataLoader |
| Data | pandas, scikit-learn |
| Platform | Google Colab (NVIDIA T4 GPU, CUDA 12.1) |

---

## Results

| Metric | Value |
|--------|-------|
| Val ROC-AUC | ~0.65–0.69 |
| Total Nodes | ~15,179 |
| Total Edges | ~643,500 |
| Training Split | 80% by time |

---

## License

MIT License — free to use, modify, and distribute.
