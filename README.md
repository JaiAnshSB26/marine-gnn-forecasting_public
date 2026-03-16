# Marine GNN Forecasting

Deep learning models for maritime vessel trajectory prediction over the Aegean Sea. This repository contains implementations of baseline architectures (LSTM, CNN, GCN) and reinforcement learning for vessel trajectory forecasting.

---

## Quick Start

### Prerequisites
- Python 3.9+ (tested on 3.10, 3.11)
- pip or conda

### Installation

\\\ash
git clone https://github.com/JaiAnshSB26/marine-gnn-forecasting.git
cd marine-gnn-forecasting

python -m venv venv
source venv/bin/activate        # Linux/Mac
# or: venv\Scripts\activate     # Windows

pip install -r requirements.txt
\\\

### Verify Installation
\\\ash
python -c "import torch; import pandas; import streamlit; print('All dependencies installed!')"
\\\

---

## Project Overview

Given maritime vessel trajectories, predict vessel state 3 timesteps ahead:
- Position (longitude, latitude)
- Speed (knots)
- Course (direction)

### Key Features
- Multiple baseline models: Kinematic, LSTM, CNN, Seq2Seq
- Graph Neural Network (GCN) for collision detection
- Reinforcement Learning agent for collision avoidance
- Interactive Streamlit dashboard
- Statistical significance testing
- 14 comprehensive Jupyter notebooks

### Dataset
- **Source**: AIS (Automatic Identification System) - Aegean Sea
- **Size**: 50,000+ vessel trajectories
- **Data NOT included**: See *Obtaining Data* section

---

## Repository Structure

\\\
marine-gnn-forecasting/
+-- src/                 # Source code
�   +-- models/         # Model implementations
�   +-- data/           # Data processing
�   +-- rl/             # Reinforcement Learning
�   +-- train_*.py      # Training scripts
�   +-- eval_*.py       # Evaluation scripts
�   +-- metrics.py      # Metrics
+-- notebooks/          # Jupyter notebooks (14 total)
+-- dashboard/          # Streamlit app
+-- docs/               # Documentation & reports
+-- requirements.txt
+-- LICENSE             # MIT
+-- README.md
\\\

---

## Getting Started

### 1. Inspect Data
\\\ash
python -m src.data.inspect_data
\\\

### 2. Create Dataset
\\\ash
python -m src.data.make_windows --seq-len 10 --train-ratio 0.7 --val-ratio 0.15
\\\

### 3. Train Models

**LSTM (single-step):**
\\\ash
python src/train_lstm.py --seq-len 10 --epochs 50 --batch-size 64 --lr 0.001
\\\

**Seq2Seq (multi-step):**
\\\ash
python src/train_seq2seq.py --seq-len 10 --forecast-horizon 3 --epochs 50
\\\

**CNN:**
\\\ash
python src/train_cnn.py --seq-len 10 --epochs 50
\\\

**GCN with Collision Detection:**
\\\ash
python src/train_gnn_collision.py --seq-len 10 --epochs 100
\\\

**RL Agent (DQN):**
\\\ash
python src/rl/train_rl.py --episodes 1000 --max-steps 200
\\\

### 4. Evaluate Models
\\\ash
python src/eval_baselines.py --seq-len 10 --split test
python src/eval_multistep.py --max-horizon 6
\\\

Results saved to \logs/\

### 5. Run Dashboard
\\\ash
streamlit run dashboard/app.py
\\\

**Features**: Interactive map, model comparison, trajectory explorer, metrics

---

## Models & Architecture

| Model | Type | Capability | Parameters |
|-------|------|-----------|-----------|
| **Kinematic** | Baseline | Single-step | O(1) |
| **LSTM** | RNN | Single-step | ~200K |
| **Seq2Seq** | Encoder-Decoder | Multi-step | ~300K |
| **CNN** | Convolutional | Single-step | ~150K |
| **GCN** | Graph Conv. | Collision detection | ~400K |
| **DQN** | RL | Collision avoidance | ~500K |

---

## Evaluation Metrics

| Metric | Definition | Unit |
|--------|-----------|------|
| Position Error | Haversine distance (predicted vs true) | meters |
| Speed MAE | Mean absolute speed error | knots |
| Course Error | Angular error | degrees |
| ADE | Average displacement error (multi-step) | meters |
| FDE | Final displacement error | meters |

---

## Data Pipeline

1. Raw vessel positions (CSV) -> Data loader
2. Sliding window creation (seq_len=10)
3. Train/Val/Test split (70/15/15) by vessel_id
4. Z-score normalization (train stats only)
5. Angle encoding (sin/cos for circular data)

### Data Schema
Columns: essel_id, 	, lon, lat, heading, course, speed

---

## Obtaining Data & Checkpoints

**Data (NOT included):**
- Size: ~500 MB
- Option A: Provide your own CSV in \data/raw/\
- Option B: Contact project maintainer
- Option C: Generate synthetic data

**Pre-trained Checkpoints (NOT included):**
- Size: ~50 MB per model
- Option A: Train from scratch (see Getting Started)
- Option B: Download if publicly hosted

---

##Key Documentation

- \docs/COMPLETE_PROJECT_REPORT.md\ - Full technical report
- \docs/EXPERIMENT_PLAN.md\ - Experimental design
- \docs/PIPELINE_DECISIONS_AND_RESULTS.md\ - Architecture decisions
- \docs/FEATURE_LEAKAGE_AUDIT.md\ - Data integrity audit
- \docs/FINAL_RESULTS.md\ - Performance results

---

## Notebooks

14 comprehensive Jupyter notebooks for exploration, model training, ablations, and analysis. See \
otebooks/\ directory.

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Module not found | Run \pip install -r requirements.txt\ |
| CUDA out of memory | Reduce \--batch-size\ or use \--device cpu\ |
| Data not found | Run \python -m src.data.make_windows\ |
| Streamlit port in use | \streamlit run dashboard/app.py --server.port 8502\ |

---

## License

MIT License - see [LICENSE](LICENSE)

---

## Contact

- Email: your-email@example.com
- Issues: [GitHub Issues](https://github.com/JaiAnshSB26/marine-gnn-forecasting/issues)

---

**Status:** Public Release | **Last Updated:** March 2024
