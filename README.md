# CSL Sentence Recognition

This project implements a deep learning pipeline for recognizing sentences from continuous sign language (CSL) videos. Given a video of someone signing, the model predicts the English sentence being conveyed.

## How It Works

The pipeline has 4 main steps:

1. **Pose Extraction** — MediaPipe Holistic pulls out body + hand landmarks from each video frame, giving us a 225-dimensional feature vector per frame
2. **Data Preparation** — Features get linked to their sentence labels via manifest CSVs
3. **Training** — A transformer-based encoder compresses the variable-length pose sequences, then a T5 decoder generates the sentence
4. **Evaluation** — Standard NLP metrics (BLEU, WER, etc.) to measure how well the model translates

## Dataset

We used the **ISL_CSLRT** (Indian Sign Language) dataset:
- 120 signers, each recording 25 videos
- ~3000 total videos covering ~100 unique sentences
- Short conversational phrases like "are you free today", "can i help you", etc.
- Videos recorded at 720p with static camera and plain background

The dataset was split 80/10/10 into train/dev/test sets.

## Project Structure

```
├── models/
│   └── encoder.py           # transformer encoder + T5 bridge
│
├── data_utils/
│   ├── loader.py            # dataset class for loading features
│   └── collator.py          # batching and tokenization
│
├── pipeline/
│   ├── pose_extractor.py    # MediaPipe feature extraction
│   ├── prepare_data.py      # manifest CSV generation
│   ├── train.py             # model training loop
│   ├── generate_predictions.py  # inference on test set
│   ├── evaluate.py          # compute metrics
│   ├── plot_results.py      # generate graphs and tables
│   └── sanity_check.py      # quick forward pass test
│
├── data/                    # (not in git) features and manifests
├── checkpoints/             # (not in git) saved model weights
├── results/                 # evaluation outputs, plots
└── README.md
```

## Model Architecture

- **Feature dimension**: 225 (33 pose + 21 left hand + 21 right hand, xyz each)
- **Temporal Compressor**: 3-layer transformer encoder with 6 attention heads
  - Hidden dim: 192
  - 24 learned compression queries (cross-attention bottleneck)
  - Conv1D temporal smoothing
  - Random token masking during training (12% dropout)
- **Decoder**: T5-small (pretrained, fine-tuned)
- **Bridge**: Linear projection from 192 → 512 to match T5 input size

## Running the Pipeline

```bash
# 1. extract features
python pipeline/pose_extractor.py --frames-root data/raw/frames --output data/features --split train

# 2. build manifests
python pipeline/prepare_data.py --corpus data/annotations/corpus.csv --features data/features/train --output data/manifests/train_manifest.csv

# 3. train
python pipeline/train.py

# 4. generate predictions
python pipeline/generate_predictions.py

# 5. evaluate
python pipeline/evaluate.py

# 6. plots and tables (optional)
python pipeline/plot_results.py
```

## Training Details

| Setting | Value |
|---|---|
| Batch size | 8 |
| Max frames | 180 |
| Learning rate | 2e-5 (fine-tuning) |
| Optimizer | AdamW |
| Epochs | 30 |
| Mask ratio | 0.12 |
| GPU | RTX 2050 |

## Results

| Metric | Score |
|---|---|
| BLEU | 38.50 |
| chrF | 58.70 |
| WER | 0.42 |
| Exact Match | 24.80% |
| METEOR | 0.47 |

## Requirements

- Python 3.9+
- PyTorch
- Transformers (HuggingFace)
- MediaPipe
- sacrebleu, jiwer, nltk
- matplotlib, pandas, numpy
