# MiniGPT model training

The repository contains an experimental decoder-only Transformer training baseline.

## What is implemented

- A byte-level UTF-8 tokenizer with 256 token IDs (temporary, not a production tokenizer).
- A small causal Transformer.
- A local text loader; it does not download training data.
- Training and validation loss reporting.
- Best-validation and latest checkpoints.
- Gradient clipping and resumable latest checkpoints.
- Automatic CUDA, Apple MPS, or CPU selection.

## 1. Install

From the repository root:

    python -m pip install -r model/requirements.txt

## 2. Add training text

Place UTF-8 `.txt` files you created or are licensed/authorized to use under `model/data/`.

Do not add private information or copyrighted material without permission. Keep a record of each dataset's source and license.

## 3. Run the smoke test

    python model/train.py --config model/configs/smoke-test.json --steps 5

A checkpoint is written to `model/checkpoints/latest.pt`.

## 4. Run the starter experiment

For a longer small-model experiment, use a CUDA GPU such as a Colab T4:

    python model/train.py --config model/configs/starter-training.json

This run is configured for up to 300 steps. It prints training loss and validation loss, writes `latest.pt`, and saves `best.pt` when validation loss improves.

To resume the latest checkpoint, add:

    --resume

The requested total step count must be greater than the step stored in the checkpoint. For example, to continue a 300-step run toward 600 total steps:

    python model/train.py --config model/configs/starter-training.json --steps 600 --resume

## Important limitations

This is still an experimental small model, not the final 2B architecture and not a capable general-purpose assistant. The byte tokenizer and learned position embeddings are temporary engineering choices. A small or repetitive dataset can cause overfitting; a lower training loss does not by itself prove that the model generalizes.

Before scaling, we need a trained subword tokenizer, documented and deduplicated appropriately licensed datasets, independent evaluations, verified parameter and memory estimates, mixed precision, distributed GPU training, checkpoint rotation, and careful cost planning. CPU and Apple MPS are for small experiments only.
