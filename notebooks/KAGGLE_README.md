# MiniGPT Kaggle training notebooks

These five notebooks train the current compact MiniGPT configuration end-to-end (all parameters updated) on one Kaggle GPU. They do **not** train the separate 2.4B architecture.

## Before starting
1. Open Kaggle Notebooks and create/import Stage 1.
2. In Notebook Settings, enable Internet and select a GPU accelerator.
3. Run all cells in order.
4. Use **Save Version** and preserve notebook output after the stage finishes.

## Five-stage order
1. Stage 1 — Foundation: sequence length 256.
2. Stage 2 — Knowledge: sequence length 384.
3. Stage 3 — Reasoning: sequence length 512.
4. Stage 4 — Long Context: sequence length 768.
5. Stage 5 — Consolidation: sequence length 1024.

For Stages 2–5, use Kaggle's **Add Input** to attach the immediately previous stage notebook's saved output. The notebook finds the prior checkpoint and assets automatically. No local dataset upload is required.

## What is actually trained
- Current compact architecture: approximately 52M parameters (the notebook prints and checks the exact count at runtime).
- Random initialization, then full-parameter AdamW training.
- T4-compatible mixed precision: BF16 only when supported; otherwise FP16 with gradient scaling.
- Model and optimizer checkpoints are saved after every 25 optimizer steps.
- The five stages use one fixed architecture and progressively longer training sequence lengths.

## Limits and honesty
The default 0.25 GB Wikipedia corpus and 200 steps per stage are starter settings for validating the pipeline, not a recipe for a competitive language model. A serious pretraining run needs a much larger, diverse, properly licensed corpus and substantially more compute. The 2.4B configuration is retained separately; these notebooks do not claim to have trained it.

## Notebook files
- [Stage 1 — Foundation](MiniGPT_Kaggle_Stage_1_Foundation.ipynb)
- [Stage 2 — Knowledge](MiniGPT_Kaggle_Stage_2_Knowledge.ipynb)
- [Stage 3 — Reasoning](MiniGPT_Kaggle_Stage_3_Reasoning.ipynb)
- [Stage 4 — Long Context](MiniGPT_Kaggle_Stage_4_Long_Context.ipynb)
- [Stage 5 — Consolidation](MiniGPT_Kaggle_Stage_5_Consolidation.ipynb)
