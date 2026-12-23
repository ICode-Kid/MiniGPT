# MiniGPT model training

The first training baseline is now in place.

It includes:
- A byte-level UTF-8 tokenizer (256 token IDs; intentionally simple).
- A small decoder-only causal Transformer.
- A local text loader; it does not download data.
- A training loop with gradient clipping and resumable checkpoints.
- Automatic selection of CUDA, Apple MPS, or CPU.

## Run a tiny test

Install Python 3.10+ and run these commands from the repository root:

    python -m pip install -r model/requirements.txt

Add permitted UTF-8 text files under model/data, then run:

    python model/train.py --config model/configs/smoke-test.json --steps 5

A checkpoint is written to model/checkpoints/latest.pt. Resume with:

    python model/train.py --config model/configs/smoke-test.json --resume

## Important limitations

This is a smoke-test baseline, not the final 2B architecture or a trained model.
The byte tokenizer and learned position embeddings are temporary engineering
choices. Before scaling, we need a trained subword tokenizer, documented and
deduplicated licensed datasets, verified parameter and memory estimates,
distributed GPU training, mixed precision, checkpoint rotation, and independent
evaluation. CPU and Apple MPS are for small experiments only.
