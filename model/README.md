# MiniGPT model training

MiniGPT currently has two separate code paths:

- An experimental byte-tokenized trainer for tiny training-loop experiments.
- A decoder-only architecture implementation with RMSNorm, RoPE, SwiGLU, and causal attention.
- A SentencePiece tokenizer/data-preparation path and an initial BF16/FSDP distributed pretraining script (`model/pretrain.py`).

## Exact 2.4B-class parameter count

The current `model/configs/2.4b.json` configuration has exactly **2,394,954,496 trainable parameters** under the modules implemented in `model/transformer.py`. This rounds to **2.4B** (or 2.395B to three decimal places). It is not exactly 2,400,000,000 parameters; the config records both the nominal rounded target and exact expected count.

The exact breakdown is:
- Attention projections: 761,266,176
- SwiGLU feed-forward weights: 1,453,326,336
- RMSNorm weights: 137,984
- Token embeddings: 90,112,000
- Untied output head: 90,112,000
- Total: 2,394,954,496

Run the exact-count regression test:

    python model/test_parameter_count.py

Print the detailed report and weights-only memory estimate:

    python model/estimate_parameters.py --config model/configs/2.4b.json

The count helper mirrors the concrete linear and normalization modules and validates unsupported config options. The tiny architecture test also instantiates a small model and compares the formula to the actual PyTorch parameter tensors.

## Architecture implementation

The implementation is in `model/transformer.py`.

It includes:
- RMSNorm.
- Rotary positional embeddings (RoPE).
- Causal self-attention using PyTorch scaled dot-product attention.
- SwiGLU feed-forward blocks.
- Optional activation checkpointing.
- Exact parameter counting for the implemented layers and embedding configuration.

Run the tiny architecture test from the repository root:

    python model/test_architecture.py --config model/configs/architecture-test.json

This checks the forward pass, backward pass, parameter count, and causal masking on a small test configuration. It does not allocate the 2.4B model.

## Automated verification

GitHub Actions runs the tiny forward/backward test and exact 2.4B parameter regression test whenever model files change. The workflow reports whether the implementation and config remain consistent.

## Training status

The 2.4B architecture has **not been trained**. The existing `model/train.py` script remains the earlier byte-tokenized experimental trainer. The separate initial 2.4B distributed training path is documented in `model/PRETRAINING.md`; it has not yet been run or validated at scale. Do not point it at the 2.4B config.

Before full training, we still need:
- A production subword tokenizer matching the configured vocabulary.
- A large, documented, deduplicated dataset with appropriate training rights.
- Production hardening and multi-GPU validation of the initial FSDP training loop.
- Mixed-precision and optimizer-state memory planning.
- Activation checkpointing and checkpoint/restart validation.
- A representative multi-GPU performance and stability test.
- A held-out evaluation set and baseline metrics.

BF16 weights alone require about 4.46 GiB; training also needs memory for gradients, optimizer state, activations, and runtime overhead. A single 16 GB T4 is not an appropriate device for full training from scratch. See `model/PRETRAINING.md` for the current data and distributed-training commands.

## Free Google Colab training (small model)

For a free single-GPU Colab session, use the dedicated small configuration and single-GPU trainer:

- Notebook: [Open MiniGPT free Colab training](https://colab.research.google.com/github/ICode-Kid/MiniGPT/blob/main/notebooks/MiniGPT_Colab_Free_Training.ipynb)
- Config: `model/configs/colab-free.json`
- Trainer: `model/pretrain_colab.py`

The starter configuration is approximately 27.2M parameters with an 8K target vocabulary and 256-token context. The notebook adjusts the vocabulary to the actual SentencePiece model size. It trains from random initialization and saves model plus optimizer state. A free Colab GPU may disconnect or be unavailable; download checkpoints promptly. This small run does not train the 2.4B model or guarantee useful chat ability.

## Existing small-model experiments

Install:

    python -m pip install -r model/requirements.txt

Place UTF-8 `.txt` files you created or are licensed/authorized to use under `model/data/`. Do not add private information or copyrighted material without permission. Keep records of dataset sources and licenses.

Run the small smoke test:

    python model/train.py --config model/configs/smoke-test.json --steps 5

Run the small validation-enabled experiment:

    python model/train.py --config model/configs/starter-training.json

These are tests of the earlier small trainer, not the 2.4B architecture. A small or repetitive dataset can cause overfitting; lower training loss alone does not show that a model generalizes.
