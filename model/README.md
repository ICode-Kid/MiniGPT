# MiniGPT model training

MiniGPT currently has two separate code paths:

- An experimental byte-tokenized trainer for tiny training-loop experiments.
- A newer decoder-only architecture implementation with RMSNorm, RoPE, SwiGLU, and causal attention.

The 2.4B architecture is a design target. It has not been trained.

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

Estimate the 2.4B model without instantiating it:

    python model/estimate_parameters.py --config model/configs/2.4b.json

## Training status

The existing `model/train.py` script is still the earlier byte-tokenized experimental trainer. It does not train the 2.4B architecture. Do not point it at the 2.4B config.

The 2.4B config is not ready for a full training run. Before training it, we still need:
- A production subword tokenizer matching the configured vocabulary.
- A large, documented, deduplicated dataset with appropriate training rights.
- A sharded distributed training loop (for example, FSDP or an equivalent approach).
- Mixed-precision and optimizer-state memory planning.
- Activation checkpointing and checkpoint/restart validation.
- A representative multi-GPU performance and stability test.
- A held-out evaluation set and baseline metrics.

The 2.4B model has about 2.395 billion parameters with the current config. BF16 weights alone require about 4.46 GiB; training also needs memory for gradients, optimizer state, activations, and runtime overhead. A single 16 GB T4 is not an appropriate device for full training from scratch.

## Existing small-model experiments

Install:

    python -m pip install -r model/requirements.txt

Place UTF-8 `.txt` files you created or are licensed/authorized to use under `model/data/`. Do not add private information or copyrighted material without permission. Keep records of dataset sources and licenses.

Run the small smoke test:

    python model/train.py --config model/configs/smoke-test.json --steps 5

Run the small validation-enabled experiment:

    python model/train.py --config model/configs/starter-training.json

These are tests of the earlier small trainer, not the 2.4B architecture. A small or repetitive dataset can cause overfitting; lower training loss alone does not show that a model generalizes.
