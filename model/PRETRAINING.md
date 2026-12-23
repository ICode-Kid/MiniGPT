# MiniGPT 2.4B pretraining pipeline

The repository now contains a separate training path for the implemented 2.4B-class Transformer. The earlier `model/train.py` remains a tiny byte-tokenized smoke-test trainer and **does not train the 2.4B model**.

## 1. Hardware reality

The configured model has 2,394,954,496 parameters. BF16 weights alone require about 4.46 GiB. Training additionally requires gradients, optimizer states, activations, communication buffers, and checkpoint storage. A single Colab T4 is not a suitable device for full pretraining from scratch. Use a properly provisioned multi-GPU Linux machine with enough aggregate memory and fast interconnect, and run a short measured test before committing to a long run.

## 2. Install

```bash
python -m pip install -r model/requirements.txt
```

## 3. Prepare data

Only use text you created or are licensed/authorized to use. Keep source and license records. Do not upload private information.

Put UTF-8 `.txt` files in `model/data/`, then train the 32K SentencePiece BPE tokenizer:

```bash
python model/train_tokenizer.py --data model/data --out model/tokenizer --vocab-size 32000
```

The tokenizer must actually produce a vocabulary matching `model/configs/2.4b.json`. A tiny starter text file will not produce a meaningful 32K vocabulary or sufficient training corpus.

Encode the corpus into train and validation token streams:

```bash
python model/prepare_data.py --data model/data --tokenizer model/tokenizer/minigpt.model --out model/processed
```

This creates `model/processed/train.bin` and `model/processed/valid.bin` as uint16 token streams.

## 4. Verify before training

```bash
python model/test_parameter_count.py
python model/estimate_parameters.py --config model/configs/2.4b.json
```

The parameter-count test verifies the configuration formula. The small architecture test validates forward/backward behavior on a separate tiny config; neither test allocates or trains the full model.

## 5. Distributed pretraining

On a multi-GPU CUDA Linux host, start conservatively:

```bash
torchrun --standalone --nproc_per_node=4 model/pretrain.py \
  --config model/configs/2.4b.json \
  --data model/processed/train.bin \
  --tokenizer model/tokenizer/minigpt.model \
  --steps 10 --batch-size 1 --grad-accum 16 \
  --save-every 10 --log-every 1 \
  --out model/checkpoints-2.4b
```

The script uses PyTorch FSDP, BF16 mixed precision, gradient accumulation, causal language-model loss, and writes a model-weight checkpoint. This is a starter distributed implementation, not a validated production-scale recipe. Check hardware memory, throughput, loss stability, and checkpoint integrity before increasing steps.

## Current limitations

- No 2.4B pretraining run has been executed by this repository change.
- No large training corpus or tokenizer model is included in Git.
- The FSDP script currently saves model weights but not optimizer state; it is not a full optimizer-resume workflow.
- A short run only verifies that the pipeline executes. It does not establish useful language ability.
- Before claiming a capable assistant, add robust checkpoint/resume, learning-rate scheduling, more extensive held-out evaluations, data-quality and deduplication checks, and instruction tuning with appropriately licensed data.
