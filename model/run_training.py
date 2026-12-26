"""Unified MiniGPT training launcher.

Small mode targets a single GPU. 2.4B mode launches the existing FSDP trainer
across multiple CUDA GPUs. A 2.4B config is not evidence of trained weights:
training only occurs after this script successfully completes optimizer steps.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(command):
    print("\n$", " ".join(map(str, command)), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def ensure_data(args):
    data_dir = ROOT / "model" / "data"
    corpus = data_dir / "wikipedia_en.txt"
    if not corpus.exists() or corpus.stat().st_size < int(args.max_gb * 1_000_000_000):
        # Reuse the streaming corpus builder already used by the Colab path.
        sys.path.insert(0, str(ROOT / "model"))
        from run_colab import build_corpus
        build_corpus(args.max_gb)

    tokenizer_path = ROOT / "model" / "tokenizer" / "minigpt.model"
    vocab_path = ROOT / "model" / "tokenizer" / "minigpt.vocab"
    if args.rebuild_tokenizer or not tokenizer_path.exists():
        run([
            sys.executable, "model/train_tokenizer.py",
            "--data", "model/data", "--out", "model/tokenizer",
            "--vocab-size", str(args.vocab_size),
        ])

    if not tokenizer_path.exists():
        raise RuntimeError("Tokenizer file was not created.")
    import sentencepiece as spm
    actual_vocab = spm.SentencePieceProcessor(model_file=str(tokenizer_path)).get_piece_size()
    print(f"Tokenizer vocabulary: {actual_vocab:,}", flush=True)

    run([
        sys.executable, "model/prepare_data.py",
        "--data", "model/data", "--tokenizer", "model/tokenizer/minigpt.model",
        "--out", "model/processed", "--validation-fraction", "0.03",
        "--batch-lines", str(args.batch_lines),
    ])
    return actual_vocab


def main():
    p = argparse.ArgumentParser(description="Train MiniGPT small or 2.4B model")
    p.add_argument("--model", choices=("small", "2.4b"), default="small")
    p.add_argument("--max-gb", type=float, default=0.10)
    p.add_argument("--vocab-size", type=int, default=32000)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--batch-lines", type=int, default=256)
    p.add_argument("--gpus", type=int, default=0,
                   help="GPU count for 2.4B FSDP; 0 uses all visible GPUs")
    p.add_argument("--rebuild-tokenizer", action="store_true")
    p.add_argument("--resume", action="store_true",
                   help="Resume small-model training; 2.4B FSDP checkpoint resume is not implemented yet")
    args = p.parse_args()

    if args.max_gb <= 0 or args.steps < 1 or args.batch_size < 1 or args.grad_accum < 1:
        p.error("max-gb, steps, batch-size and grad-accum must be positive")
    if args.vocab_size > 65535:
        p.error("The current token dataset format is uint16; vocab-size must be <= 65535")

    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required. Select a GPU runtime and rerun.")

    gpu_count = torch.cuda.device_count()
    print("Visible GPUs:", gpu_count, "|", [torch.cuda.get_device_name(i) for i in range(gpu_count)], flush=True)

    actual_vocab = ensure_data(args)

    if args.model == "small":
        cfg_path = ROOT / "model" / "configs" / "colab-free.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["vocab_size"] = actual_vocab
        local_cfg = ROOT / "model" / "configs" / "colab-free-local.json"
        local_cfg.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        command = [
            sys.executable, "model/pretrain_colab.py",
            "--config", "model/configs/colab-free-local.json",
            "--steps", str(args.steps),
            "--batch-size", str(args.batch_size),
            "--grad-accum", str(args.grad_accum),
            "--save-every", "25", "--log-every", "5",
        ]
        if args.resume:
            command.append("--resume")
        run(command)
        print("\nSmall-model training finished. Checkpoint: model/checkpoints-colab/latest.pt", flush=True)
        return

    if args.resume:
        raise SystemExit("2.4B resume is not yet supported by the FSDP trainer. Do not overwrite an existing run.")
    if args.max_gb < 10:
        print(
            "WARNING: this starter corpus is only for pipeline validation. "
            "It is far too small for meaningful 2.4B pretraining; use a much larger, "
            "diverse, properly licensed corpus for a serious run.",
            flush=True,
        )
    if actual_vocab != args.vocab_size:
        raise SystemExit(
            f"2.4B config requires exactly {args.vocab_size:,} tokenizer pieces, "
            f"but this corpus produced {actual_vocab:,}. Add more text or rebuild the tokenizer."
        )
    if gpu_count < 2:
        raise SystemExit(
            "2.4B mode requires a multi-GPU CUDA machine for FSDP. "
            "A single free Colab T4 is not sufficient. Choose --model small on Colab."
        )

    config = json.loads((ROOT / "model" / "configs" / "2.4b.json").read_text(encoding="utf-8"))
    if config["vocab_size"] != actual_vocab:
        raise SystemExit("2.4B config and tokenizer vocabulary do not match.")
    from transformer import count_parameters
    sys.path.insert(0, str(ROOT / "model"))
    from transformer import count_parameters
    actual_params = count_parameters(config)
    if actual_params != config["expected_parameters"]:
        raise SystemExit(
            f"2.4B parameter-count check failed: {actual_params:,} != {config['expected_parameters']:,}"
        )
    nproc = args.gpus or gpu_count
    if nproc < 2 or nproc > gpu_count:
        raise SystemExit(f"--gpus must be between 2 and {gpu_count}.")
    print(f"Launching exact {actual_params:,}-parameter model with FSDP on {nproc} GPUs.", flush=True)
    run([
        "torchrun", "--standalone", f"--nproc_per_node={nproc}",
        "model/pretrain.py",
        "--config", "model/configs/2.4b.json",
        "--data", "model/processed/train.bin",
        "--tokenizer", "model/tokenizer/minigpt.model",
        "--steps", str(args.steps),
        "--batch-size", str(args.batch_size),
        "--grad-accum", str(args.grad_accum),
    ])
    print("\n2.4B training process finished. Inspect logs and checkpoint before treating it as a trained model.", flush=True)


if __name__ == "__main__":
    main()
