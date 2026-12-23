"""Single-GPU pretraining entry point for free-tier Google Colab.

This trains the small Colab config from random initialization. It is not the
2.4B model and does not use distributed/FSDP training.
"""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from transformer import MiniGPTForCausalLM, count_parameters


def load_tokens(path):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Missing token file: {path}")
    values = np.memmap(path, dtype=np.uint16, mode="r")
    if len(values) < 2:
        raise SystemExit(f"Not enough tokens in {path}")
    return values


def get_batch(data, batch_size, seq_len, device):
    max_start = len(data) - seq_len - 1
    if max_start < 1:
        raise ValueError(
            f"Only {len(data):,} tokens available; need at least {seq_len + 2:,}. "
            "Add more licensed text or reduce max_sequence_length."
        )
    starts = torch.randint(max_start, (batch_size,))
    x = torch.stack([
        torch.from_numpy(data[int(i):int(i) + seq_len].astype(np.int64))
        for i in starts
    ])
    y = torch.stack([
        torch.from_numpy(data[int(i) + 1:int(i) + seq_len + 1].astype(np.int64))
        for i in starts
    ])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


@torch.no_grad()
def evaluate(model, data, cfg, device, batches=10):
    model.eval()
    losses = []
    for _ in range(batches):
        x, y = get_batch(data, 1, cfg["max_sequence_length"], device)
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            enabled=device.type == "cuda",
        ):
            logits = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, cfg["vocab_size"]), y.reshape(-1)
            )
        losses.append(float(loss.float().item()))
    model.train()
    return sum(losses) / len(losses)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="model/configs/colab-free.json")
    p.add_argument("--train", default="model/processed/train.bin")
    p.add_argument("--valid", default="model/processed/valid.bin")
    p.add_argument("--out", default="model/checkpoints-colab")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    if args.steps < 1 or args.batch_size < 1 or args.grad_accum < 1:
        raise SystemExit("steps, batch-size, and grad-accum must be positive")

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        device = torch.device("cuda")
    else:
        raise SystemExit(
            "No GPU detected. In Colab choose Runtime > Change runtime type > T4 GPU, "
            "then rerun this cell. This script intentionally avoids slow CPU training."
        )

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    model = MiniGPTForCausalLM(cfg).to(device)
    total = count_parameters(cfg)
    if total != sum(p.numel() for p in model.parameters() if p.requires_grad):
        raise SystemExit("Parameter counter does not match instantiated model.")
    print(f"Model parameters: {total:,} ({total / 1e6:.2f}M)")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"BF16 supported: {torch.cuda.is_bf16_supported()}")

    train_data = load_tokens(args.train)
    valid_data = load_tokens(args.valid)
    seq_len = int(cfg["max_sequence_length"])
    if len(train_data) <= seq_len + 1 or len(valid_data) <= seq_len + 1:
        raise SystemExit(
            "Train/validation split is too small for this context length. "
            "Add more authorized text or lower max_sequence_length."
        )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, betas=(0.9, 0.95), weight_decay=0.1
    )
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=not use_bf16)
    start_step = 0
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "latest.pt"

    if args.resume and checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint.get("config") != cfg:
            raise SystemExit("Checkpoint config differs from current config; refusing unsafe resume.")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"])
        print(f"Resumed from step {start_step}")

    model.train()
    for step in range(start_step + 1, start_step + args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for _ in range(args.grad_accum):
            x, y = get_batch(train_data, args.batch_size, seq_len, device)
            with torch.autocast("cuda", dtype=amp_dtype):
                logits = model(x)
                loss = F.cross_entropy(
                    logits.reshape(-1, cfg["vocab_size"]), y.reshape(-1)
                )
                loss = loss / args.grad_accum
            scaler.scale(loss).backward()
            running_loss += float(loss.detach().item()) * args.grad_accum

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step % args.log_every == 0 or step == start_step + 1:
            print(f"step {step} | train loss {running_loss / args.grad_accum:.4f}", flush=True)

        if step % args.save_every == 0 or step == start_step + args.steps:
            val_loss = evaluate(model, valid_data, cfg, device)
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
                "train_loss": running_loss / args.grad_accum,
                "validation_loss": val_loss,
                "config": cfg,
                "parameters": total,
            }, checkpoint_path)
            print(
                f"Saved {checkpoint_path} | step {step} | validation loss {val_loss:.4f}",
                flush=True,
            )

    print("Training session finished. This is a real small-model checkpoint, not the 2.4B model.")
    print("Evaluate on fresh, held-out text before making claims about model quality.")


if __name__ == "__main__":
    main()
