"""Single-GPU full-parameter MiniGPT trainer for Kaggle/Colab.

Trains the configured small model from random initialization. It does not train
or impersonate the 2.4B architecture. Checkpoints include model + optimizer.
"""
import argparse
import json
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
        raise ValueError(f"Only {len(data):,} tokens available; need at least {seq_len + 2:,}.")
    starts = torch.randint(max_start, (batch_size,))
    x = torch.stack([torch.from_numpy(data[int(i):int(i) + seq_len].astype(np.int64)) for i in starts])
    y = torch.stack([torch.from_numpy(data[int(i) + 1:int(i) + seq_len + 1].astype(np.int64)) for i in starts])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


@torch.no_grad()
def evaluate(model, data, cfg, seq_len, device, batches=10):
    model.eval()
    losses = []
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for _ in range(batches):
        x, y = get_batch(data, 1, seq_len, device)
        with torch.autocast("cuda", dtype=amp_dtype):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, cfg["vocab_size"]), y.reshape(-1))
        losses.append(float(loss.float().item()))
    model.train()
    return sum(losses) / len(losses)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="model/configs/colab-free.json")
    p.add_argument("--train", default="model/processed/train.bin")
    p.add_argument("--valid", default="model/processed/valid.bin")
    p.add_argument("--out", default="model/checkpoints-colab")
    p.add_argument("--steps", type=int, default=200, help="Additional optimizer steps for this stage")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--sequence-length", type=int, default=256)
    p.add_argument("--stage", type=int, default=1)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    if min(args.steps, args.batch_size, args.grad_accum, args.sequence_length, args.save_every) < 1:
        raise SystemExit("steps, batch-size, grad-accum, sequence-length and save-every must be positive")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU detected. In Kaggle choose Settings > Accelerator > GPU.")
    device = torch.device("cuda")
    torch.cuda.manual_seed_all(42)
    print("GPU:", torch.cuda.get_device_name(0))
    print("BF16 supported:", torch.cuda.is_bf16_supported())

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    max_seq = int(cfg.get("max_sequence_length", cfg.get("context_length", 0)))
    if args.sequence_length > max_seq:
        raise SystemExit(f"Requested sequence length {args.sequence_length} exceeds model limit {max_seq}.")
    seq_len = args.sequence_length

    model = MiniGPTForCausalLM(cfg).to(device)
    total = count_parameters(cfg)
    instantiated = sum(param.numel() for param in model.parameters() if param.requires_grad)
    if total != instantiated:
        raise SystemExit(f"Parameter count mismatch: config={total:,}, model={instantiated:,}")
    print(f"Trainable parameters: {total:,} ({total / 1e6:.2f}M)")
    print(f"Training all {total:,} parameters from random initialization.")

    train_data = load_tokens(args.train)
    valid_data = load_tokens(args.valid)
    for name, data in (("train", train_data), ("validation", valid_data)):
        if len(data) <= seq_len + 1:
            raise SystemExit(f"{name} split has too few tokens for sequence length {seq_len}.")

    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=not use_bf16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.95), weight_decay=0.1)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "latest.pt"
    start_step = 0
    if args.resume:
        if not checkpoint_path.exists():
            raise SystemExit(f"Resume requested but checkpoint is missing: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint.get("config") != cfg:
            raise SystemExit("Checkpoint architecture/config differs; refusing an unsafe resume.")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"])
        # Keep optimizer moments, but apply this stage's explicitly chosen LR.
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate
        print(f"Resumed checkpoint from global step {start_step}; stage {args.stage} LR={args.learning_rate:g}")

    model.train()
    for step in range(start_step + 1, start_step + args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for _ in range(args.grad_accum):
            x, y = get_batch(train_data, args.batch_size, seq_len, device)
            with torch.autocast("cuda", dtype=amp_dtype):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, cfg["vocab_size"]), y.reshape(-1))
                loss = loss / args.grad_accum
            scaler.scale(loss).backward()
            running_loss += float(loss.detach().item()) * args.grad_accum

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step % args.log_every == 0 or step == start_step + 1:
            print(f"stage {args.stage} | step {step} | train loss {running_loss / args.grad_accum:.4f}", flush=True)

        if step % args.save_every == 0 or step == start_step + args.steps:
            val_loss = evaluate(model, valid_data, cfg, seq_len, device)
            temporary = checkpoint_path.with_suffix(".pt.tmp")
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
                "stage": args.stage,
                "sequence_length": seq_len,
                "train_loss": running_loss / args.grad_accum,
                "validation_loss": val_loss,
                "config": cfg,
                "parameters": total,
            }, temporary)
            temporary.replace(checkpoint_path)
            print(f"Saved {checkpoint_path} | global step {step} | validation loss {val_loss:.4f}", flush=True)

    print(f"Stage {args.stage} finished. Latest checkpoint: {checkpoint_path}")
    print("This is a trained small MiniGPT checkpoint, not the 2.4B model.")


if __name__ == "__main__":
    main()
