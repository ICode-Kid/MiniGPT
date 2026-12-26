"""Distributed BF16/FSDP pretraining for the implemented MiniGPT Transformer.

Launch on a multi-GPU Linux machine with:
  torchrun --standalone --nproc_per_node=4 model/pretrain.py \
    --config model/configs/2.4b.json --data model/processed/train.bin \
    --tokenizer model/tokenizer/minigpt.model

This is a real pretraining loop, but it requires suitable multi-GPU hardware,
a sufficiently large licensed dataset, and a measured memory/performance run.
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    StateDictType,
    FullStateDictConfig,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper, CheckpointImpl, apply_activation_checkpointing,
)
from functools import partial

from transformer import MiniGPTForCausalLM, TransformerBlock, count_parameters


def get_batch(data, batch_size, seq_len, device):
    max_start = len(data) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Dataset has {len(data)} tokens; need more than {seq_len + 1}.")
    starts = torch.randint(max_start, (batch_size,))
    x = torch.stack([torch.from_numpy(data[int(i):int(i) + seq_len].astype(np.int64)) for i in starts])
    y = torch.stack([torch.from_numpy(data[int(i) + 1:int(i) + seq_len + 1].astype(np.int64)) for i in starts])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def save_checkpoint(model, optimizer, scheduler, step, loss_value, stage, path, rank):
    # Full model and optimizer states allow later stages to continue training.
    full_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, full_cfg):
        model_state = model.state_dict()
        optimizer_state = FSDP.optim_state_dict(model, optimizer)
    if rank == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save({
            "model": model_state,
            "optimizer": optimizer_state,
            "scheduler": scheduler.state_dict(),
            "step": step,
            "stage": stage,
            "loss": loss_value,
        }, temporary)
        temporary.replace(path)
        print(f"Saved resumable checkpoint: {path} (stage {stage}, step {step})", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="model/configs/2.4b.json")
    parser.add_argument("--data", default="model/processed/train.bin")
    parser.add_argument("--tokenizer", default="model/tokenizer/minigpt.model")
    parser.add_argument("--out", default="model/checkpoints-2.4b")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--resume-from", default="")
    parser.add_argument("--reset-scheduler", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("2.4B FSDP pretraining requires CUDA GPUs; this script will not fall back to CPU/MPS.")
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.manual_seed(42 + rank)

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    actual_count = count_parameters(cfg)
    expected_count = cfg.get("expected_parameters")
    if expected_count is not None and actual_count != expected_count:
        raise SystemExit(f"Parameter count mismatch: {actual_count:,} != {expected_count:,}")
    if cfg["vocab_size"] != spm.SentencePieceProcessor(model_file=args.tokenizer).get_piece_size():
        raise SystemExit("Tokenizer vocabulary size does not match model config.")

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Encoded dataset not found: {data_path}. Run train_tokenizer.py and prepare_data.py first.")
    data = np.memmap(data_path, dtype=np.uint16, mode="r")
    seq_len = int(cfg.get("max_sequence_length", cfg.get("context_length", 2048)))
    if len(data) <= seq_len + 1:
        raise SystemExit("Encoded dataset is too small for the configured sequence length.")

    if rank == 0:
        print(f"MiniGPT parameters: {actual_count:,} | GPUs: {world_size} | sequence: {seq_len}", flush=True)
        print(f"Dataset tokens: {len(data):,} | BF16 weight storage: {actual_count * 2 / 1024**3:.2f} GiB", flush=True)

    model = MiniGPTForCausalLM(cfg)
    if cfg.get("fsdp_activation_checkpointing", True):
        checkpoint_fn = partial(
            checkpoint_wrapper,
            checkpoint_impl=CheckpointImpl.NO_REENTRANT,
        )
        apply_activation_checkpointing(
            model,
            checkpoint_wrapper_fn=checkpoint_fn,
            check_fn=lambda module: isinstance(module, TransformerBlock),
        )
        if rank == 0:
            print("Activation checkpointing: enabled per TransformerBlock", flush=True)

    auto_wrap = partial(transformer_auto_wrap_policy, transformer_layer_cls={TransformerBlock})
    precision = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, buffer_dtype=torch.bfloat16)
    model = FSDP(
        model,
        auto_wrap_policy=auto_wrap,
        mixed_precision=precision,
        device_id=device,
        use_orig_params=True,
        limit_all_gathers=True,
        sync_module_states=False,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.95), weight_decay=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.steps))
    start_step = 0
    if args.resume_from:
        checkpoint_path = Path(args.resume_from)
        if not checkpoint_path.exists():
            raise SystemExit(f"Resume checkpoint not found: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        full_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, full_cfg):
            model.load_state_dict(checkpoint["model"])
            if "optimizer" not in checkpoint:
                raise SystemExit("Checkpoint lacks optimizer state; staged resume is unavailable.")
            optimizer_state = FSDP.optim_state_dict_to_load(model, optimizer, checkpoint["optimizer"])
            optimizer.load_state_dict(optimizer_state)
        if args.reset_scheduler:
            for group in optimizer.param_groups:
                group["lr"] = args.learning_rate
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.steps))
        elif "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        start_step = int(checkpoint.get("step", 0))
        if rank == 0:
            print(f"Resumed from {checkpoint_path} at step {start_step}", flush=True)
    model.train()

    for step in range(start_step + 1, start_step + args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        running_loss = torch.zeros((), device=device)
        for _ in range(args.grad_accum):
            x, y = get_batch(data, args.batch_size, seq_len, device)
            with model.no_sync() if _ < args.grad_accum - 1 else torch.enable_grad():
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, cfg["vocab_size"]), y.reshape(-1))
                (loss / args.grad_accum).backward()
            running_loss += loss.detach() / args.grad_accum

        model.clip_grad_norm_(1.0)
        optimizer.step()
        scheduler.step()
        if step % args.log_every == 0 or step == start_step + 1:
            dist.all_reduce(running_loss, op=dist.ReduceOp.AVG)
            if rank == 0:
                print(f"step {step}/{args.steps} | loss {running_loss.item():.4f}", flush=True)
        if step % args.save_every == 0 or step == args.steps:
            save_checkpoint(
                model, optimizer, scheduler, step, float(running_loss.item()),
                args.stage, Path(args.out) / "latest.pt", rank,
            )

    if rank == 0:
        print("Pretraining run finished. Evaluate on a held-out corpus before claiming useful language ability.", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
