import argparse
import json
import math
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class ByteTokenizer:
    """Temporary UTF-8 byte tokenizer; vocabulary size is 256."""
    vocab_size = 256

    def encode(self, text):
        return list(text.encode("utf-8", errors="replace"))


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.n1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.n2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, x, mask):
        h = self.n1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        return x + self.mlp(self.n2(x))


class MiniGPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg["hidden_size"]
        self.context = cfg["context_length"]
        self.tok = nn.Embedding(ByteTokenizer.vocab_size, width)
        self.pos = nn.Embedding(self.context, width)
        self.blocks = nn.ModuleList(
            Block(width, cfg["num_heads"]) for _ in range(cfg["num_layers"])
        )
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, ByteTokenizer.vocab_size, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, ids):
        length = ids.shape[1]
        if length > self.context:
            raise ValueError("Input exceeds configured context length")
        pos = torch.arange(length, device=ids.device)
        x = self.tok(ids) + self.pos(pos)[None, :, :]
        mask = torch.triu(
            torch.ones(length, length, device=ids.device, dtype=torch.bool),
            diagonal=1,
        )
        for block in self.blocks:
            x = block(x, mask)
        return self.head(self.norm(x))


@torch.no_grad()
def estimate_loss(model, source, cfg, device):
    model.eval()
    losses = []
    ctx = cfg["context_length"]
    batch_size = cfg["batch_size"]
    eval_batches = cfg.get("eval_batches", 10)
    for _ in range(eval_batches):
        starts = torch.randint(0, len(source) - ctx - 1, (batch_size,))
        x = torch.stack([source[int(i):int(i) + ctx] for i in starts]).to(device)
        y = torch.stack([source[int(i) + 1:int(i) + ctx + 1] for i in starts]).to(device)
        logits = model(x)
        losses.append(F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)).item())
    model.train()
    return sum(losses) / len(losses)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="model/configs/smoke-test.json")
    p.add_argument("--data", default="model/data")
    p.add_argument("--out", default="model/checkpoints")
    p.add_argument("--steps", type=int)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    random.seed(cfg.get("seed", 42))
    torch.manual_seed(cfg.get("seed", 42))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.get("seed", 42))
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    files = sorted(Path(args.data).rglob("*.txt"))
    if not files:
        raise SystemExit("Add permitted UTF-8 .txt files to " + args.data)

    tokenizer = ByteTokenizer()
    values = []
    for file in files:
        values.extend(tokenizer.encode(file.read_text(encoding="utf-8", errors="replace")))

    tokens = torch.tensor(values, dtype=torch.long)
    ctx = cfg["context_length"]
    if len(tokens) < ctx * 2 + 2:
        raise SystemExit(
            f"Dataset too small ({len(tokens)} bytes). Need at least {ctx * 2 + 2}; "
            "add more text or reduce context_length."
        )

    cut = max(ctx + 2, min(int(len(tokens) * cfg.get("train_fraction", 0.95)),
                           len(tokens) - ctx - 2))
    train, valid = tokens[:cut], tokens[cut:]

    def batch(source):
        starts = torch.randint(0, len(source) - ctx - 1, (cfg["batch_size"],))
        x = torch.stack([source[int(i):int(i) + ctx] for i in starts]).to(device)
        y = torch.stack([source[int(i) + 1:int(i) + ctx + 1] for i in starts]).to(device)
        return x, y

    model = MiniGPT(cfg).to(device)
    count = sum(x.numel() for x in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["learning_rate"],
        weight_decay=cfg.get("weight_decay", 0.1),
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "latest.pt"
    best_checkpoint = out / "best.pt"
    step0 = 0
    best_valid = float("inf")

    if args.resume and checkpoint.exists():
        state = torch.load(checkpoint, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step0 = state["step"] + 1
        best_valid = state.get("best_valid_loss", best_valid)
        print("Resumed from step", step0)

    total_steps = args.steps if args.steps is not None else cfg["max_steps"]
    if total_steps <= step0:
        raise SystemExit(
            f"Requested total steps ({total_steps}) must be greater than "
            f"the checkpoint step ({step0})."
        )

    print(
        "Device:", device,
        "| parameters:", format(count, ","),
        "| training bytes:", len(train),
        "| validation bytes:", len(valid),
    )
    print("Tokenizer: UTF-8 bytes (256 tokens); experimental baseline only.")

    model.train()
    for step in range(step0, total_steps):
        x, y = batch(train)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        should_evaluate = (
            (step + 1) % cfg.get("eval_every", 50) == 0
            or step == step0
            or step == total_steps - 1
        )
        if should_evaluate:
            valid_loss = estimate_loss(model, valid, cfg, device)
            print(
                f"step {step + 1}/{total_steps} | "
                f"train loss {loss.item():.4f} | "
                f"validation loss {valid_loss:.4f} | "
                f"validation perplexity {math.exp(min(valid_loss, 20)):.2f}"
            )
            if valid_loss < best_valid:
                best_valid = valid_loss
                torch.save(
                    {
                        "step": step,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "config": cfg,
                        "parameter_count": count,
                        "best_valid_loss": best_valid,
                    },
                    best_checkpoint,
                )
                print("Saved best checkpoint:", best_checkpoint)

        if (step + 1) % cfg.get("save_every", 100) == 0 or step == total_steps - 1:
            torch.save(
                {
                    "step": step,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": cfg,
                    "parameter_count": count,
                    "best_valid_loss": best_valid,
                },
                checkpoint,
            )
            print("Saved latest checkpoint:", checkpoint)

    print("Training run complete. Review validation loss before increasing training.")
    print("This is still an experimental small model, not the 2B production model.")


if __name__ == "__main__":
    main()
