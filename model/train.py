import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class ByteTokenizer:
    vocab_size = 256

    def encode(self, text):
        return list(text.encode("utf-8", errors="replace"))


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.n1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.n2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                 nn.Linear(4 * width, width))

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
        self.tok = nn.Embedding(256, width)
        self.pos = nn.Embedding(self.context, width)
        self.blocks = nn.ModuleList(
            Block(width, cfg["num_heads"]) for _ in range(cfg["num_layers"])
        )
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 256, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, ids):
        length = ids.shape[1]
        if length > self.context:
            raise ValueError("Input exceeds configured context length")
        pos = torch.arange(length, device=ids.device)
        x = self.tok(ids) + self.pos(pos)[None, :, :]
        mask = torch.triu(torch.ones(length, length, device=ids.device,
                                     dtype=torch.bool), diagonal=1)
        for block in self.blocks:
            x = block(x, mask)
        return self.head(self.norm(x))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="model/configs/smoke-test.json")
    p.add_argument("--data", default="model/data")
    p.add_argument("--out", default="model/checkpoints")
    p.add_argument("--steps", type=int)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    random.seed(cfg.get("seed", 42))
    torch.manual_seed(cfg.get("seed", 42))
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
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
        raise SystemExit("Dataset too small: add more text or reduce context_length")
    cut = int(len(tokens) * 0.95)
    train, valid = tokens[:cut], tokens[cut:]
    if len(valid) <= ctx + 1:
        valid = train

    def batch(source):
        starts = torch.randint(0, len(source) - ctx - 1, (cfg["batch_size"],))
        x = torch.stack([source[int(i):int(i) + ctx] for i in starts]).to(device)
        y = torch.stack([source[int(i) + 1:int(i) + ctx + 1] for i in starts]).to(device)
        return x, y

    model = MiniGPT(cfg).to(device)
    count = sum(x.numel() for x in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                  weight_decay=cfg.get("weight_decay", 0.1))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "latest.pt"
    step0 = 0
    if args.resume and checkpoint.exists():
        state = torch.load(checkpoint, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step0 = state["step"] + 1

    steps = args.steps or cfg["max_steps"]
    print("Device:", device, "| parameters:", format(count, ","),
          "| training bytes:", len(train))
    model.train()
    for step in range(step0, steps):
        x, y = batch(train)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % cfg.get("log_every", 10) == 0 or step == steps - 1:
            print("step", step + 1, "/", steps, "loss", round(loss.item(), 4))
        if (step + 1) % cfg.get("save_every", 100) == 0 or step == steps - 1:
            torch.save({"step": step, "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(), "config": cfg,
                        "parameter_count": count}, checkpoint)
            print("Saved", checkpoint)
    print("Experimental baseline complete; this is not the 2B production model.")


if __name__ == "__main__":
    main()
