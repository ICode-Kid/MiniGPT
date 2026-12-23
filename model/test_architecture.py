import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from transformer import MiniGPTForCausalLM, count_parameters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="model/configs/architecture-test.json")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    model = MiniGPTForCausalLM(cfg)
    expected = count_parameters(cfg)
    actual = sum(parameter.numel() for parameter in model.parameters())
    if actual != expected:
        raise AssertionError(f"Parameter count mismatch: model={actual:,}, formula={expected:,}")

    batch = 2
    length = min(32, cfg.get("max_sequence_length", cfg.get("context_length", 128)))
    ids = torch.randint(0, cfg["vocab_size"], (batch, length))
    logits = model(ids)
    if logits.shape != (batch, length, cfg["vocab_size"]):
        raise AssertionError(f"Unexpected logits shape: {tuple(logits.shape)}")

    targets = torch.randint(0, cfg["vocab_size"], (batch, length))
    loss = F.cross_entropy(logits.reshape(-1, cfg["vocab_size"]), targets.reshape(-1))
    loss.backward()

    model.eval()
    prefix = ids[:, :8]
    altered = ids[:, :10].clone()
    altered[:, 8:] = torch.randint(0, cfg["vocab_size"], altered[:, 8:].shape)
    with torch.no_grad():
        first = model(prefix)
        second = model(altered)[:, :8]
    if not torch.allclose(first, second, atol=2e-4, rtol=2e-4):
        raise AssertionError("Causal attention check failed: future tokens affected earlier logits")

    print("Architecture test: PASS")
    print(f"Parameters: {actual:,}")
    print(f"Output shape: {tuple(logits.shape)}")
    print(f"Test loss: {loss.item():.4f}")
    print("Forward, backward, parameter count, and causal-mask checks passed.")
    print("This test uses a tiny test config; it does not train the 2.4B model.")


if __name__ == "__main__":
    main()
