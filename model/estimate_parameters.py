import argparse
import json
from pathlib import Path

from transformer import count_parameters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="model/configs/2.4b.json")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    total = count_parameters(cfg)
    print("Model:", cfg.get("model_name", "MiniGPT"))
    print(f"Exact implementation parameter count: {total:,}")
    print(f"Parameter count: {total / 1e9:.6f}B")
    target = cfg.get("target_parameters")
    if target:
        difference = total - target
        print(f"Difference from target: {difference:+,} ({difference / target * 100:+.3f}%)")
    bf16_gib = total * 2 / (1024 ** 3)
    print(f"BF16 weights only: {bf16_gib:.2f} GiB")
    print("Weights-only estimate excludes gradients, optimizer states, activations, and runtime overhead.")
    print("This command does not instantiate or train the model.")


if __name__ == "__main__":
    main()
