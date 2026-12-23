import argparse
import json
from pathlib import Path

from transformer import count_parameters, parameter_breakdown


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="model/configs/2.4b.json")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    parts = parameter_breakdown(cfg)
    total = sum(parts.values())

    print("Model:", cfg.get("model_name", "MiniGPT"))
    print("Trainable parameter breakdown:")
    for name, count in parts.items():
        print(f"  {name}: {count:,}")
    print(f"TOTAL: {total:,}")
    print(f"TOTAL (billions): {total / 1e9:.9f}B")

    expected = cfg.get("expected_parameters")
    if expected is not None:
        print(f"Expected exact count: {expected:,}")
        if total != expected:
            raise SystemExit(
                f"PARAMETER COUNT MISMATCH: config says {expected:,}, "
                f"implementation formula says {total:,}"
            )
        print("Exact-count check: PASS")

    target = cfg.get("target_parameters")
    if target:
        difference = total - target
        print(f"Difference from nominal target: {difference:+,} ({difference / target * 100:+.4f}%)")

    bf16_gib = total * 2 / (1024 ** 3)
    fp32_gib = total * 4 / (1024 ** 3)
    print(f"BF16 weights only: {bf16_gib:.3f} GiB")
    print(f"FP32 weights only: {fp32_gib:.3f} GiB")
    print("Weights-only figures exclude gradients, optimizer state, activations, and runtime memory.")


if __name__ == "__main__":
    main()
