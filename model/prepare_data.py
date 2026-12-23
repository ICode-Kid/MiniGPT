"""Encode authorized text into a flat uint16 token stream for pretraining."""
import argparse
from pathlib import Path
import numpy as np
from tokenizer import MiniGPTTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="model/data")
    parser.add_argument("--tokenizer", default="model/tokenizer/minigpt.model")
    parser.add_argument("--out", default="model/processed")
    parser.add_argument("--validation-fraction", type=float, default=0.01)
    args = parser.parse_args()
    if not 0.0 < args.validation_fraction < 0.5:
        raise SystemExit("--validation-fraction must be between 0 and 0.5")

    files = sorted(Path(args.data).rglob("*.txt"))
    if not files:
        raise SystemExit("No authorized UTF-8 .txt files found.")
    tokenizer = MiniGPTTokenizer(args.tokenizer)
    chunks = []
    for path in files:
        ids = tokenizer.encode(path.read_text(encoding="utf-8"))
        if ids:
            chunks.extend(ids)
            chunks.append(3)  # SentencePiece EOS id configured during training.
        print(f"{path.name}: {len(ids):,} tokens")

    values = np.asarray(chunks, dtype=np.uint16)
    split = int(len(values) * (1.0 - args.validation_fraction))
    if split < 2 or len(values) - split < 2:
        raise SystemExit("Corpus is too small to create train and validation splits.")
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    values[:split].tofile(output / "train.bin")
    values[split:].tofile(output / "valid.bin")
    print(f"Train tokens: {split:,}; validation tokens: {len(values)-split:,}")
    print(f"Saved token streams to {output}")


if __name__ == "__main__":
    main()
