"""Stream authorized text into train/validation uint16 token files with progress."""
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
    parser.add_argument("--progress-every", type=int, default=10000,
                        help="Print progress every N input lines")
    args = parser.parse_args()
    if not 0.0 < args.validation_fraction < 0.5:
        raise SystemExit("--validation-fraction must be between 0 and 0.5")
    if args.progress_every < 1:
        raise SystemExit("--progress-every must be positive")

    files = sorted(
        p for p in Path(args.data).rglob("*.txt")
        if "manifest" not in p.name.lower()
    )
    if not files:
        raise SystemExit("No UTF-8 .txt training files found.")

    tokenizer = MiniGPTTokenizer(args.tokenizer)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    train_path = output / "train.bin"
    valid_path = output / "valid.bin"

    validation_stride = max(2, round(1.0 / args.validation_fraction))
    train_count = 0
    valid_count = 0
    line_number = 0
    empty_count = 0

    with train_path.open("wb") as train_file, valid_path.open("wb") as valid_file:
        for path in files:
            print(f"Encoding {path.name} ({path.stat().st_size / 1e6:.1f} MB)...", flush=True)
            with path.open("r", encoding="utf-8", errors="strict") as source:
                for line in source:
                    line_number += 1
                    ids = tokenizer.encode(line)
                    if not ids:
                        empty_count += 1
                    else:
                        ids.append(3)  # EOS token
                        values = np.asarray(ids, dtype=np.uint16)
                        if line_number % validation_stride == 0:
                            values.tofile(valid_file)
                            valid_count += len(values)
                        else:
                            values.tofile(train_file)
                            train_count += len(values)

                    if line_number % args.progress_every == 0:
                        print(
                            f"  lines: {line_number:,} | train tokens: {train_count:,} "
                            f"| validation tokens: {valid_count:,}",
                            flush=True,
                        )

            print(
                f"Finished {path.name} | train tokens: {train_count:,} "
                f"| validation tokens: {valid_count:,}",
                flush=True,
            )

    if train_count < 2 or valid_count < 2:
        raise SystemExit(
            "Not enough text to create both splits. Add more training text or use a smaller validation fraction."
        )

    print(f"Encoding complete. Empty lines: {empty_count:,}", flush=True)
    print(f"Train tokens: {train_count:,}; validation tokens: {valid_count:,}", flush=True)
    print(f"Saved streaming token files to {output}", flush=True)


if __name__ == "__main__":
    main()
