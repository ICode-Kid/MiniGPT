"""Batch-encode UTF-8 text into compact uint16 train/validation token files."""
import argparse
from pathlib import Path

import numpy as np
from tokenizer import MiniGPTTokenizer


def write_encoded_batch(lines, tokenizer, train_file, valid_file,
                        validation_stride, first_line_number):
    # SentencePiece's batch API avoids one Python/native call per line.
    encoded = tokenizer.processor.encode(lines, out_type=int)
    train_count = 0
    valid_count = 0
    empty_count = 0

    for offset, ids in enumerate(encoded):
        line_number = first_line_number + offset
        if not ids:
            empty_count += 1
            continue
        ids.append(3)  # EOS token
        values = np.asarray(ids, dtype=np.uint16)
        if line_number % validation_stride == 0:
            values.tofile(valid_file)
            valid_count += len(values)
        else:
            values.tofile(train_file)
            train_count += len(values)

    return train_count, valid_count, empty_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="model/data")
    parser.add_argument("--tokenizer", default="model/tokenizer/minigpt.model")
    parser.add_argument("--out", default="model/processed")
    parser.add_argument("--validation-fraction", type=float, default=0.03)
    parser.add_argument("--progress-every", type=int, default=10000)
    parser.add_argument("--batch-lines", type=int, default=256)
    args = parser.parse_args()

    if not 0.0 < args.validation_fraction < 0.5:
        raise SystemExit("--validation-fraction must be between 0 and 0.5")
    if args.progress_every < 1 or args.batch_lines < 1:
        raise SystemExit("--progress-every and --batch-lines must be positive")

    files = sorted(
        path for path in Path(args.data).rglob("*.txt")
        if "manifest" not in path.name.lower()
    )
    if not files:
        raise SystemExit(f"No UTF-8 .txt training files found in {args.data}")

    tokenizer = MiniGPTTokenizer(args.tokenizer)
    if tokenizer.vocab_size > np.iinfo(np.uint16).max:
        raise SystemExit("Vocabulary exceeds uint16 capacity; use vocab-size <= 65535.")

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    train_path = output / "train.bin"
    valid_path = output / "valid.bin"
    validation_stride = max(2, round(1.0 / args.validation_fraction))

    total_lines = total_train = total_valid = total_empty = 0
    pending = []

    # Rewrite output files from the beginning on each run; never append stale tokens.
    with train_path.open("wb", buffering=1024 * 1024) as train_file, \
         valid_path.open("wb", buffering=1024 * 1024) as valid_file:
        for path in files:
            print(f"Encoding {path.name} ({path.stat().st_size / 1e6:.1f} MB)...", flush=True)
            with path.open("r", encoding="utf-8", errors="strict") as source:
                for line in source:
                    pending.append(line)
                    if len(pending) >= args.batch_lines:
                        counts = write_encoded_batch(
                            pending, tokenizer, train_file, valid_file,
                            validation_stride, total_lines + 1,
                        )
                        total_train += counts[0]
                        total_valid += counts[1]
                        total_empty += counts[2]
                        total_lines += len(pending)
                        pending.clear()
                        if total_lines % args.progress_every < args.batch_lines:
                            print(
                                f"  lines: {total_lines:,} | train tokens: {total_train:,} "
                                f"| validation tokens: {total_valid:,}",
                                flush=True,
                            )

            if pending:
                counts = write_encoded_batch(
                    pending, tokenizer, train_file, valid_file,
                    validation_stride, total_lines + 1,
                )
                total_train += counts[0]
                total_valid += counts[1]
                total_empty += counts[2]
                total_lines += len(pending)
                pending.clear()

            print(
                f"Finished {path.name} | lines: {total_lines:,} "
                f"| train tokens: {total_train:,} | validation tokens: {total_valid:,}",
                flush=True,
            )

    if total_train < 2 or total_valid < 2:
        raise SystemExit(
            "Not enough tokens for both splits. Add more text or adjust validation-fraction."
        )

    print(
        f"Encoding complete | lines: {total_lines:,} | empty: {total_empty:,} "
        f"| train tokens: {total_train:,} | validation tokens: {total_valid:,}",
        flush=True,
    )
    print(
        f"Files: {train_path} ({train_path.stat().st_size / 1e6:.1f} MB), "
        f"{valid_path} ({valid_path.stat().st_size / 1e6:.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
