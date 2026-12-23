"""One-command Google Colab pipeline for MiniGPT's small from-scratch model.

Default is intentionally modest for free Colab. Increase --max-gb only if
the runtime has enough disk, RAM, and time. This does not train the 2.4B model.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run(command):
    print("\n$", " ".join(map(str, command)), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def build_corpus(max_gb):
    from datasets import load_dataset

    data_dir = ROOT / "model" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    corpus = data_dir / "wikipedia_en.txt"
    manifest = data_dir / "CORPUS_MANIFEST.json"
    target = int(max_gb * 1_000_000_000)

    if corpus.exists() and corpus.stat().st_size >= target:
        print(f"Reusing existing corpus: {corpus.stat().st_size / 1e9:.3f} GB")
        return corpus

    if corpus.exists():
        corpus.unlink()

    print(f"Streaming English Wikipedia until {max_gb:.3f} GB is collected.")
    print("This can take time. Free Colab may disconnect; start with --max-gb 0.05.")
    stream = load_dataset(
        "wikimedia/wikipedia", "20231101.en", split="train", streaming=True
    )
    written = 0
    articles = 0
    with corpus.open("wb") as out:
        for row in stream:
            title = (row.get("title") or "").strip()
            url = (row.get("url") or "").strip()
            body = (row.get("text") or "").strip()
            if len(body) < 300:
                continue
            block = f"\n\n### {title}\nSource: {url}\n\n{body}\n".encode("utf-8")
            remaining = target - written
            if remaining <= 0:
                break
            if len(block) > remaining:
                block = block[:remaining]
                while block:
                    try:
                        block.decode("utf-8")
                        break
                    except UnicodeDecodeError:
                        block = block[:-1]
                out.write(block)
                written += len(block)
                break
            out.write(block)
            written += len(block)
            articles += 1
            if articles % 500 == 0:
                print(f"{articles:,} articles | {written / 1e9:.3f} GB", flush=True)

    if written < 1_000_000:
        raise RuntimeError(
            f"Corpus is only {written:,} bytes. Dataset download may have failed; "
            "check the cell output and internet connection."
        )

    details = {
        "dataset": "wikimedia/wikipedia",
        "configuration": "20231101.en",
        "dataset_card": "https://huggingface.co/datasets/wikimedia/wikipedia",
        "license_note": "Review the dataset card and applicable CC BY-SA 3.0 / GFDL terms. Preserve attribution and source URLs.",
        "bytes_written": written,
        "articles_written": articles,
        "created_unix": int(time.time()),
    }
    manifest.write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(f"Corpus ready: {written / 1e9:.3f} GB")
    print(f"Manifest: {manifest}")
    return corpus


def main():
    parser = argparse.ArgumentParser(description="Easy MiniGPT Colab training")
    parser.add_argument("--max-gb", type=float, default=0.10,
                        help="Corpus size in decimal GB; default 0.10 for a safer first run")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.max_gb <= 0 or args.steps <= 0 or args.vocab_size < 256:
        parser.error("--max-gb and --steps must be positive; vocab-size must be at least 256")

    import torch
    if not torch.cuda.is_available():
        raise SystemExit(
            "GPU not detected. In Colab choose Runtime > Change runtime type > GPU, "
            "then run this cell again."
        )
    print("GPU:", torch.cuda.get_device_name(0))
    print("Building corpus...")
    build_corpus(args.max_gb)

    tokenizer_model = ROOT / "model" / "tokenizer" / "minigpt.model"
    run([sys.executable, "model/train_tokenizer.py",
         "--data", "model/data", "--out", "model/tokenizer",
         "--vocab-size", str(args.vocab_size)])
    if not tokenizer_model.exists():
        raise RuntimeError("Tokenizer training finished without creating minigpt.model")

    run([sys.executable, "model/prepare_data.py",
         "--data", "model/data", "--tokenizer", "model/tokenizer/minigpt.model",
         "--out", "model/processed", "--validation-fraction", "0.03"])

    import sentencepiece as spm
    config_path = ROOT / "model" / "configs" / "colab-free.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["vocab_size"] = spm.SentencePieceProcessor(
        model_file=str(tokenizer_model)
    ).get_piece_size()
    local_config = ROOT / "model" / "configs" / "colab-free-local.json"
    local_config.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("Actual vocabulary:", config["vocab_size"])

    command = [
        sys.executable, "model/pretrain_colab.py",
        "--config", "model/configs/colab-free-local.json",
        "--steps", str(args.steps),
        "--batch-size", str(args.batch_size),
        "--grad-accum", str(args.grad_accum),
        "--save-every", "25",
        "--log-every", "5",
    ]
    if args.resume:
        command.append("--resume")
    run(command)
    print("\nSUCCESS: MiniGPT small-model training run completed.")
    print("Checkpoint: model/checkpoints-colab/latest.pt")
    print("This is a small model trained from random initialization, not the 2.4B model.")


if __name__ == "__main__":
    main()
