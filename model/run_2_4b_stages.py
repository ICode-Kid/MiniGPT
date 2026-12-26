"""Run MiniGPT 2.4B through five sequential curriculum stages.

All source text is fetched automatically from the configured public dataset.
No local corpus upload is required. Checkpoints can be placed in Google Drive
from the Colab notebook so stages survive runtime resets.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = [
    {"name": "foundation", "seq_len": 512, "lr": 2.0e-4},
    {"name": "knowledge", "seq_len": 768, "lr": 1.5e-4},
    {"name": "reasoning", "seq_len": 1024, "lr": 1.0e-4},
    {"name": "long_context", "seq_len": 1536, "lr": 7.5e-5},
    {"name": "consolidation", "seq_len": 2048, "lr": 5.0e-5},
]


def run(command):
    print("\n$", " ".join(map(str, command)), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def prepare(args):
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required. Select a multi-GPU runtime.")
    count = torch.cuda.device_count()
    if count < 2:
        raise SystemExit(
            f"2.4B staged training requires at least 2 visible GPUs; found {count}. "
            "A free single-T4 Colab session cannot run this model."
        )
    print("GPUs:", [torch.cuda.get_device_name(i) for i in range(count)], flush=True)

    sys.path.insert(0, str(ROOT / "model"))
    from run_colab import build_corpus
    build_corpus(args.max_gb)

    run([
        sys.executable, "model/train_tokenizer.py",
        "--data", "model/data", "--out", "model/tokenizer",
        "--vocab-size", "32000",
    ])
    import sentencepiece as spm
    tokenizer = ROOT / "model/tokenizer/minigpt.model"
    actual_vocab = spm.SentencePieceProcessor(model_file=str(tokenizer)).get_piece_size()
    if actual_vocab != 32000:
        raise SystemExit(
            f"2.4B architecture requires exactly 32,000 tokenizer pieces; got {actual_vocab}. "
            "Increase MAX_GB and rerun preparation."
        )

    run([
        sys.executable, "model/prepare_data.py",
        "--data", "model/data", "--tokenizer", "model/tokenizer/minigpt.model",
        "--out", "model/processed", "--validation-fraction", "0.03",
        "--batch-lines", "512",
    ])
    cfg = json.loads((ROOT / "model/configs/2.4b.json").read_text(encoding="utf-8"))
    from transformer import count_parameters
    actual_params = count_parameters(cfg)
    if actual_params != cfg["expected_parameters"]:
        raise SystemExit("2.4B parameter count verification failed.")
    print(f"Verified architecture: {actual_params:,} parameters", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-gb", type=float, default=1.0)
    parser.add_argument("--steps-per-stage", type=int, default=1000)
    parser.add_argument("--gpus", type=int, default=0)
    parser.add_argument("--start-stage", type=int, default=1, choices=range(1, 6))
    parser.add_argument("--end-stage", type=int, default=5, choices=range(1, 6))
    parser.add_argument("--checkpoint-root", default="model/checkpoints-2.4b")
    parser.add_argument("--skip-data-prep", action="store_true")
    args = parser.parse_args()
    if args.max_gb <= 0 or args.steps_per_stage <= 0 or args.end_stage < args.start_stage:
        parser.error("max-gb and steps-per-stage must be positive; end-stage must be >= start-stage")

    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required.")
    visible = torch.cuda.device_count()
    nproc = args.gpus or visible
    if nproc < 2 or nproc > visible:
        raise SystemExit(f"Need 2 to {visible} GPUs; selected {nproc}.")

    if not args.skip_data_prep:
        prepare(args)

    root = Path(args.checkpoint_root)
    previous = root / f"stage-{args.start_stage - 1}" / "latest.pt" if args.start_stage > 1 else None
    if args.start_stage > 1 and not previous.exists():
        raise SystemExit(
            f"Cannot start stage {args.start_stage}: previous checkpoint is missing: {previous}. "
            "Run earlier stages first or restore their checkpoint folder."
        )

    for index in range(args.start_stage - 1, args.end_stage):
        stage_number = index + 1
        stage = STAGES[index]
        cfg = json.loads((ROOT / "model/configs/2.4b.json").read_text(encoding="utf-8"))
        cfg["max_sequence_length"] = stage["seq_len"]
        cfg["fsdp_activation_checkpointing"] = True
        stage_cfg = ROOT / f"model/configs/2.4b-stage-{stage_number}.json"
        stage_cfg.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        output = root / f"stage-{stage_number}"
        current_stage_checkpoint = output / "latest.pt"
        resuming_same_stage = current_stage_checkpoint.exists()
        resume_checkpoint = current_stage_checkpoint if resuming_same_stage else previous
        command = [
            "torchrun", "--standalone", f"--nproc_per_node={nproc}",
            "model/pretrain.py",
            "--config", str(stage_cfg.relative_to(ROOT)),
            "--data", "model/processed/train.bin",
            "--tokenizer", "model/tokenizer/minigpt.model",
            "--out", str(output.relative_to(ROOT)),
            "--steps", str(args.steps_per_stage),
            "--batch-size", "1",
            "--grad-accum", "16",
            "--learning-rate", str(stage["lr"]),
            "--save-every", "50",
            "--log-every", "10",
            "--stage", str(stage_number),
        ]
        if resume_checkpoint is not None:
            command += ["--resume-from", str(resume_checkpoint.relative_to(ROOT))]
            if not resuming_same_stage:
                command.append("--reset-scheduler")
        print(
            f"\n========== STAGE {stage_number}/5: {stage['name']} | "
            f"sequence {stage['seq_len']} | {args.steps_per_stage} steps ==========",
            flush=True,
        )
        run(command)
        previous = output / "latest.pt"
        if not previous.exists():
            raise SystemExit(f"Stage {stage_number} ended without a checkpoint: {previous}")

    print(f"STAGES {args.start_stage} THROUGH {args.end_stage} FINISHED.", flush=True)
    print(f"Latest checkpoint: {previous}", flush=True)
    if args.end_stage == 5:
        print("ALL FIVE STAGES FINISHED. Final model checkpoint is ready for evaluation.", flush=True)


if __name__ == "__main__":
    main()
