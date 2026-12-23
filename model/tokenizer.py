"""SentencePiece tokenizer wrapper for MiniGPT pretraining."""
from pathlib import Path
import sentencepiece as spm


class MiniGPTTokenizer:
    def __init__(self, model_path):
        self.processor = spm.SentencePieceProcessor(model_file=str(model_path))
        self.vocab_size = self.processor.get_piece_size()

    def encode(self, text):
        return self.processor.encode(text, out_type=int)

    def decode(self, ids):
        return self.processor.decode([int(x) for x in ids])


def train_tokenizer(data_dir, output_dir, vocab_size=32000):
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(data_dir.rglob("*.txt"))
    if not files:
        raise SystemExit(f"No UTF-8 .txt training files found in {data_dir}")
    prefix = output_dir / "minigpt"
    spm.SentencePieceTrainer.train(
        input=[str(p) for p in files],
        model_prefix=str(prefix),
        vocab_size=int(vocab_size),
        model_type="bpe",
        character_coverage=0.9995,
        hard_vocab_limit=False,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        input_sentence_size=2000000,
        shuffle_input_sentence=True,
    )
    model = output_dir / "minigpt.model"
    print(f"Tokenizer saved: {model}")
    print(f"Actual vocabulary size: {spm.SentencePieceProcessor(model_file=str(model)).get_piece_size()}")
    return model
