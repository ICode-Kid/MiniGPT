"""Train MiniGPT's SentencePiece BPE tokenizer from authorized UTF-8 text."""
import argparse
from tokenizer import train_tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="model/data")
    parser.add_argument("--out", default="model/tokenizer")
    parser.add_argument("--vocab-size", type=int, default=32000)
    args = parser.parse_args()
    train_tokenizer(args.data, args.out, args.vocab_size)


if __name__ == "__main__":
    main()
