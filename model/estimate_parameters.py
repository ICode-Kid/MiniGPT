import argparse
import json
from pathlib import Path


def estimate(cfg):
    d = cfg["hidden_size"]
    layers = cfg["num_layers"]
    vocab = cfg["vocab_size"]
    ffn = cfg["intermediate_size"]
    heads = cfg["num_attention_heads"]
    kv_heads = cfg.get("num_key_value_heads", heads)

    if d % heads != 0:
        raise ValueError("hidden_size must be divisible by num_attention_heads")
    if heads % kv_heads != 0:
        raise ValueError("num_attention_heads must be divisible by num_key_value_heads")

    # This estimate assumes standard full-width Q/K/V/O projections when
    # num_key_value_heads == num_attention_heads, SwiGLU, RMSNorm, no biases,
    # and separate input/output embedding matrices when embeddings are untied.
    if kv_heads != heads:
        raise NotImplementedError(
            "Grouped-query attention is not yet supported by this estimator."
        )
    attention = 4 * d * d
    swiglu = 3 * d * ffn
    norms = 2 * d * layers + d
    embeddings = vocab * d
    output = 0 if cfg.get("tie_word_embeddings", False) else vocab * d
    total = layers * (attention + swiglu) + norms + embeddings + output
    return {
        "attention_parameters": layers * attention,
        "swiglu_parameters": layers * swiglu,
        "normalization_parameters": norms,
        "embedding_parameters": embeddings,
        "output_head_parameters": output,
        "total_parameters": total,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="model/configs/2.4b.json")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    result = estimate(cfg)
    print("Model:", cfg["model_name"])
    for name, count in result.items():
        print(f"{name}: {count:,}")
    print(f"Total: {result['total_parameters'] / 1e9:.4f}B parameters")
    target = cfg.get("target_parameters")
    if target:
        difference = result["total_parameters"] - target
        print(f"Difference from target: {difference:+,} parameters")
    print("NOTE: Estimate only; verify against the implemented model before training.")


if __name__ == "__main__":
    main()
