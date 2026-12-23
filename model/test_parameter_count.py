import json
from pathlib import Path

from transformer import count_parameters, parameter_breakdown


def main():
    path = Path("model/configs/2.4b.json")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    parts = parameter_breakdown(cfg)
    calculated = sum(parts.values())
    expected = cfg["expected_parameters"]

    assert calculated == expected, (
        f"Expected {expected:,} parameters, calculated {calculated:,}"
    )
    assert count_parameters(cfg) == expected
    assert parts["token_embeddings"] == cfg["vocab_size"] * cfg["hidden_size"]
    assert parts["lm_head"] == cfg["vocab_size"] * cfg["hidden_size"]
    assert parts["attention"] == 761_266_176
    assert parts["swiglu"] == 1_453_326_336
    assert parts["normalization"] == 137_984

    print("2.4B parameter-count regression: PASS")
    for key, value in parts.items():
        print(f"{key}: {value:,}")
    print(f"exact_total: {calculated:,}")
    print(f"rounded_label: {calculated / 1e9:.3f}B")


if __name__ == "__main__":
    main()
