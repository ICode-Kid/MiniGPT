# MiniGPT Architecture

## Product direction

MiniGPT takes product-level inspiration from modern AI assistants: conversational chat, history, user-controlled memory, research, file analysis, tools, and developer APIs. MiniGPT has its own implementation, branding, training pipeline, and model weights.

The first interface target is touch devices (phones and tablets). Desktop is a responsive expansion of the same application.

## System boundaries

- **Web app:** responsive user interface and authenticated client flows.
- **API:** authentication, request validation, streaming, and rate limits.
- **Orchestrator:** validates model-proposed tool calls, checks permissions, invokes tools, and returns bounded results.
- **Model service:** tokenizer, model loading, inference, and generation.
- **Tool services:** independent search, crawling, calculation, file, memory, and code capabilities.
- **Database:** users, conversations, messages, memories, API-key metadata, usage, and job metadata.
- **Object storage:** uploaded files, permitted crawl artifacts, datasets, and model checkpoints.

## Model architecture

The current architecture implementation is in `model/transformer.py` and includes a decoder-only Transformer with RMSNorm, rotary positional embeddings (RoPE), causal scaled-dot-product attention, and SwiGLU feed-forward blocks.

The current `model/configs/2.4b.json` configuration has exactly **2,394,954,496 trainable parameters** according to the implemented modules. This is a 2.4B-class model (2.395B, rounded to 2.4B), not exactly 2,400,000,000 parameters. The exact count is recorded as `expected_parameters` and protected by `model/test_parameter_count.py`.

Run:

    python model/test_parameter_count.py
    python model/estimate_parameters.py --config model/configs/2.4b.json

The count test compares the formula for the large configuration with the fixed expected count. The tiny architecture test instantiates a small model and checks that actual PyTorch parameter tensors match the same formula.

The architecture is implemented but **has not been pretrained**. The existing `model/train.py` is the earlier byte-tokenized experimental trainer and does not train this 2.4B architecture.

Before full-scale training, prepare a production tokenizer matching the 32,000-token vocabulary, documented and deduplicated data with appropriate training rights, sharded distributed training, mixed-precision and optimizer-state planning, activation-checkpointing tests, checkpoint/restart validation, and held-out evaluation. A small local training corpus is only for software tests, not pretraining this model.

## Six first-party tools

1. **MiniSearch:** a first-party search index. Initial coverage will be limited to permitted sources that have actually been discovered and indexed. Search results must include provenance.
2. **MiniCrawler:** respectful crawling and extraction. Enforce robots directives, domain policies, rate limits, size limits, and redirect protections.
3. **MiniCalc:** deterministic calculations with explicit input validation.
4. **MiniFiles:** safe parsing and retrieval for supported document formats.
5. **MiniMemory:** user-scoped, inspectable, editable, and deletable persistent memories. JSON is the initial interchange/storage format; multi-user production storage must be database-backed and tenant-isolated.
6. **MiniCode:** isolated execution with strict CPU, memory, time, filesystem, and network restrictions. Never run untrusted code inside the API process.

## Orchestration contract

The model may propose a structured tool name and arguments. The orchestrator—not the model—owns authorization, schema validation, quotas, execution, and error handling. Tool output and retrieved content are untrusted data and must not override system policy.

## Security and privacy

- Keep provider credentials and signing secrets on the server.
- Store only hashes of API keys where feasible; show raw keys only once at creation.
- Scope conversations, files, and memories to the authenticated user.
- Require explicit permission checks for tools and sensitive actions.
- Protect crawler fetches against SSRF, private-network access, and redirect bypasses.
- Sandbox code execution outside the application process.
- Log operational metadata without unnecessarily logging private user content.
