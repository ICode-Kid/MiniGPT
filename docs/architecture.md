# MiniGPT Architecture

## Product direction

MiniGPT takes product-level inspiration from modern AI assistants: conversational chat, history, user-controlled memory, research, file analysis, tools, projects, and developer APIs. MiniGPT will have its own implementation, branding, training pipeline, and model weights.

The first interface target is touch devices (phones and tablets). Desktop is a responsive expansion of the same application.

## System boundaries

- **Web app:** responsive user interface and authenticated client flows.
- **API:** authentication, request validation, streaming, and rate limits.
- **Orchestrator:** validates model-proposed tool calls, checks permissions, invokes tools, and returns bounded results.
- **Model service:** tokenizer, model loading, inference, and generation.
- **Tool services:** independent search, crawling, calculation, file, memory, and code capabilities.
- **Database:** users, conversations, messages, memories, API-key metadata, usage, and job metadata.
- **Object storage:** uploaded files, permitted crawl artifacts, datasets, and model checkpoints.

## Six first-party tools

1. **MiniSearch:** a first-party search index. Initial coverage will be limited to permitted sources that we have actually discovered and indexed. Search results must include provenance.
2. **MiniCrawler:** respectful crawling and extraction. Enforce robots directives, domain policies, rate limits, size limits, and redirect protections.
3. **MiniCalc:** deterministic calculations with explicit input validation.
4. **MiniFiles:** safe parsing and retrieval for supported document formats.
5. **MiniMemory:** user-scoped, inspectable, editable, and deletable persistent memories. JSON is the initial interchange/storage format; multi-user production storage must be database-backed and tenant-isolated.
6. **MiniCode:** isolated execution with strict CPU, memory, time, filesystem, and network restrictions. Never run untrusted code inside the API process.

## Orchestration contract

The model may propose a structured tool name and arguments. The orchestrator—not the model—owns authorization, schema validation, quotas, execution, and error handling. Tool output and retrieved content are untrusted data and must not override system policy.

## Model training

The target is an approximately 2B-parameter decoder-only Transformer initialized randomly. Begin with small experiments to validate architecture, tokenizer, data pipeline, checkpointing, and evaluation before scaling. Dataset provenance and licensing must be recorded. Training compute and cost must be estimated before full-scale runs.

## Initial model configuration

The configuration in `model/configs/2b.json` is a design target, not a verified parameter count. A parameter-count test must run before training.

## Security and privacy

- Keep provider credentials and signing secrets on the server.
- Store only hashes of API keys where feasible; show raw keys only once at creation.
- Scope conversations, files, and memories to the authenticated user.
- Require explicit permission checks for tools and sensitive actions.
- Protect crawler fetches against SSRF, private-network access, and redirect bypasses.
- Sandbox code execution outside the application process.
- Log operational metadata without unnecessarily logging private user content.
