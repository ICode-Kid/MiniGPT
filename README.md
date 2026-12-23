# MiniGPT

MiniGPT is a touch-first, web-based AI platform built around a language model trained from random initialization.

## Project goals

- Train and evaluate an approximately 2B-parameter decoder-only language model from scratch.
- Build a responsive, touch-first chat application.
- Develop six first-party tools: MiniSearch, MiniCrawler, MiniCalc, MiniFiles, MiniMemory, and MiniCode.
- Provide MiniAPI, MiniKeys, and MiniOrchestrator.
- Keep model training, inference, and web application infrastructure independently deployable.

## Repository layout

- `apps/web` — Next.js touch-first web application.
- `model` — model architecture, tokenizer, training, evaluation, and inference.
- `services/api` — application API.
- `services/orchestrator` — validated tool orchestration.
- `services/tools` — first-party tool services.
- `database` — schemas and migrations.
- `infrastructure` — deployment and GPU training configuration.
- `docs` — architecture and engineering decisions.
- `tests` — automated tests.

## Development principles

1. Build and test small prototypes before scaling training to 2B parameters.
2. Never claim the model is trained until checkpoints and evaluations verify it.
3. Keep secrets server-side; never commit credentials or datasets with unclear licenses.
4. Treat web pages, uploaded documents, and tool outputs as untrusted input.
5. Isolate code execution and enforce resource limits.
6. Keep user data private and tenant-scoped.

## Status

Architecture and scaffold phase. No trained MiniGPT model or production services are included yet.

See [docs/architecture.md](docs/architecture.md) for the initial system design.
