# MiniGPT API

Planned implementation: Python and FastAPI.

Responsibilities:
- Authentication and session validation.
- Request validation and rate limiting.
- Streaming chat responses.
- Conversation and file metadata access.
- API-key lifecycle and usage accounting.
- Permission-checked calls to MiniOrchestrator.

Secrets must remain server-side. Do not expose internal service credentials to the browser.
