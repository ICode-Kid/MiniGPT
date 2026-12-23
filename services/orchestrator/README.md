# MiniOrchestrator

The orchestrator is the trusted control plane between model output and tools.

Responsibilities:
- Parse structured tool proposals.
- Validate tool names and argument schemas.
- Check user permissions and quotas.
- Invoke only registered tools.
- Apply timeouts and output-size limits.
- Treat all tool output as untrusted.
- Return structured results or safe errors to the model.

The model must never directly execute arbitrary commands or bypass orchestrator policy.
