# Security Policy

## Reporting

Please do not publish secrets, private user data, or exploitable vulnerabilities in public issues. Report security concerns privately to the repository owner.

## Baseline requirements

- Never commit API keys, passwords, tokens, private keys, or production environment files.
- Validate and authorize every tool invocation server-side.
- Enforce tenant isolation for user data.
- Treat retrieved webpages, uploaded files, and model-generated tool arguments as untrusted.
- Apply SSRF protections to URL fetching.
- Run untrusted code only in a dedicated sandbox with strict resource and network restrictions.
- Use least-privilege service credentials and rotate exposed credentials.
