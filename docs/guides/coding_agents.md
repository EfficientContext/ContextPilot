# Codex and Claude Code over HTTP

Run one local proxy per provider. These commands use the API credentials supplied by the client. Bind to loopback and keep the proxy local to one user. No credentials need to go into a config file.

## Codex CLI

```sh
python -m contextpilot.server.http_server --host 127.0.0.1 --port 8765 --cloud-provider openai
```

Add the following provider to `~/.codex/config.toml`.

```toml
[model_providers.contextpilot]
name = "ContextPilot"
base_url = "http://127.0.0.1:8765/v1"
env_key = "OPENAI_API_KEY"
wire_api = "responses"
```

With `OPENAI_API_KEY` set in your shell, run `codex -c 'model_provider="contextpilot"'`. This uses HTTP streaming on `/v1/responses`. Repeated text blocks in function outputs can be replaced by references to earlier blocks in the same request.

## Claude Code

```sh
python -m contextpilot.server.http_server --host 127.0.0.1 --port 8766 --cloud-provider anthropic
```

With `ANTHROPIC_API_KEY` set, run `ANTHROPIC_BASE_URL=http://127.0.0.1:8766 claude`. The client adds `/v1/messages` and `/v1/messages/count_tokens`. Token counting uses the submitted prompt. Messages can be optimized before inference, so actual usage can differ.

## Scope

This setup covers API-key clients and HTTP/SSE. It does not implement subscription sign-in or a WebSocket transport. To return to direct access, omit the per-command override.
