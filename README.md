# Agentic ML Platform

Reference implementation for [Machine Learning for Agentic AI Systems](https://github.com/danraid/Machine-Learning-for-Agentic-AI-Systems). Goal: a typed, provider-independent prompt-to-prediction platform with isolated ML execution, evaluation, serving and monitoring. This public repository must contain only authorised public/synthetic data and original code; never secrets or private enterprise traces.

Initialisation milestone M0. Not production-ready.

## Independence

The programme is independent and vendor-neutral. Do not name, cite, describe, benchmark, integrate with, or derive architecture, code, examples, datasets or conclusions from private or employer-associated agent platforms. Use original reference components, open standards, public scientific literature and properly licensed public or synthetic data only.

## Local prototype (M2)

Run `python demo.py` or `python -m unittest discover -s tests -v` on POSIX Python 3.12. `Service(registry_path='models.sqlite')` persists validated model receipts locally; call `close()` after use. Training uses a fixed resource-limited subprocess. No production sandbox or remote endpoint is provided.

## M3 local adapters

Install `python -m pip install -r requirements-mcp.txt`. Run `python rest_server.py --registry models.sqlite` for loopback HTTP or configure an MCP client to launch `python mcp_server.py` via stdio. See [the transport contract](docs/M3-transports.md). No remote or untrusted deployment is supported. CI status determines whether the milestone passes.

## M4 prompt-to-specification prototype

Run `python planner.py 'Train a regression model on synthetic-1 to predict y using MAE with random split and seed 42.'` to obtain a plan. Re-run the same command with `--approve <plan_id>` to execute it. The Portuguese controlled grammar is also supported. This is a deterministic baseline, not an unrestricted natural-language model. See [M4 scope](docs/M4-planner.md).

## M5 LLM proposal adapter

See [M5 configuration, bounded execution and benchmark scope](docs/M5-llm-planner.md). The optional real-provider benchmark compares the same six public synthetic prompts with the controlled-language baseline. The application validates every proposed job and binds execution to a separately approved plan. No paid calls occur unless explicitly enabled and a credential is configured.
