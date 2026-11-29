# M0 design

Control plane: agent translates prompt into a typed ML specification, validates task, dataset, target, metric and split. Data plane: isolated worker owns computation, with explicit CPU/memory/time limits; model registry and inference expose immutable model IDs. No arbitrary code execution by LLM. Alternatives: embed training in agent vs separate service; choose separate service for isolation and predictable resource use. MCP and REST adapt the same validated contracts. M1 implements a CPU-only deterministic regression baseline; no GPU or remote deployment until security tests. Platform repository is public; do not include private research, proprietary code, or business data.

## Independence

The programme is independent and vendor-neutral. Do not name, cite, describe, benchmark, integrate with, or derive architecture, code, examples, datasets or conclusions from private or employer-associated agent platforms. Use original reference components, open standards, public scientific literature and properly licensed public or synthetic data only.
