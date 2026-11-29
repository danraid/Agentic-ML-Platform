# Agentic ML Platform

Reference implementation for [Machine Learning for Agentic AI Systems](https://github.com/danraid/Machine-Learning-for-Agentic-AI-Systems). Goal: a typed, provider-independent prompt-to-prediction platform with isolated ML execution, evaluation, serving and monitoring. This public repository must contain only authorised public/synthetic data and original code; never secrets or private enterprise traces.

Initialisation milestone M0. Not production-ready.

## Independence

The programme is independent and vendor-neutral. Do not name, cite, describe, benchmark, integrate with, or derive architecture, code, examples, datasets or conclusions from private or employer-associated agent platforms. Use original reference components, open standards, public scientific literature and properly licensed public or synthetic data only.

## Local prototype (M2)

Run `python demo.py` or `python -m unittest discover -s tests -v` on POSIX Python 3.12. `Service(registry_path='models.sqlite')` persists validated model receipts locally; call `close()` after use. Training uses a fixed resource-limited subprocess. No production sandbox or remote endpoint is provided.
