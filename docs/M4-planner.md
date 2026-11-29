# M4 | Prompt-to-specification reference

Exit criteria: actual English and Portuguese controlled natural-language requests yield identical typed jobs; missing fields, unsupported datasets, extra commands, ambiguous tasks and invalid seeds are rejected. Planning has no model or database side effects. An explicit matching content-addressed plan ID is required by the local CLI before training. Execute a valid plan end-to-end and verify persisted predictions and evaluation.

A bounded grammar is the initial deterministic baseline, not a general-purpose LLM interpreter. An alternative model-based proposal adapter will be evaluated against this baseline using a schema and independent validation. No API credentials, paid inference, or arbitrary generated code are needed at this milestone. The plan ID checks agreement with a plan, not caller identity or one-time authorisation; trusted local tool clients can still directly use M3 operations. Production authentication and policy enforcement remain separate.

M3 repair: the installed MCP SDK 2.3.0 returned successful unstructured content; the prior test wrongly indexed absent structured_content. The adapter now explicitly emits one JSON text result and the client test decodes and checks that result against the same registry. The real stdio round-trip, error and prediction checks remain mandatory. No remote deployment.
