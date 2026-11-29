# MCP response contract

The SDK 2.3.0 real stdio integration run 46323253492 exposed its structured scalar-return envelope with a single `result` key. Decode the documented JSON-text payload inside that envelope, then verify the exact training receipt fields and prediction equality against the persisted registry. Continue rejecting tool errors and non-object payloads. Retain the complete end-to-end stdio test, including invalid model identifiers. This repair does not assert a passing test before CI evidence exists.
