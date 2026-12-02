# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 2.x     | :white_check_mark: |
| < 2.0   | :x:                |

## Security Boundaries & Hardening (v2.1+)

PromptPrism is designed to evaluate untrusted LLM responses, external YAML/JSON configurations, and error-mined datasets under explicit containment boundaries:

- **Sandboxed Template Rendering:** `PromptSection.interpolate` defaults to `False` so modular clauses and error-mined `Factor.demo` payloads render as literal text without template execution. Interpolated sections (`data_payload`) and `master_template` compile inside `jinja2.sandbox.ImmutableSandboxedEnvironment(undefined=jinja2.StrictUndefined)` and raise `jinja2.sandbox.SecurityError` on server-side template injection (SSTI) payloads.
- **No Dynamic Code Execution from Test-Set Data:** `CheckSpec(kind="custom")` has been removed. Declarative `TestSet` checks support only `exact`, `regex`, `contains`, `not_contains`, `json_schema`, and `llm_judge`. Arbitrary Python scoring functions must be registered explicitly in code via `CustomMetric(fn)`.
- **CSV Formula Neutralization:** `export_review()` (`prism tests review export`) prefixes leading `=`, `+`, `-`, `@`, `\t`, and `\r` characters with `'` in exported CSV display cells to prevent spreadsheet formula injection.
- **No Implicit CWD `sys.path` Injection:** CLI `--client module.path:callable` resolution imports strictly from installed packages or an explicit `PYTHONPATH`; PromptPrism does not insert the current working directory into `sys.path`.
- **Prompt-Isolated LLM Judges:** `CheckSuiteMetric` and `DeepEvalMetric` strip `__prompt__` and internal `__*` keys before invoking judges. `CheckSuiteMetric`'s `judge_client` path separates `system` and `user` roles and escapes XML section delimiters (`<rubric>`, `<input>`, `<actual_output>`, `<reference_output>`) inside untrusted payloads.
- **Fail-Closed Release Gating:** `OperatingEnvelopeSpec`, `PromptStabilityCertificate`, and `prism verify-cert` hash and enforce declared boundaries (`task_id`, `model_id`, `model_version`, `dataset_partition_hash`, `parser_hash`, `prompt_sha256`, `maximize`, `decoding_config`, `algorithm_version`, `perturbation_env_ids`, and optional `--max-epsilon`), failing closed on any mismatch, drift event, or malformed/non-finite field.

## Reporting a Vulnerability

The PromptPrism team takes the security of our library and its users seriously. If you discover a security vulnerability in PromptPrism, please report it responsibly by following these steps:

1. **Do NOT disclose the issue publicly** (e.g. through GitHub public issues or discussions).
2. Email details of the vulnerability to [robsanmx@gmail.com](mailto:robsanmx@gmail.com).
3. Include the following details in your report:
   - Type of issue (e.g. injection, denial of service, dependency vulnerability).
   - Component / module affected.
   - Step-by-step instructions or minimal code snippet to reproduce the vulnerability.
   - Any potential remediation steps you might suggest.

## Response Process

- We will acknowledge receipt of your vulnerability report within 48 hours.
- We will provide an assessment of the issue and an estimated timeline for a patch.
- Once a fix is verified, we will release a security update and give credit to the reporter (if desired).
