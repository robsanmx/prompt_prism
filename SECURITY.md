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
- **Fail-Closed Release Gating:** `OperatingEnvelopeSpec`, `PromptStabilityCertificate`, and `prism verify-cert` hash and enforce declared boundaries (`task_id`, `model_id`, `model_version`, `dataset_partition_hash`, `parser_hash`, `prompt_sha256`, `maximize`, `decoding_config`, `algorithm_version`, `perturbation_env_ids`, and optional `--max-epsilon`), failing closed on any mismatch, drift event, `n_items <= 0`, or malformed/non-finite field.

## v2.2.1 Agent Audit & Promotion Gate Boundaries

The `prompt-prism agent` subsystem enforces defense-in-depth containment when slicing untrusted repository artifacts, executing Git operations, replaying checkpoints, and gating CI/CD promotions:

- **Strict Patch File-Set & Binary/Symlink Validation:** Before and after isolated `git apply` in `verify-promotion` and `export-skills-eval`, unified patches are checked via `validate_unified_patch()` and two separate Git commands (`git apply --summary` asserting empty output to reject file create/delete/rename/copy/mode-`120000` symlink/mode-`160000` gitlink hunks, plus `git apply --numstat -z` rejecting binary markers and out-of-bundle paths). Patch payloads are written outside the temporary apply root, and a post-apply filesystem walk asserts zero symlinks and exact file-set equality against declared campaign artifacts (`ARTIFACT_HASH_MISMATCH`, exit `4`).
- **Mandatory `campaign.yaml` & Locklist Closure:** `verify-promotion` requires `--campaign` (or an explicit sibling `campaign.yaml`) and fails closed with `ErrorCode.SPAN_NOT_FOUND` (exit `4`) when absent — never trusting fallback `verdict.metadata["artifact_paths"]` or patch headers. Git subprocesses enforce explicit timeouts (`30s`), `--end-of-options`, rejection of `-`-prefixed refs, and resolved `base_commit_sha` binding via `git show`.
- **`SKILL.md` `name:` & Destructive MCP Tool Locks:** Auto-slicing unconditionally locks `SKILL.md` YAML frontmatter `name:` as an `ImmutableSpan`, expands imperative operational guardrail matching (plus user-supplied `--lock-pattern`), and auto-locks destructive MCP tools via MCP `destructiveHint` annotations, tokenized destructive tool names, and destructive description heuristics while keeping JSON argument schemas invariant (`LOCKLIST_VIOLATION` / `SCHEMA_INVARIANCE_VIOLATION`).
- **`STABILITY_CERTIFIED` Envelope Binding:** `evaluate_confirmation()` and `VerdictV1` never grant `STABILITY_CERTIFIED` from session count alone. `verify-promotion` preserves `GENUINE_DROP_BLOCKED` precedence and enforces `PromptStabilityCertificate.validate_request(..., has_confirmation_validation=True, max_epsilon=campaign.epsilon_stability, strict=False, require_prompt_digest=True)`, rejecting missing, zero-item, or cross-prompt/model transplanted certificates with exit `4`.
- **Fail-Closed `confirm --screen` & Exclusive Lease Locking:** `agent confirm` fails closed prior to holdout lease acquisition whenever the declared `--screen` split is missing, unreadable, or overlaps holdout `session_id`s (`SPLIT_LEAKAGE`). `HoldoutLeaseStore.acquire()` coordinates concurrent processes using cross-platform exclusive file locks (`fcntl.flock` on POSIX / `msvcrt.locking` on Windows) and atomic temp-file replacement (`core/fs.py`).
- **`RelPath` & Symlink Containment:** All declared artifact paths are validated by `RelPath` (blocking absolute paths and `..` traversal) and read strictly through `read_repo_file()`, which verifies `resolved_path.is_relative_to(repo_root.resolve())` to block external symlink escapes.
- **AST ReDoS Defense:** Regular expressions in declarative `TestSet` filters/checks, `RegexMatch`, and `ForbiddenToolGuard` are screened by a zero-dependency `re._parser` AST analyzer (`prompt_prism/core/regex_safety.py`) that rejects nested quantifiers, overlapping alternations inside repeats, backreferences, lookarounds inside repeats, excessive bounded repeats (`> 1,000`), and patterns `> 512` chars, paired with fail-closed input-length guards (`16,384` chars) and optional `re2` acceleration.
- **`<= 4 KB` Context Firewall & Non-Mutation:** `agent screen` strictly bounds stdout / `round_summary.json` (`RoundSummaryV1`) to `<= 4,096` UTF-8 bytes so untrusted replay logs never pollute an orchestrating agent's context window, and all agent audit commands keep tracked repository files unmodified (emitting `candidate.patch` only).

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
