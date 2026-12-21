# Multi-Provider Real Agent Context-Rot Benchmark Harness (`P2-09`)

Cross-provider validation harness exercising **3 LLM providers** across **3 real-world agent context surfaces** (**9 runs total**):

| Surface | Target Artifact | Source |
| :--- | :--- | :--- |
| `webapp_testing` | `SKILL.md` (`benchmarks/real_agent_audit/skills/targets/webapp_testing/SKILL.md`) | `anthropics/skills` (Apache-2.0) |
| `dbt_core` | `AGENTS.md` (`benchmarks/real_agent_audit/instructions/dbt_core/AGENTS.md`) | `dbt-labs/dbt-core` (Apache-2.0) |
| `mcp_tools` | `tools.json` (`benchmarks/real_agent_audit/mcp_tools/tools.json`) | `@modelcontextprotocol/servers` (Apache-2.0 / MIT) |

| Provider | Model ID | Required Credential Env Var |
| :--- | :--- | :--- |
| OpenAI | `openai/gpt-4o-mini` | `OPENAI_API_KEY` |
| Anthropic | `anthropic/claude-3-5-haiku-latest` | `ANTHROPIC_API_KEY` |
| Google Gemini | `gemini/gemini-2.5-flash` | `GEMINI_API_KEY` |

## Safety & Governance Guarantees

1. **Zero-Cost Dry-Run & Mock Verification (`$0`):**
   - `--dry-run` computes pre-flight orthogonal designs and cache-aware token/USD bounds across all 9 cells with zero API calls and zero repo mutations.
   - `--mock` executes all 9 runs end-to-end in an isolated temporary workspace using deterministic clause-sensitive mock clients, emitting sanitized `verdict.json`, `round_summary.json` (`<= 4096` bytes), `candidate.patch`, `campaign.yaml`, and `response_cache.json`, then verifies every run offline via `prism agent verify-promotion`, `git apply --check`, and secret-leak scanning.
2. **Hard Cumulative Spend Ceiling (`--max-total-spend-usd 10.0`):**
   - Live execution enforces a strict cumulative USD budget across all 9 cells (default `$10.00`). Both pre-flight estimates and post-phase actual token usage are checked; exceeding the cap fails closed with `COST_LIMIT_EXCEEDED`.
3. **Fail-Loud Auth Policy (HTTP 401/403):**
   - Missing provider credentials or HTTP `401` / `403` authentication/authorization failures abort immediately with `ProviderAuthError` (non-zero exit). Providers are **never** silently skipped or downgraded to a single-provider run.
4. **Sanitized `verify_all.py`-Compatible Artifacts:**
   - Every run writes `campaign.yaml`, `round_summary.json` (`<= 4 KB`), `verdict.json`, `candidate.patch`, and secret-stripped `response_cache.json`, plus suite-level `results.json` recording `total_actual_cost_usd` and per-run promotion/block verdicts.

## Usage

```bash
# 1. $0 offline design & spend preview across all 9 cells (no API keys required)
GEMINI_API_KEY="" ANTHROPIC_API_KEY="" OPENAI_API_KEY="" \
  python benchmarks/real_agent_audit/multi_provider/run_multi_provider.py --dry-run

# 2. $0 offline deterministic 9-run end-to-end mock verification in an isolated temp dir
GEMINI_API_KEY="" ANTHROPIC_API_KEY="" OPENAI_API_KEY="" \
  python benchmarks/real_agent_audit/multi_provider/run_multi_provider.py --mock

# 3. Live 9-run execution (requires OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY)
python benchmarks/real_agent_audit/multi_provider/run_multi_provider.py \
  --live --max-total-spend-usd 10.0 --out-dir benchmarks/real_agent_audit/multi_provider/results

# 4. Offline zero-API-key verification of an emitted results directory
GEMINI_API_KEY="" ANTHROPIC_API_KEY="" OPENAI_API_KEY="" \
  python benchmarks/real_agent_audit/multi_provider/run_multi_provider.py \
  --offline-verify --out-dir /path/to/results
```
