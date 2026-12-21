# Contributing to PromptPrism

Thank you for your interest in contributing to **PromptPrism**! We welcome contributions ranging from bug reports and documentation enhancements to new experimental designs and statistical metrics.

---

## 🛠️ Development Setup

### 1. Clone the repository
```bash
git clone https://github.com/robsanmx/prompt_prism.git
cd prompt_prism
```

### 2. Create and activate a virtual environment
```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies in editable mode
```bash
pip install --upgrade pip setuptools wheel

# Full development environment (all extras, including research replay suites)
pip install -e ".[dev,viz,deepeval,cloud,research]"

# Fast offline core subset (no DeepEval / research extras)
pip install -e ".[dev,viz,cloud]"
```

---

## 🧪 Testing and Quality Checks

Before submitting a pull request, ensure all tests and linter checks pass locally.

### Run Unit & Integration Tests
```bash
# Fast offline core suite (compatible with the .[dev,viz,cloud] subset)
pytest --ignore=tests/research

# Core-minimal marker suite (no optional extras required beyond .[dev])
pytest --ignore=tests/research -m "not viz and not deepeval and not live_provider" --no-cov --strict-markers

# Full test suite (requires .[dev,viz,deepeval,cloud,research])
pytest
```

### Code Formatting & Linting
We enforce code formatting using **Black**, **isort**, **pyflakes**, and **flake8**:

```bash
# Format code
black prompt_prism tests examples
isort prompt_prism tests examples

# Check formatting & linting
black --check prompt_prism tests examples
isort --check prompt_prism tests examples
pyflakes prompt_prism tests examples
flake8 prompt_prism tests examples
```

### Run Example Scripts & Offline Agent Demo
```bash
python examples/v2_1_clause_attribution_and_pruning.py
python examples/prompt_optimization_tutorial.py
python examples/rag_prompt_optimization.py
python examples/deepeval_golden_dataset_optimization.py

# Zero-API-key offline Agent Context-Rot demo walkthrough
prompt-prism agent demo --out-dir /tmp/prism_demo
prompt-prism agent init --repo /tmp/prism_demo --artifacts SKILL.md \
  --screen /tmp/prism_demo/screen.jsonl --holdout /tmp/prism_demo/holdout.jsonl \
  --equivalence-margin 0.10 --allow-uncovered-pruning \
  --out /tmp/prism_demo/audit/campaign.yaml
prompt-prism agent screen --campaign /tmp/prism_demo/audit/campaign.yaml \
  --repo /tmp/prism_demo --out-dir /tmp/prism_demo/audit --mock
prompt-prism agent confirm --campaign /tmp/prism_demo/audit/campaign.yaml \
  --repo /tmp/prism_demo --out-dir /tmp/prism_demo/audit --mock
prompt-prism agent verify-promotion --repo /tmp/prism_demo --base-ref HEAD \
  --verdict /tmp/prism_demo/audit/verdict.json --campaign /tmp/prism_demo/audit/campaign.yaml

# Offline zero-key benchmark verifier (must stay EXIT 0)
GEMINI_API_KEY="" ANTHROPIC_API_KEY="" OPENAI_API_KEY="" python benchmarks/real_agent_audit/verify_all.py
```

---

## 🏗️ Architecture & ADRs

PromptPrism follows a **dual-facade architecture over a single shared, strictly acyclic core** — `Experiment` (`PromptTemplate` + `TestSet`) for single-turn structured prompts and `AgentAudit` (`prompt_prism.agent`) for verbatim repository agent surfaces (`SKILL.md`, `CLAUDE.md`/`AGENTS.md`, MCP `tools.json`), sharing one `core`/`design`/`runner`/`evaluation`/`analysis` foundation with zero duplicated infrastructure:

- **Architecture Decision Record:** [docs/adr/0001-dual-facade-over-shared-core.md](docs/adr/0001-dual-facade-over-shared-core.md)
- **Automated AST Layering & Acyclicity Gate:** [tests/test_architecture_invariants.py](tests/test_architecture_invariants.py) (runs automatically in `core-minimal` CI with stdlib `ast` only — verifies zero subpackage import cycles, strict layering boundaries, zero `statsmodels`/Gen-1 imports, and zero duplicate `_is_retryable*` helpers outside `prompt_prism/core/retry.py`).

When making significant architectural or cross-layer changes, record the rationale in a new numbered ADR under `docs/adr/` and ensure `pytest tests/test_architecture_invariants.py --no-cov` passes cleanly.

---

## 📐 Guidelines for Contributions

- **Statistical Rigor**: Any new experimental design, bounded-mean inference, or effect estimation must include mathematical verification tests in `tests/test_calibration_adversarial.py` or `tests/test_design_properties.py`.
- **PEP 561 Exports (`__all__` & `TYPE_CHECKING`)**: Every lazy symbol exported in `prompt_prism/__init__.py` (`_LAZY_EXPORTS`) and `prompt_prism/agent/__init__.py` must be listed in both `__all__` and `if TYPE_CHECKING:` without eagerly importing optional heavy dependencies (`litellm`, `matplotlib`, `deepeval`).
- **Canonical `SKILL.md` Parity**: `skills/prompt-prism/SKILL.md` and `.agents/skills/prompt-prism/SKILL.md` (along with `references/classic_single_turn.md`) must remain byte-identical, concise (`<= 220` lines for `SKILL.md`), and reference only verified CLI subcommands and flags.
- **Type Annotations**: All public APIs, classes, and functions should include type hints.
- **Docstrings & Comments**: Provide clear Google-style docstrings for public classes and methods.
- **Backwards Compatibility**: Aim to preserve API stability; document any breaking changes in your pull request description.

---

## 🚀 Pull Request Workflow

1. Create a feature branch:
   ```bash
   git checkout -b feat/my-new-feature
   ```
2. Verify your PR checklist before opening a PR:
   - `black --check`, `isort --check`, `pyflakes`, and `flake8` pass cleanly.
   - `pytest --ignore=tests/research` passes with zero regressions (including `tests/test_architecture_invariants.py`).
   - `__all__` and `if TYPE_CHECKING:` stay in parity with `_LAZY_EXPORTS`.
   - `skills/prompt-prism/SKILL.md` and `.agents/skills/prompt-prism/SKILL.md` remain byte-identical (and `warehouse_query` fixtures stay synced with `examples/agent_skill_audit/`).
3. Make your changes and commit with clear, descriptive commit messages (following Conventional Commits, e.g., `feat:`, `fix:`, `docs:`, `test:`).
4. Push your branch to your fork or origin:
   ```bash
   git push origin feat/my-new-feature
   ```
5. Open a Pull Request on GitHub against the `main` branch.

---

## 📜 Code of Conduct

Please adhere to our [Code of Conduct](CODE_OF_CONDUCT.md) in all community interactions.
