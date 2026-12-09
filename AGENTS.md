# FUNCTIONALITY

# RULES

- Be terse.
- Use plain English only.
- Do not lie, ever.
- Verify before answering when unsure.
- Work only inside this repository; use `scratchpad/` for temporary files.
- Do not read, write, or search outside the repo unless the user explicitly asks.
- Do not edit forbidden paths: `README.md`, `AGENTS.md`, `harness/`, `tests/harness/`, `.githooks/`, `.github/`, `pyproject.toml`.
- Do not make assumptions.
- `README.md` and `data/*.csv` are the only truth.
- The notebook `tests/test_ingest.py` gives insights. Restore to base state after use.
- Every agent-maintained `.md` (`docs/PROJECT_STATUS`, `docs/specs/`) stays short.

## Quality

- `harness preflight` and `harness gate` help ensure code quality.
- The quality minimum is encoded in `harness/gate.py` (forbidden to agents).
- Strengthen tests and coverage. Pass lint, type, and gate checks.
- Avoid lint suppressions, type-ignores, skipped/xfail tests, or broad exception swallowing.
- Never run destructive git commands (e.g. `rm -rf`, `git reset --hard`, `git branch -D`) unless the user explicitly asks; verify each risky step.
- Never bypass or reconfigure git hooks.

## Think First

**Verify assumptions. Surface confusion. Note tradeoffs.**

- Behave like a data scientist learning the new methods after 2 years off.
- Rely on sub-agents for research.
- State assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If you are not +98% certain, stop. Request clarity or research online.
- Review source code and tests.

## Simplicity

**Only the minimum code that solves the problem**

- Readable and reusable code.
- Suggest code cuts if you see where code can become more elegant.
- Be clear, not clever.
- Avoid sprawl. 200 lines could be 25.


---

[📡 free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
