# Contributing to PyGmem

## One change per pull request

Start from an up-to-date `master`. Use a short branch name such as `fix/restore-encoder-weights`. Open a draft early if the public API or the statistical assumptions need discussion.

Use English for code, documentation and Git history. Start commit subjects and PR titles with a Conventional Commits type, an optional scope, a gitmoji and an imperative verb.

```text
fix(model): 🐛 restore encoder weights on load
feat(effects): ✨ support correlated random slopes
test(inference): ✅ check posterior means against a closed form
refactor(data): ♻️ isolate group encoding
docs(api): 📝 explain predictions for unseen groups
build: 📦 declare package metadata in pyproject.toml
ci: 👷 test the installed wheel
```

Each commit should pass its checks and be safe to revert independently. Keep the reproducer and its fix together. Separate mechanical moves from behavior changes. For breaking changes, use `!` before the colon and give a migration example. Prefer rebase and merge to preserve atomic commits. Fold fixups into the commit they repair before review.

## Code people can verify

- Use a one-liner for a single clear expression. Name intermediate terms in likelihoods and matrix operations when that makes the math easier to check.
- Type public signatures. Document tensor shapes, units, return values, assumptions and errors where they matter. Explain choices that cannot be inferred from the code.
- Prefer functions for transformations and `nn.Module` for trainable state. Register layers and buffers. Keep data-frame handling, plotting and file I/O outside the numerical core.
- Introduce an abstraction when a second implementation needs it. Keep internal helpers private.
- Each public feature needs a small runnable example and a test of observable behavior. Keep the implementation in the package so notebooks can call it.

## Evidence for review

For a bug, show what failed before and what passes now. For a numerical change, specify a reference, dtype and tolerance. For statistical comparisons, record the split unit, information available at prediction time, seeds, metric and baseline. Keep final evaluation data separate from model selection. Report regressions and null results.

List the commands you actually ran and any checks still pending. Leave generated models, local data downloads and build artifacts out of commits.

## Local checks

With uv installed, run these from the project root.

```sh
uv sync --locked --python 3.13
uv run ruff check pygmem tests notebooks
uv run ruff format --check pygmem tests notebooks
uv run pytest -q
uv build --wheel
```

The lock uses CPU wheels on Linux x86-64. The distribution accepts a compatible PyTorch installation. Run legacy examples from a scratch directory with a link to `examples/data` to avoid overwriting the checked-in model.
