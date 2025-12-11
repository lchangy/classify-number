# Repository Guidelines

## Project Structure & Module Organization
- **Entry point**: `main.py` holds the CLI entry with `main()`.
- **Configuration**: `pyproject.toml` defines project metadata and Python version.
- **Docs**: `README.md` starts the project notes; expand as features grow.
- **Future tests**: create `tests/` with files named `test_*.py` beside the module under test.

## Build, Test, and Development Commands
- **Create env**: `python -m venv .venv` then `.".venv\Scripts\activate"` (PowerShell) to isolate deps.
- **Install**: `pip install -e .` for editable development installs.
- **Run app**: `python main.py` to execute the current entry point.
- **Format/Lint (optional)**: if using `ruff` or `black`, run `ruff check .` and `black .` once configured.
- **Tests**: `pytest` (from repo root) after adding the `tests/` suite.

## Coding Style & Naming Conventions
- **Language**: Python 3.10+; prefer standard library over new deps when possible.
- **Style**: 4-space indentation, snake_case for functions/variables, CapWords for classes.
- **Imports**: standard lib, third-party, then local imports separated by blank lines.
- **Type hints**: add annotations on new public functions; keep returns explicit.
- **Formatting**: follow existing formatter configs when added; avoid inline comments unless clarifying intent.

## Testing Guidelines
- **Framework**: use `pytest` with tests in `tests/` mirroring module names.
- **Naming**: test files as `test_<module>.py`; test functions start with `test_` and describe behavior.
- **Coverage**: aim for meaningful coverage on new logic; include edge cases and error paths.
- **Execution**: run `pytest` locally before submitting changes.

## Commit & Pull Request Guidelines
- **Commits**: concise subject lines in imperative mood (e.g., `Add input validation`). Group related changes; avoid noisy commits.
- **Messages**: if adopting Conventional Commits, use prefixes like `feat:`, `fix:`, `chore:` where appropriate.
- **Pull requests**: summarize intent, link related issues, list key changes, and note testing performed (`pytest`, manual steps). Include screenshots or logs for user-visible changes.

## Security & Configuration Tips
- Keep secrets out of the repo; use environment variables or `.env` ignored by Git.
- Pin dependencies when adding new ones; prefer minimal dependency footprint.
- Validate and sanitize any external input if expanding the CLI.
