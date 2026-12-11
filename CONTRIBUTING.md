# Contributing

Thanks for taking the time to contribute! This guide covers the local setup
and the conventions the project follows.

## Development setup

```bash
git clone https://github.com/your-username/finance-research-agent.git
cd finance-research-agent
make install      # venv + editable install with dev extras + .env from template
make hooks        # optional: pre-commit hooks (ruff, mypy)
make check        # lint + type-check + tests
```

No API keys are needed to develop or to run the tests. See
[docs/testing.md](docs/testing.md).

## Workflow

1. Create a branch: `git checkout -b feat/short-description`.
2. Make your change **with tests**. Bug fixes should include a test that fails
   without the fix.
3. Run `make check`. CI runs the same steps on Python 3.11, 3.12 and 3.13.
4. Update the docs, `.env.example` (for new settings) and `CHANGELOG.md`.
5. Open a pull request using the template.

## Conventions

* **Style.** `ruff format` (100-column lines) and `ruff check`. Run
  `make format` to fix most issues automatically.
* **Types.** The package is checked with `mypy --strict`. Avoid `Any` where a
  precise type is practical.
* **Commits.** [Conventional Commits](https://www.conventionalcommits.org/)
  are preferred: `feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`.
* **Architecture.**
  * Construct concrete clients only in `container.py`. Everything else
    receives dependencies through constructors and depends on interfaces.
  * External failures should degrade gracefully, with a warning in the trace,
    rather than abort a research run.
  * Numbers shown to users must come from data, never from LLM output.
  * Keep prompts in `prompts.py`.
* **Tests.** Must stay offline. Use the fakes in `tests/fakes.py` and mock
  HTTP with `respx`.

## Project layout

See the "Project structure" section of the [README](README.md#-project-structure)
and [docs/architecture.md](docs/architecture.md).
