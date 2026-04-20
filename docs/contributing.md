# Contributing

## Setting up a development environment

This project uses [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
git clone https://github.com/uk-lisa-gs/lisa-noise.git
cd lisa-noise
make dev
```

`make dev` runs `uv sync --extra dev` and installs the pre-commit hooks. The
package is installed in editable mode, so changes to source files take effect
immediately without reinstalling.

---

## Pre-commit hooks

The following hooks run automatically on every `git commit`:

| Hook | Purpose |
|------|---------|
| `ruff` | Lints and auto-fixes Python code |
| `ruff-format` | Formats Python code |
| `nbstripout` | Strips output from Jupyter notebooks before committing |
| `uv-lock` | Keeps `uv.lock` in sync with `pyproject.toml` |

To run them manually across all files:

```bash
make lint
```

---

## Running the test suite

```bash
make test
```

This runs `pytest` with coverage reporting. Tests live in `tests/`.

---

## Building the docs

```bash
make docs
```

The built HTML is written to `docs/_build/html/` (this directory is git-ignored).
To view locally, open `docs/_build/html/index.html` in a browser.

---

## Branch and PR conventions

- Open an issue on GithHub to discuss changes prior to starting work. 
- When approved, open a new branch for the issue and link it to the issue number, e.g. `45-build-io-for-samples`. This can be done for you on GitHub when you click "Create pull request" from the issue page.
- Select one of the developers as a reviewer. Make sure that the github CI checks pass before requesting review. Remember to add unittests for any new functionality.
- Open a pull request against `main` when your branch is ready for review.
- Do not push to the main branch, it is protected. 
- Keep PRs focused — one feature or fix per PR where possible.

---

## Adding notebooks

Notebooks live in `examples/modelled/notebooks/` and are symlinked into the
docs at `docs/examples/modelled/notebooks`. To add a new notebook:

1. Place it in `examples/modelled/notebooks/`.
2. Add its name (without extension) to the toctree in `docs/examples/modelled/index.md`.
3. Commit — `nbstripout` will automatically strip any cell outputs before the commit lands.
