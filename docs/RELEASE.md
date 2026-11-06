# Release

## Preconditions

- `uv lock --check` passes.
- `uv run ruff check src tests bench` passes.
- `uv run pytest -q` passes.
- `uv run pytest -m integration` passes with the real models available.
- `uv build` and `twine check dist/*` pass.
- The wheel installs in a clean environment and `xtk --version` works.
- `mkdocs build --strict` passes.
- The catalog only contains verified models with pinned revisions and hashes.

## Versioning

The version lives in `pyproject.toml` and `src/extraction_toolkit/__init__.py`.
Update both and add a `CHANGELOG.md` entry.

## Publish

The GitHub Actions release workflow builds the distributions and publishes to
TestPyPI first, then PyPI. Tag the release as `vX.Y.Z`.
