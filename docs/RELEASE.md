# Release

The first public release is `0.1.0` under the PyPI name `extraction-toolkit`.
Check that the name is still available before publishing:

```bash
python - <<'PY'
import urllib.request, urllib.error
for name in ("extraction-toolkit",):
    try:
        urllib.request.urlopen(f"https://pypi.org/pypi/{name}/json")
        print(name, "TAKEN")
    except urllib.error.HTTPError as error:
        print(name, "FREE" if error.code == 404 else f"HTTP {error.code}")
PY
```

## Preconditions

- `uv lock --check` passes.
- `uv run ruff check src tests bench tools` passes.
- `uv run pytest -q` passes.
- `uv run pytest -m integration` passes with the real models available.
- `uv build` and `uv run --no-sync twine check dist/*` pass.
- The wheel installs in a clean environment and `xtk --version` works.
- `mkdocs build --strict` passes.
- The catalog only contains verified models with pinned revisions and hashes.
- The license/provenance table in [Licensing](LICENSES.md) is current. In
  particular, **GLiNER-X large is non-commercial** and model weights are not
  bundled in the distributions.

## Release notes scope

State the scope explicitly in the release notes:

- v0.1 covers zero-shot entities, relations and schema-first `fields` records;
- attributes, nested `record`/`list` fields, GLiNER2 records/count and the
  GLiNER 2.5 `RecordHead` are not part of 0.1;
- the package is an aggregator: model weights are downloaded separately and
  keep their own licenses;
- GLiNER-X large is **non-commercial** and remains catalogued for non-commercial
  deployments; commercial deployments should select an Apache-2.0/MIT model or
  obtain upstream permission;
- the bench suites are fixed regression/parity checks, not a general-quality
  benchmark.

## Versioning

The version lives in `pyproject.toml` and `src/extraction_toolkit/__init__.py`;
both are `0.1.0`. Add the dated entry to `CHANGELOG.md` and tag the release as
`v0.1.0`.

## Create the repository

The local repository already has the remote:

```bash
git remote -v
# origin  https://github.matcom.uh.cu/gia-uh/extraction-toolkit.git
```

Create the empty repository on the hosting side, then:

```bash
git push -u origin main
git tag -a v0.1.0 -m "extraction-toolkit 0.1.0"
git push origin v0.1.0
```

The push requires credentials with write access to `gia-uh/extraction-toolkit`.
The release workflow needs the source to be reachable by the runner.

## PyPI credentials

The release workflow uses **API tokens**, which work on
`github.matcom.uh.cu` and do not depend on PyPI trusting a custom OIDC issuer:

- create a TestPyPI account and token;
- create a PyPI account and token;
- add GitHub environment secrets `TEST_PYPI_API_TOKEN` and
  `PYPI_API_TOKEN`;
- create environments named `testpypi` and `pypi`.

For a future move to `github.com`, PyPI Trusted Publishing is possible: remove
the `password` inputs from `.github/workflows/release.yml`, keep
`id-token: write`, and configure a trusted publisher for the repository and both
environments.

Do not commit tokens. For a manual upload:

```bash
uv build
uv run --no-sync twine check dist/*

# TestPyPI first
uv publish \
  --publish-url https://test.pypi.org/legacy/ \
  --token "$TEST_PYPI_API_TOKEN" \
  dist/*

# PyPI after the TestPyPI install check
uv publish --token "$PYPI_API_TOKEN" dist/*
```

## Automated release

The existing `.github/workflows/release.yml` does:

1. build sdist + wheel;
2. `twine check`;
3. publish to TestPyPI;
4. publish to PyPI after TestPyPI succeeds.

A tag push (`v*`) runs TestPyPI and then PyPI. `workflow_dispatch` only targets
TestPyPI by default. If the host does not support the PyPI OIDC issuer, set the
two API-token secrets and the workflow uses them instead.

## Clean-install check

Before announcing the release:

```bash
uv venv --python 3.12 /tmp/xtk-release
uv pip install --python /tmp/xtk-release/bin/python dist/*.whl
uv pip check --python /tmp/xtk-release/bin/python
/tmp/xtk-release/bin/xtk --version
/tmp/xtk-release/bin/xtk --home /tmp/xtk-release/home doctor --json
```

Then install from TestPyPI in a separate environment:

```bash
uv pip install --python /tmp/xtk-release/bin/python \
  --index-url https://test.pypi.org/simple/ \
  --extra-index-url https://pypi.org/simple/ \
  "extraction-toolkit[onnx]==0.1.0"
```

## After publishing

- Verify <https://pypi.org/project/extraction-toolkit/0.1.0/> renders the README
  and metadata.
- Verify the `xtk` entry point and the `[onnx]` extra in a clean environment.
- Create the GitHub release from the `v0.1.0` tag.
- Keep the catalog pins and `models.local.json` in the release tag; the models
  themselves are downloaded by the user and are not bundled in the wheel.
