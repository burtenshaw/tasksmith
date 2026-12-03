# tasksmith

Generate verifiable Harbor coding tasks from pull requests.

> Early development. This repository currently holds only the package skeleton, CI and release workflow.

## Install

```bash
pip install tasksmith
```

## Development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```bash
uv sync --group dev        # install the package + dev tools
uv run pytest -q           # tests
uv run ruff check .        # lint
uv run ruff format .       # format
uv build                   # build sdist + wheel into dist/
```

## Releasing

Releases publish to PyPI from GitHub Actions (`.github/workflows/release.yml`):

1. Bump `version` in `pyproject.toml`, run `uv lock`, and merge to `main`.
2. Tag and publish a GitHub Release whose tag is `v<version>`:

   ```bash
   git tag v0.1.0 && git push origin v0.1.0
   gh release create v0.1.0 --generate-notes
   ```

The workflow tests the tag, checks it matches the package version, builds, publishes to PyPI and attaches the files to the Release.

## License

[Apache-2.0](LICENSE)
