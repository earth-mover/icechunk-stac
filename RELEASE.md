# Releasing

1. Set `version` in `pyproject.toml` and retitle `## Unreleased` in `CHANGELOG.md`
   to that version. Merge to `main`.
2. Optional rehearsal: run the **Release** workflow by hand (Actions → Release →
   Run workflow). It runs CI and publishes to TestPyPI.
3. Publish a GitHub release whose tag is `v` plus the version (`v0.0.1`). The
   **Release** workflow runs CI, checks the tag against `pyproject.toml`, builds the
   sdist and wheel, checks the README renders (`twine check --strict`), and uploads
   to PyPI.

## One-time setup

- Secret `ICECHUNK_REPO_TOKEN`: a fine-grained token with read access to the contents
  of `earth-mover/private-icechunk-copy`. CI builds the icechunk wheel the tests need
  from there (the commit is `ICECHUNK_REF` in `.github/workflows/ci.yaml`).
- Trusted publishers on PyPI and TestPyPI for `icechunk-stac`: owner `earth-mover`,
  repository `icechunk-stac`, workflow `release.yaml`, environments `pypi` and
  `testpypi`.
- GitHub environments `pypi` and `testpypi` in the repository settings (add required
  reviewers to `pypi` if you want a manual approval before upload).
