# Publishing `lono_libs`

The wheel and sdist are built by `.github/workflows/publish.yml` on every `v*`
tag, checked with `twine check`, and uploaded from the same run. Two independent
things can stop that upload, and both are on the PyPI account, not in this repo.

## 1. Trusted publishing (no token, preferred)

The workflow asks PyPI for a short-lived token through OIDC
(`pypa/gh-action-pypi-publish` with `id-token: write`). PyPI only accepts it when
a publisher is registered for this exact repository.

Register it at <https://pypi.org/manage/account/publishing/> as a *pending*
publisher for a project that does not exist yet:

| field | value |
| --- | --- |
| PyPI project name | `lono_libs` |
| owner | `supremeloki` |
| repository | `lono_libs` |
| workflow | `publish.yml` |
| environment | `pypi` |

A run that fails with `invalid-publisher` means this table is not filled in yet:
the token is valid, the claim set is
`repo:supremeloki/lono_libs:environment:pypi`, and PyPI has no publisher that
matches it. After registering, re-run the `publish` workflow for the tag.

## 2. API token (when trusted publishing is not set up)

1. <https://pypi.org/manage/account/token/> - scope *Entire account* for a first
   release, or the project once it exists.
2. Store it where the uploader can read it; never in the repository:

   ```bash
   python -m twine upload dist/* -u __token__ -p <token>
   ```

## Checking a release before publishing

```bash
python -m build
python -m twine check dist/*
python -m venv /tmp/check && /tmp/check/bin/pip install dist/lono_libs-*.whl
/tmp/check/bin/lono --version
```

`dist/` is not committed: the tag build is the source of truth, and the artifacts
here were verified by installing the wheel and the sdist into separate clean
environments.
