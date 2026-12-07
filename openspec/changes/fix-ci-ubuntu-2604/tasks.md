# Tasks

## 1. Full Tests install

- [x] 1.1 Set `CMAKE_POLICY_VERSION_MINIMUM: "3.5"` on the "Install lerobot with all extras" step of
      `.github/workflows/full_tests.yml`. Verify with `git diff`: only that step changes.

## 2. ci / python interpreter

- [ ] 2.1 Set `UV_PYTHON: "3.12"` on the `python` job of `.github/workflows/ci.yml` and remove the ignored
      `python-version` input. Verify on the PR's `ci / python` run: the log says `Using CPython 3.12`, and
      `test_native_frames_are_not_resampled` passes.

## 3. Evidence

- [ ] 3.1 After the squash-merge, verify that Full Tests on `main` gets past "Install lerobot with all extras".
