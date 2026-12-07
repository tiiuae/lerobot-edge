# Proposal

## Why

GitHub moved `ubuntu-latest` from Ubuntu 24.04 to 26.04 after the last green runs on `main` (2026-10-15/26). Two
workflows broke on it, on `main` itself, independent of any change:

- **Full Tests** stops at "Install lerobot with all extras" (run 46647661648). The image's CMake has dropped
  compatibility with `cmake_minimum_required` below 3.5. `egl-probe==1.0.2` (via `robomimic`, `--extra all`) has no
  wheel, and its sdist still declares an older minimum.
- **ci / python** fails `tests/deployment/test_server_image_path.py::test_native_frames_are_not_resampled` (runs
  46650249047 on `main`, 46650336635 on PR #8). `ci.yml` asks for Python 3.12 through `setup-uv` v3.2.4, which has no
  `python-version` input, so GitHub ignores it ("Unexpected input(s) 'python-version'"). uv falls back to the runner's
  `python3`, now CPython 3.14.4. The locked numpy 2.2.6, which predates Python 3.14, is then built from source, and
  `frame.astype(np.float32) / 255.0` comes out empty in that test.

## What Changes

- `.github/workflows/full_tests.yml`: the install step sets `CMAKE_POLICY_VERSION_MINIMUM=3.5`, the option CMake's
  own error proposes. egl-probe's `setup.py` runs `cmake ..` without flags, so the setting has to come from the
  environment.
- `.github/workflows/ci.yml`: the `python` job sets `UV_PYTHON=3.12`, which uv honours, and drops the ignored
  `python-version` input. CI runs on the Python the job always intended.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None. CI tooling only, so `skip_specs: true`.

## Impact

- Two workflow files. No code, test, dependency or lockfile change.
- Restricted path (`.github/workflows/**`): needs a CODEOWNER's explicit approval on the PR.
- `ci.yml` is copied from tiiuae/dev-standard, so the same `setup-uv` v3 issue exists upstream (to report there).
- Out of scope: `latest_deps_tests.yml` has the same install step. It is scheduled and skipped in this fork.
