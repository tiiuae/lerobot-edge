# Proposal

## Why

Full Tests failed on `main` (run 46647661648, commit 00fbcdde2) at "Install lerobot with all extras", before any test
ran. `ubuntu-latest` moved from Ubuntu 24.04 (last green run, 2026-10-15) to 26.04, and the CMake it now uses has
dropped compatibility with `cmake_minimum_required` below 3.5. `egl-probe==1.0.2` (pulled in by `robomimic` through
`--extra all`) has no wheel, and its sdist declares an older minimum, so its build stops at `cmake ..`. Every push to
`main` that touches `src/`, `tests/` or the workflows now fails the same way.

## What Changes

- `.github/workflows/full_tests.yml`: the "Install lerobot with all extras" step sets
  `CMAKE_POLICY_VERSION_MINIMUM=3.5`. This is the option CMake's own error message proposes. egl-probe's `setup.py`
  calls `cmake ..` without flags, so the setting has to come from the environment.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None. CI tooling only, so `skip_specs: true`.

## Impact

- One workflow step. No code, dependency or lockfile change.
- Restricted path (`.github/workflows/**`): needs a CODEOWNER's explicit approval on the PR.
- Out of scope: `latest_deps_tests.yml` has the same install step. It is scheduled and skipped in this fork.
