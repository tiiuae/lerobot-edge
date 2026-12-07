# Design

## Context

See proposal.md - Why. Both failures come from the runner image, not from the repository. Full Tests builds
`egl-probe` from its sdist, and its `setup.py` runs `cmake ..; make -j` in a subprocess that inherits the step's
environment. The `ci / python` job creates its venv with `uv sync`, which picks the interpreter from `UV_PYTHON`, then
`.python-version`, then the first `python3` on PATH. The repo has no `.python-version`.

## Diagrams

```mermaid
flowchart LR
  runner[ubuntu-latest = 26.04]
  subgraph full[full_tests.yml]
    install[Install step]:::changed -->|CMAKE_POLICY_VERSION_MINIMUM=3.5| egl[egl-probe sdist build]
  end
  subgraph ci[ci.yml: python job]
    env[UV_PYTHON=3.12]:::changed --> sync[uv sync]
    sync --> py[CPython 3.12 + numpy 2.2.6 wheel]
  end
  runner -->|CMake 4| egl
  runner -.->|python3 = 3.14, no longer used| sync
  classDef new stroke:#00c389,stroke-width:2px
  classDef changed stroke:#6400ff,stroke-width:2px
  classDef removed stroke:#e5484d,stroke-width:2px,stroke-dasharray:4 3
```

Caption: one environment variable in each workflow. The runner keeps its CMake 4 and Python 3.14, but neither breaks
the jobs any more.

## Goals / Non-Goals

**Goals:**

- Full Tests installs again, and `ci / python` runs on Python 3.12, on the current `ubuntu-latest`.

**Non-Goals:**

- Supporting Python 3.14 (that means a numpy upgrade, which changes `uv.lock`).
- Upgrading `setup-uv` in `ci.yml`, patching egl-probe or robomimic, or changing `latest_deps_tests.yml`.

## Decisions

- **`CMAKE_POLICY_VERSION_MINIMUM` on the install step**, over pinning `runs-on: ubuntu-24.04`. It keeps the current
  image and touches one step, and later steps keep CMake's defaults.
- **`UV_PYTHON` on the `ci / python` job**, over upgrading `setup-uv` to a version with `python-version`. That
  upgrade would be a new pinned action SHA in a file copied from tiiuae/dev-standard; the env var is uv's own
  setting, works with the pinned v3.2.4, and also covers `uv run` and `uv pip` in later steps. The ignored
  `python-version` input is removed so the file no longer suggests it does anything.

## Risks / Trade-offs

- [Other old CMake projects also configure at policy 3.5 during the install] → that is how they behaved on CMake 3.x.
- [uv downloads a managed CPython 3.12, since 26.04 ships 3.14 only] → a few seconds per run, and uv caches it.
- [Not reproduced locally] → the PR's own `ci` run proves the Python fix. Full Tests runs only after a review or on
  push to `main`, so its run after the merge proves the CMake fix.
