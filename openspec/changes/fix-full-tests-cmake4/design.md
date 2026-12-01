# Design

## Context

See proposal.md - Why. `uv sync --locked --extra all` builds `egl-probe` from its sdist. Its `setup.py` runs
`cmake ..; make -j` in a subprocess, which inherits the step's environment.

## Diagrams

```mermaid
flowchart LR
  step[full_tests.yml: Install step]:::changed -->|env CMAKE_POLICY_VERSION_MINIMUM=3.5| uv[uv sync --extra all]
  uv -->|builds sdist| egl[egl-probe 1.0.2 setup.py]
  egl -->|cmake ..| cmake[CMake 4 on ubuntu-26.04]
  cmake -->|configures with policy 3.5| ok[wheel built, tests run]
  classDef new stroke:#00c389,stroke-width:2px
  classDef changed stroke:#6400ff,stroke-width:2px
  classDef removed stroke:#e5484d,stroke-width:2px,stroke-dasharray:4 3
```

Caption: only the install step changes. The environment variable reaches the `cmake` call inside egl-probe's build.

## Goals / Non-Goals

**Goals:**

- Full Tests installs again on the current `ubuntu-latest`.

**Non-Goals:**

- Replacing or patching egl-probe or robomimic, or changing `latest_deps_tests.yml`.

## Decisions

- **`CMAKE_POLICY_VERSION_MINIMUM` on the step**, over pinning `runs-on: ubuntu-24.04`. It keeps the current runner
  image and touches only the install step. Pinning would freeze an image that GitHub will retire.
- **Scoped to the one step**, over a job- or workflow-wide `env`, so tests and later steps run with CMake's defaults.

## Risks / Trade-offs

- [Other old CMake projects are also configured with policy 3.5] → only during this install. It is the behaviour they
  had on CMake 3.x.
- [Not reproduced locally before merge] → Full Tests on `main` after the squash-merge is the check, because the
  workflow only runs on push to `main` or after a review.
