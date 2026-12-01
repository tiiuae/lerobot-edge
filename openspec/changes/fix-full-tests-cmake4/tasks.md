# Tasks

## 1. Workflow fix

- [x] 1.1 Set `CMAKE_POLICY_VERSION_MINIMUM: "3.5"` on the "Install lerobot with all extras" step of
      `.github/workflows/full_tests.yml`. Verify with `git diff`: only that step changes.

## 2. Evidence

- [ ] 2.1 After the squash-merge, verify that Full Tests on `main` gets past "Install lerobot with all extras".
