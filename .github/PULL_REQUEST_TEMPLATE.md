## Summary

<!-- Briefly describe what this PR changes and why. -->

## Verification

Explicitly mark each affected surface as **`verified`** (with exact commands and hardware used) or **`unrun`**:

- **CPU / ASan+UBSan (macOS arm64):** `verified` / `unrun` (commands: ...)
- **Apple Silicon Metal:** `verified` / `unrun` (Mac model, commands: ...)
- **Live NVIDIA GPU hardware:** `verified` / `unrun` (GPU model and `sm_XY` target, commands: ...)

## Checklist

- [ ] Commit messages and PR title follow Conventional Commits (`<type>(<scope>): <summary>`).
- [ ] All targets compile cleanly with `-Wall -Wextra -Werror`.
- [ ] `make test-asan` passes cleanly.
- [ ] `bash tests/test_sdk_consumer.sh`, `make test-macnv-install`, and `bash tests/test_recipes_offline.sh` pass (when touching SDK, packaging, install scripts, or recipes).
- [ ] No NVIDIA GSP firmware, NVIDIA open-gpu headers, or CUDA Toolkit headers are committed or embedded in binaries.
- [ ] `macnv` CLI and client libraries still reach `macnvd` only over Wire v3 (no `src/tinynv/` linkage).
- [ ] Documentation updated where behavior, flags, or contracts changed.
