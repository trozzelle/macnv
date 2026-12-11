# AGENTS.md — `macnv` Contributor & Engineering Guide

`macnv` is a userspace NVIDIA GPU driver daemon and relocatable CUDA SDK for Apple Silicon Macs (`arm64`, `16 KiB` pages, macOS `15.0+`) over Thunderbolt with **System Integrity Protection (SIP) enabled**, built on top of unmodified stock Apple-signed `TinyGPU.app`.

## Platform & Safety Invariants

1. **SIP & DriverKit:** Never modify `TinyGPU.app` or kill its `.dext` process directly (`IOPCIFamily` panic risk). Restarting `macnvd` is safe because `macnvd` unloads GSP cleanly on `SIGINT`/`SIGTERM`.
2. **Vendor safety:** `macnvd` only opens NVIDIA (`0x10de`) display/compute devices selected via read-only PCI config reads (`--device auto|index:N|pci:10de:XXXX`). Never touch or reset AMD (`0x1002`) devices.
3. **Relocatable Mach-O:** Every `.dylib` and binary must link with `-Wl,-headerpad_max_install_names` and `@rpath`/`@loader_path` install names.
4. **Verification honesty:** Always report each target explicitly as `verified` or `unrun` (e.g., `CPU/ASan: verified | RTX 3090 (sm_86): verified | Ada/Blackwell: unrun`).
5. **Licensing & firmware:** Never commit NVIDIA GSP firmware blobs, NVIDIA open-gpu headers, or CUDA Toolkit headers. All `macnv` code and vendored `src/tinynv/` are MIT-licensed.

## Git, Worktree & PR Review Workflow

1. **Worktrees & PRs:** All features must be developed in isolated git worktrees on dedicated branches (never commit features directly to `main`) and pushed to pull requests.
2. **Two-round PR review with subagents:**
   - **Round 1 review:** Open the PR without merging and dispatch a subagent using the `/code-review` skill to review the PR diff and post its review as a PR comment.
   - **Early exit:** If Round 1 reports **no Critical and no High findings**, the remaining remediation and Round 2 review steps may be skipped.
   - **Remediation:** When Critical or High findings (or other valid findings requiring fixes) are present, dispatch a **separate subagent** to remediate all valid findings, verify builds/tests, push the fixes, and post a PR comment outlining the changes.
   - **Round 2 review:** Dispatch a subagent using the `/code-review` skill for a second review round on the updated PR and post the review as a PR comment. If Round 2 still finds Critical or High issues, remediate with a separate subagent and re-verify until clean.
3. **Merge & prose hygiene:** Never merge a PR into `main` without explicit maintainer approval. Keep PR descriptions, comments, commit messages, and committed docs strictly in product terms (no local paths, personal hostnames, scratch links, or AI-tooling traces). Keep local planning docs and working notes untracked under `.superpowers/` (excluded via `.git/info/exclude`).
