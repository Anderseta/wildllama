# WildLlama — agent instructions

## Workflow

- Work on canonical `main`; create a branch only when the user requests it. Preserve Git history and push to the user's `origin`. Treat `upstream` as a reference; review upstream updates separately.
- Keep model weights, credentials, personal profiles, generated images and runtime data outside Git. Preserve model quality, context, sampling and memory limits unless the user authorizes changes.
- Prefer changes that benefit supported architectures generally. Gate backend-specific behavior by capabilities and retain a correct fallback.

## Build and validation

- Read `docs/development.md` for build targets. On Windows x64, dot-source `. ./scripts/enter-windows-build-env.ps1 -Mode Go` for Go/CGO or `-Mode Native` for MSVC/CUDA in the shell running the build.
- Use `$env:WILDLLAMA_GO` with the configured w64devkit GCC/G++ for Go builds. Use `$env:WILDLLAMA_CMAKE` with `$env:WILDLLAMA_NINJA`, MSVC and NVCC for native builds. The environment selects the tools. Check the executable paths and versions before building, and reconfigure in a fresh build directory after a toolchain change.
- For text, use `$env:WILDLLAMA_CMAKE` with `-S llama/server`, the `cpu_windows` preset and the Windows preset for the configured CUDA family. Set separate `-B` paths under `$env:WILDLLAMA_BUILD_ROOT`. For a local GPU build, take the architecture from `$env:WILDLLAMA_CUDA_ARCHITECTURES`. Install matching native artifacts into a staging directory with the `llama-server` component, then run `& $env:WILDLLAMA_GO build -trimpath -o <staging-executable> .` in Go mode.
- Use the repository's build scripts and pinned dependencies for internal tooling. For WildImage, load Native mode and run `scripts/build-wildimage.ps1` with the prepared source, matching GGML CUDA backend, and isolated build and destination directories. Keep app-private binaries in their runtime directories. Put downloads, caches, temporary files and build outputs on G: or F: in this workspace.
- Format changed code and run the unit, race or integration tests that cover the affected paths. Reserve broader suites for changes that affect those additional paths, an explicit request, or a release that requires them. Documentation-only edits need a diff review. Use small fixtures first. Real GPU or large-model tests require user authorization and available hardware. Coordinate loads with Wildgoose and other tests.
- Verify numerical correctness, cancellation, memory-budget behavior and compatibility where affected. Separate component measurements from real model throughput; do not claim a speedup without evidence.
- Never overwrite an executable or library in use. Verify the build's source revision and hashes before installation; preserve user configuration, model stores and unaffected native libraries. Keep experimental runtimes isolated when requested.
- If serving the active chat, stage and test the candidate on a separate local port and save the validation result. Hand off the final swap to an external updater or the user after the chat finishes. Verify the restart and restore the previous runtime if validation fails.

## Completion cleanup — required

- Track every temporary file and directory created by the task, including those created by tools and subagents. Before finishing any task, remove them all, even if no build or deployment took place or the work failed or was cancelled. Use cleanup handlers for operations that can be interrupted.
- Include stray files in shared temporary directories, scratch scripts, logs, downloads, partial files, test fixtures, temporary worktrees, benchmark binaries, disposable `.build`, `build` and `target` outputs, staging directories and obsolete runtime copies. In shared locations, remove only items owned by this task. Preserve requested deliverables and the persistent resources listed below.
- Verify that all tracked temporary paths are gone. If a file or directory is still in use, release any task-owned handles and retry. Report the exact path and reason for anything that could not be removed safely.
- Retain concise commands, results, revisions and hashes in a small diagnostics report. Keep at most one necessary, verified rollback backup outside temporary build directories.
- Preserve source code and Git history, model weights, user data/profiles, installed runtimes, and required SDKs/dependencies. Review dirty or unmerged worktrees before removing their outputs.
- Resolve every deletion target and verify that it remains inside the intended workspace. Never recurse through junctions, symlinks or other reparse points into another directory or drive; defer targets still in use.
- Clean regenerable caches when requested or needed without deleting installed toolchains by mistake. Measure free disk space before and after and report the actual recovery.
