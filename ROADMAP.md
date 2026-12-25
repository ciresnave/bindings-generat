# bindings-generat ROADMAP

Written 2026-12-24 by the bindings-generat lane. Supersedes the 270 KB roadmap now at
`docs/history/ROADMAP_pre_2026-12.md` (a dated record, not a live claim: its "complete" marks were written
by earlier LLM sessions and have **not** been re-verified).

## Goal

LLM-assisted generation of safe, idiomatic Rust wrappers for any C/C++ library, driven by powerful
**local** models. The tool needed local models strong enough to do the work; they now exist.

CireSnave, 2026-12-24 (verbatim, all he has said so far):

> "At some point, bindings-generat will come back.  However, it needed powerful local LLMs to work the way I envisioned it, and that wasn't plausible back when I was building it.  I'm leaving bindings-generat-db.  We should create a lane for bindings-generat...but it needs substantially more work before it would be what I envisioned."
> "The bindings-generat-db repo would belong to the bindings-generat lane."

> **Scope status: UNCONFIRMED.** His fuller vision is asked on portfolio board item 767. Until he answers,
> scope below is taken from `DOCTRINE.md`, `ARCHITECTURE.md` and the code, not invented. `VISION.md`'s
> multi-language output (Python/JS/Java...) is a stretch plan from an earlier session and is **not**
> committed scope.

## State at origin/main 6698463 (measured 2026-12-24)

| Area | Fact | Evidence |
|---|---|---|
| Size | 623 tracked files, ~148k lines of Rust, 10 workspace crates | `git ls-files` |
| Version | 0.1.0, edition 2024, `MIT OR Apache-2.0` in Cargo.toml; GitHub reports Apache-2.0 | Cargo.toml, `gh repo view` |
| LLM backend | **Ollama only**, `http://localhost:11434` hardcoded | `src/llm/client.rs:9` |
| CI | one `ci.yml`, 3-OS matrix | `.github/workflows/ci.yml` |
| Branch protection | **off** on `main` (`enforcement_level: off`) | `gh api .../branches/main` |
| Build/test | `cargo check --workspace --all-targets` at 6698463 (log exit 101, after ~3h in the build-slot queue): **RED**. 2 test targets fail to compile: `ffi-analysis` test `test_raii_typedef_handles` (4 literal PowerShell `` `n `` escapes in the source) and `tools` lib test (`mod tests` defined twice in `split_crates.rs`). Cargo stopped without `--keep-going`, so this is a lower bound. Library code compiled. Fixed in a649738; re-verify with `--keep-going` pending. | `.lane-baseline-1-red.log` |
| Tests | `cargo test --workspace --no-fail-fast` at a649738-equivalent tree (0db0765; code identical to 6698463 plus the two compile fixes): **1099 passed, 4 failed, 8 ignored** over 46 result lines, exit 101. Failing, by name: `test_cudnn_parsing` (c_header_analyzer/tests/test_cudnn.rs: reads a hardcoded path on a wiped machine, `C:\Users\cires\OneDrive\Documents\projects\cudnn-sys-test\src\ffi_bindings.rs`; needs a repo fixture), `test_array_method_mutable` and `test_array_method_mutable_handle_instance` (safe-wrappers-gen-rust/tests/test_array_method_generation.rs:115,314: `generate_array_method` returns None), `test_publisher_prerequisites_no_crate` (tests/publishing_integration.rs:26: `check_prerequisites` on an empty dir is neither Err nor MissingMetadata). The README's "374 tests passing" does not match: 1099 passed. Causes: cudnn = environment (fixed in a branch commit, inline fixture); publisher = crates.io login state (fixed: `publish_to_crates_io: false`); array tests = **inferred, not run**: `generate_array_method` returns None early because the first pointer param's type matches the handle type and is `*mut`, which `methods.rs` treats as a constructor output parameter. Code and tests disagree; which is right is a design decision (open, see row 12). These four are not run at 6698463 itself; the failing targets compile unchanged there, so they fail there too (inferred). | `.lane-test.log` |
| Claimed "all phases complete / 374 tests" | **unverified** | README.md |

Known defects seen while reading: the tool writes `DEBUG_enriched_output.txt` and `llm_debug.log` into the
working directory (`src/ffi/enricher.rs:87`, `src/orchestration/mod.rs:769`); root was littered with logs and
scratch files (moved to `docs/history/root-debris/`).

## Rows

Status key: DONE, NOW, NEXT, NEEDS-MODEL (requires a local LLM), BLOCKED (named blocker).

| # | Row | Status |
|---|---|---|
| 1 | Trim the repo root into `docs/history/` (moves only) | NOW (first PR) |
| 2 | Baseline: workspace builds and tests green via `build-slot.py`; record which tests fail, by name | NOW: check green after a649738; 4 tests fail (see State); fix them, then re-run |
| 3 | Dependencies on latest versions; raise MSRV if needed; CI with named checks. **First, before any other code row** | NEXT (needs a build slot) |
| 3b | CI facts (PR #1 run, 2026-12-25; main 6698463 failed the same jobs on 2026-06-12): `Format` red (`cargo fmt --all` touches 166 files, ~730 KB, needs its own PR); `Clippy` red (`c_header_analyzer`: `&PathBuf` instead of `&Path`, collapsible `if`; clippy stops at the first failing crate); `Test (windows)` red from a pwsh `ls -la` step (fixed in a352e07, `shell: bash`); ubuntu/macOS Test are cancelled by the matrix, not failed. **CI runs `cargo test`, `clippy` and `build` without `--workspace`, so it covers only the root crate.** Add `--workspace`. | NOW |
| 3c | PR #1 CI rerun at 03b561c (2026-12-25): Test x3 ran ~10.5 min and hit the step's 10-minute timeout; on ubuntu the failing tests are the `test_cli_*` integration tests (`test_cli_headers_glob`, `test_cli_interactive_flag`, `test_cli_lib_name_override`, `test_cli_missing_output` ...), each hanging >60 s. **Inferred, not confirmed:** they run the real CLI, which needs Ollama (installed on the dev box, absent on runners). They need a stub OpenAI-compatible LLM server in CI (fits row 6) or a self-hosted runner; not `#[ignore]` (portfolio rule). `Build (macos-latest)` failed at 15 min with no step detail: re-run and read. Local `cargo clippy --workspace --all-targets --all-features -D warnings`: at least 64 errors in 4 crates (`bindings-generat-common` 23-31, `crate-splitter` 7, `enrichment` 1, `c_header_analyzer` 2); crates downstream of a failed crate are not reached, so the count is a lower bound. Clippy cleanup is its own branch (`lane/clippy`, stacked on PR #1). | NOW |
| 13 | Deterministic stub LLM endpoint (OpenAI-compatible) so LLM-dependent tests run on GitHub CI | NEXT (after row 6) |
| 4 | Branch protection on `main` requiring row 3's checks: lane reports check names to pm-kernels, the PM runs protect-main, then transfers the repo to the ThinkersJournal org (CireSnave 2026-11-05 consolidation) | BLOCKED on row 3 |
| 5 | Licence: keep `MIT OR Apache-2.0` as in Cargo.toml, change nothing on GitHub (PM ruling 2026-12-25) | DONE (decision) |
| 6 | Replace the Ollama-only client with a backend trait: any OpenAI-compatible local endpoint, plus Lightbulb | NEEDS-MODEL |
| 7 | Stop writing debug files to the working directory | NEXT |
| 8 | Verify the README's capability claims against code and tests; rewrite README from what is measured | NEXT after 2 |
| 9 | Real-library trials (small C lib first, then a large one) scored by "does the wrapper compile, is it safe, is it idiomatic" | NEEDS-MODEL |
| 10 | Decide the first content of `ciresnave/bindings-generat-db` (the `library-database.json` seed is the candidate) | NEXT |
| 12 | `generate_array_method` for a `*mut Handle` first param: decided 2026-12-25 (lane): constructor output only when no count parameter follows; with one it is a mutable array or `&mut self`. Code changed in methods.rs; **unverified until `cargo test -p safe-wrappers-gen-rust` and the workspace re-run pass** | NOW |
| 11 | C++ support (DOCTRINE/ARCHITECTURE list it as future) | BLOCKED on CireSnave's scope words |

## Dependencies behind latest (`cargo update --dry-run --verbose` at origin/main 6698463, 2026-12-25)

Within declared ranges nothing is stale and `Cargo.lock` is not tracked. Incompatible-major bumps available
(row 3; each needs a build, so they follow a green baseline, one crate group at a time):
base64 0.22 to 0.23, bindgen 0.72 to 0.73, cpp_demangle 0.5 to 0.6, dirs 6 to 7, object 0.38 to 0.41,
prettyplease 0.2 to 0.3, scraper 0.25 to 0.29, sha1 0.10 to 0.11, sha2 0.10 to 0.11, syn 2 to 3,
tokio-tungstenite 0.28 to 0.30, toml 0.9 to 1, walkdir 2 to 3, winreg 0.55 to 0.56, zip 7 to 9.
Also: `cargo check` warns of unused workspace dependencies (`async-trait`, `ar` seen).

## Which model, how called

**Lightbulb** (reported by the lightbulb lane, 2026-12-24, read from its docs at origin/main, **not run**):
OpenAI-compatible HTTP. `POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models`, `GET /health`.
Default port 8080 (`LIGHTBULB_BIND_ADDRESS`). The JSON `model` field is an id from `GET /v1/models`
(`LIGHTBULB_MODELS_DIR`; `LIGHTBULB_DEFAULT_MODEL` is preloaded). `"stream": true` gives SSE ending in
`data: [DONE]`; tool calls in a stream are a buffered replay. Auth is on unless started with `--no-auth`
(loopback only). Docs: lightbulb `README.md`, `docs/API.md`, `docs/API-EXTENSIONS.md`. It does **not** serve
Ollama's `/api/chat` or `/api/generate`, so the current Ollama-only client cannot talk to it.

Row 6 therefore needs an OpenAI-style base URL plus model id and optional API key in config, with Ollama
kept as a second backend. Verify against a running Lightbulb before claiming it works.
Candidate models named by the PM: Qwen4 or Mistral 5 Nano via Strata/DSH.

## Process

One lane branch, one PR per day to `main`; versions allocated at the gate by pm-assist; no merges or
publishes by this lane.
