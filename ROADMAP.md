# bindings-generat ROADMAP

Written 2026-12-24 by the bindings-generat lane. Supersedes the 270 KB roadmap now at
`docs/history/ROADMAP_pre_2026-12.md` (a dated record, not a live claim: its "complete" marks were written
by earlier LLM sessions and have **not** been re-verified).

## Goal

LLM-assisted generation of safe, idiomatic Rust wrappers for any C/C++ library, driven by powerful
**local** models. The tool needed local models strong enough to do the work; they now exist.

> **Scope status: UNCONFIRMED.** CireSnave's exact words on the vision have been requested from pm-kernels
> (2026-12-24). Until they arrive, scope below is taken from `DOCTRINE.md`, `ARCHITECTURE.md` and the code,
> not invented. `VISION.md`'s multi-language output (Python/JS/Java...) is a stretch plan from an earlier
> session and is **not** committed scope.

## State at origin/main 6698463 (measured 2026-12-24)

| Area | Fact | Evidence |
|---|---|---|
| Size | 623 tracked files, ~148k lines of Rust, 10 workspace crates | `git ls-files` |
| Version | 0.1.0, edition 2024, `MIT OR Apache-2.0` in Cargo.toml; GitHub reports Apache-2.0 | Cargo.toml, `gh repo view` |
| LLM backend | **Ollama only**, `http://localhost:11434` hardcoded | `src/llm/client.rs:9` |
| CI | one `ci.yml`, 3-OS matrix | `.github/workflows/ci.yml` |
| Branch protection | **off** on `main` (`enforcement_level: off`) | `gh api .../branches/main` |
| Build/test | baseline `cargo check --workspace --all-targets` queued, **result pending** | worktree `bindings-generat-wt-baseline` |
| Claimed "all phases complete / 374 tests" | **unverified** | README.md |

Known defects seen while reading: the tool writes `DEBUG_enriched_output.txt` and `llm_debug.log` into the
working directory (`src/ffi/enricher.rs:87`, `src/orchestration/mod.rs:769`); root was littered with logs and
scratch files (moved to `docs/history/root-debris/`).

## Rows

Status key: DONE, NOW, NEXT, NEEDS-MODEL (requires a local LLM), BLOCKED (named blocker).

| # | Row | Status |
|---|---|---|
| 1 | Trim the repo root into `docs/history/` (moves only) | NOW (first PR) |
| 2 | Baseline: workspace builds and tests green via `build-slot.py`; record which tests fail, by name | NOW (waiting on a build slot) |
| 3 | Dependencies on latest versions; raise MSRV if needed | NEXT |
| 4 | CI on every PR and branch protection requiring it on `main` | NEXT (needs PM/admin to set protection) |
| 5 | Resolve licence mismatch (Cargo `MIT OR Apache-2.0` vs GitHub Apache-2.0) | NEXT (ask pm-kernels) |
| 6 | Replace the Ollama-only client with a backend trait: any OpenAI-compatible local endpoint, plus Lightbulb | NEEDS-MODEL |
| 7 | Stop writing debug files to the working directory | NEXT |
| 8 | Verify the README's capability claims against code and tests; rewrite README from what is measured | NEXT after 2 |
| 9 | Real-library trials (small C lib first, then a large one) scored by "does the wrapper compile, is it safe, is it idiomatic" | NEEDS-MODEL |
| 10 | Decide the first content of `ciresnave/bindings-generat-db` (the `library-database.json` seed is the candidate) | NEXT |
| 11 | C++ support (DOCTRINE/ARCHITECTURE list it as future) | BLOCKED on CireSnave's scope words |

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
