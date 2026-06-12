# Copilot Instructions for bindings-generat Project

This document captures architectural decisions and design principles for the bindings-generat project to ensure consistent understanding between the human developer and AI assistants.

## Project Goal

**bindings-generat** is a Rust FFI bindings generator that uses LLM orchestration to automatically generate TWO production-ready crates for wrapping C/C++ libraries:

1. **libname-sys** crate - Unsafe, minimal FFI bindings (raw `extern "C"` declarations)
2. **libname** crate - Safe, ergonomic wrapper providing idiomatic Rust APIs

This two-crate architecture follows Rust conventions (see `openssl-sys` + `openssl`, `curl-sys` + `curl`, `sqlite3-sys` + `rusqlite`, etc.).

## Core Architecture

### The 5 Phases

Each phase has **explicit goals**, a **clear success criteria**, and **specific tools** available to the LLM.

#### Phase 1: Discovery
**Goal**: Understand the C library structure and API surface

**LLM Available Tools**:
- `find_headers` - Locate all header files
- `parse_headers` - Extract function signatures, types, constants
- `search_symbols` - Find specific symbols/functions
- `detect_version` - Identify library version information

**Phase Success Criteria**:
- ✅ All public headers discovered and parsed
- ✅ All exported functions/types identified
- ✅ Library dependencies understood
- ✅ Version/platform quirks documented

**Output**: Parsed API metadata ready for binding generation

---

#### Phase 2: Generation-Sys
**Goal**: Create a complete, minimal `-sys` crate with unsafe FFI bindings

**LLM Available Tools**:
- `generate_sys_cargo_toml` - Create Cargo.toml for libname-sys crate
- `generate_bindings` - Generate raw FFI declarations from parsed headers
- `generate_build_script` - Create build.rs for C code compilation
- `generate_sys_lib_rs` - Create lib.rs with proper module structure

**Phase Success Criteria**:
- ✅ Cargo.toml created with correct metadata and build script
- ✅ All C functions available as raw `extern "C"` declarations
- ✅ All C types mapped to Rust equivalents
- ✅ build.rs properly configured to compile C code
- ✅ Module structure created (src/lib.rs, etc.)

**Output**: Complete, compilable libname-sys crate

---

#### Phase 3: Validation-Sys
**Goal**: Verify the `-sys` crate compiles and links correctly

**LLM Available Tools**:
- `validate_sys_crate` - Run `cargo build` on the -sys crate
- `analyze_compilation_errors` - Parse compilation errors and suggest fixes
- `check_symbol_linking` - Verify C symbols are accessible

**Phase Success Criteria**:
- ✅ `cargo build` completes without errors
- ✅ All C symbols resolve and link
- ✅ No compiler warnings (or documented exceptions)
- ✅ -sys crate ready for use by wrapper crate

**Output**: Validated, working libname-sys crate

---

#### Phase 4: Generation-Safe
**Goal**: Create a safe, ergonomic wrapper crate on top of the `-sys` crate

**LLM Available Tools**:
- `analyze_sys_api` - Understand what's exposed by the -sys crate
- `generate_safe_cargo_toml` - Create Cargo.toml for wrapper crate (depends on -sys)
- `generate_safe_wrapper_skeleton` - Create wrapper crate structure
- `generate_safe_function_wrappers` - Generate safe wrapper functions for raw FFI
- `generate_usage_examples` - Create example code showing proper usage

**Phase Success Criteria**:
- ✅ Wrapper crate Cargo.toml created with -sys dependency
- ✅ Safe wrapper functions generated for critical APIs
- ✅ Error handling patterns applied (Result types, etc.)
- ✅ Documentation and examples provided
- ✅ Unsafe blocks clearly marked and commented

**Output**: Complete safe wrapper crate skeleton ready for refinement

---

#### Phase 5: Validation-Safe
**Goal**: Verify the safe wrapper crate compiles and is usable

**LLM Available Tools**:
- `validate_safe_crate` - Run `cargo build` on the wrapper crate
- `analyze_compilation_errors` - Parse errors and suggest fixes
- `generate_integration_tests` - Create basic integration tests

**Phase Success Criteria**:
- ✅ `cargo build` completes without errors
- ✅ Example code compiles and runs
- ✅ Safe abstractions are actually safe (no unsafe code leakage)
- ✅ Documentation builds without warnings

**Output**: Validated, working wrapper crate ready for use

---

## Phase Execution Flow

Each phase follows this sequence:

```
1. PHASE RUN
   ├─ LLM orchestrates available tools
   ├─ Tools discover information or generate code
   └─ LLM continues until phase goals are met

2. GOAL VERIFICATION (Automatic)
   ├─ LLM reviews all phase success criteria
   ├─ If goals NOT met → LLM continues working (repeat Step 1)
   └─ If goals MET → Continue to Step 3

3. PHASE COMPLETE
   ├─ Output artifacts (generated crates) are available
   └─ Orchestration moves to next phase
```

---

## Critical Design Principles

### Principle 1: Two Crates, Clear Separation

**The `-sys` crate is MINIMAL**:
- Only raw `extern "C"` function declarations
- Direct 1:1 mapping to C APIs
- No safety abstractions
- Easy to verify and maintain

**The wrapper crate is ERGONOMIC**:
- Safe abstractions using Result types
- Idiomatic Rust interfaces
- Documentation and examples
- Opinionated choices about error handling, memory safety, etc.

### Principle 2: LLM Makes Informed Choices

The LLM is responsible for:
- ✅ Deciding which C functions to wrap (vs leave unsafe)
- ✅ Choosing appropriate error handling patterns
- ✅ Creating ergonomic Rust types from C types
- ✅ Adding documentation and usage examples

The LLM is NOT responsible for:
- ❌ Deciding that a C library "doesn't need safe wrappers"
- ❌ Making architectural changes to the C API
- ❌ Judgments beyond what the tools provide

### Principle 3: Tools Provide Ground Truth

LLM decisions are informed by tool results:
- `parse_headers` output drives binding generation
- `validate_sys_crate` output drives error fixes
- `analyze_sys_api` output drives wrapper design

### Principle 4: Each Phase is a Checkpoint

You cannot proceed to the next phase until the current phase:
- ✅ Achieves all stated goals
- ✅ Produces compilable code
- ✅ Generates usable artifacts

This prevents cascading failures where bad bindings lead to bad wrappers.

---

## Expected Output Structure

After successful completion:

```
output-dir/
├── libname-sys/
│   ├── Cargo.toml
│   ├── build.rs
│   ├── src/
│   │   ├── lib.rs
│   │   └── raw.rs
│   ├── wrapper-src/  (C source code)
│   └── target/       (build output)
│
└── libname/
    ├── Cargo.toml
    ├── src/
    │   ├── lib.rs
    │   ├── error.rs
    │   ├── types.rs
    │   └── functions.rs
    ├── examples/
    │   └── basic_usage.rs
    └── tests/
        └── integration_tests.rs
```

Both crates should be:
- ✅ Compilable with `cargo build`
- ✅ Publishable to crates.io (ready for review)
- ✅ Usable as dependencies in other projects

---

## What bindings-generat Does NOT Do

- ❌ Generate full production code (human review required)
- ❌ Handle complex macro expansions in headers
- ❌ Make architectural decisions about API design (only LLM-guided choices)
- ❌ Generate C++ support (C only, for now)
- ❌ Handle platform-specific code variations automatically

---

## Implementation Details

### Tool Registry

Tools are organized by the phases they're available in. See `crates/tools/src/registry.rs` for the `generate_phase_specific_tools()` method.

### Phase Definition

Phase goals and success criteria are defined in a structured format. See `src/dashboard/phase_goals.rs`.

### Orchestration Loop

The main orchestration logic is in `src/orchestration/mod.rs`. The loop:

1. Selects current phase based on progress
2. Generates phase-specific system prompt
3. Runs LLM with available tools
4. Collects tool results
5. Checks phase success criteria
6. Moves to next phase if successful

### LLM Unavailability

If the LLM becomes unavailable:
- ❌ Do NOT fall back to tool-only generation
- ❌ Do NOT try workarounds
- ✅ FAIL HARD with clear error message

This is an LLM-assisted project. Without LLM input on design choices, the output won't be good.

---

## Debugging Guide

### "Why did it skip a phase?"

Each phase has explicit success criteria. The orchestration only moves forward if those criteria are met. Check:
- What goals were required vs optional?
- Did the LLM verify the goals were met?
- Check logs to see LLM's verification reasoning

### "The generated code doesn't compile"

This should not happen if validation phases work correctly. If it does:
- Check the validation phase output
- Did `cargo build` actually run?
- Were errors properly parsed?

### "The LLM is stuck in a loop"

If the LLM can't make progress:
- Check available tools for current phase - are there enough options?
- Check LLM response format - is it calling tools correctly?
- Consider if the phase goal is actually achievable with available tools

---

## Related Files

- `.github/copilot-instructions.md` - This file (architectural guidance)
- `src/orchestration/mod.rs` - Phase orchestration and LLM integration
- `src/dashboard/phase_goals.rs` - Phase definitions and goals
- `crates/tools/src/registry.rs` - Tool registry and phase-specific tool filtering
- `crates/tools/src/lib.rs` - Tool implementations

---

## Version History

- **Initial**: Described incorrect 10-phase model with generic "code generation"
- **Current**: Corrected to two-crate model (libname-sys + libname) with 5 focused phases
