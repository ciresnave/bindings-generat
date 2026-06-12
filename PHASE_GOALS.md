# Phase Goals and Verification System

## Overview

Instead of simply marking phases as complete based on whether tools executed successfully, the new phase goals system ensures that **each phase's actual objectives are verified by the LLM before proceeding**.

This provides much more robust validation that we've actually achieved what each phase is supposed to accomplish.

## How It Works

### 1. Phase Goals Definition

Each phase has explicit goals that must be achieved. Goals can be either:
- **Required**: Must be verified before the phase can complete
- **Optional**: Nice to have, but don't block phase completion

#### Discovery Phase Goals
- `find_headers` (required): All header files have been located
- `parse_headers` (required): Function signatures extracted
- `understand_structure` (required): Library organization understood
- `identify_dependencies` (required): Dependencies identified
- `analyze_patterns` (optional): RAII patterns, error codes identified

#### Generation Phase Goals
- `cargo_toml` (required): Cargo.toml generated with metadata
- `ffi_bindings` (required): FFI bindings for all functions
- `safe_wrappers` (required): Safe Rust wrappers created
- `build_script` (required): build.rs generated for linking
- `module_structure` (optional): Logical module organization
- `documentation` (optional): API documentation added

#### Validation Phase Goals
- `compiles` (required): Code compiles without errors
- `links` (required): Successfully links against C/C++ library
- `no_safety_issues` (required): No critical safety issues found
- `basic_functionality` (optional): Basic tests pass
- `no_warnings` (optional): Minimal compiler warnings

### 2. Goal Verification Flow

```
Phase Completes
    ↓
Collect Tool Results
    ↓
Ask LLM: "Did we achieve these goals?"
    ↓
LLM Analyzes Results Against Each Goal
    ↓
Mark Goals as VERIFIED or FAILED
    ↓
All Required Goals Verified?
    ├─ YES → Phase Complete ✓
    └─ NO → Phase Incomplete ✗
```

### 3. LLM Verification

When a phase finishes, the system asks the LLM to verify each goal:

```
For each goal, please respond with:
- VERIFIED: if the goal has been achieved based on tool results
- FAILED: if the goal was not achieved or cannot be verified

Provide evidence from tool results for each verification.
```

The LLM examines:
- What tools ran (find_headers, parse_headers, etc.)
- The actual results from those tools
- Whether those results prove the goal was achieved

### 4. Examples

#### Scenario 1: Discovery Phase Succeeds
```
Goal: find_headers
Tool: find_headers executed
Result: Found 7 header files in include/
LLM Decision: VERIFIED ✓
Reason: Tool successfully located all headers
```

#### Scenario 2: Generation Phase Blocked
```
Goal: parse_headers
Tool: parse_headers executed
Error: "bindgen failed - cuda_runtime_api.h not found"
LLM Decision: FAILED ✗
Reason: Cannot parse headers without resolving dependency
Recommendation: Install CUDA dependencies and retry
```

## API and Usage

### Getting Phase Goals

```rust
use bindings_generat::dashboard::get_phase_goals;

let goals = get_phase_goals("Discovery");
println!("Discovery phase requires:");
for goal in &goals.goals {
    if goal.required {
        println!("  - {}: {}", goal.id, goal.description);
    }
}
```

### Checking Phase Completion

```rust
use bindings_generat::dashboard::{can_complete_phase, get_phase_goals};

let mut goals = get_phase_goals("Discovery");
goals.verified_goals = vec!["find_headers".to_string(), "parse_headers".to_string()];

if can_complete_phase(&goals) {
    println!("All required goals met, proceeding to next phase");
} else {
    println!("Cannot complete phase - missing verified goals");
}
```

### Getting Completion Summary

```rust
use bindings_generat::dashboard::get_phase_completion_summary;

let summary = get_phase_completion_summary(&goals);
println!("{}", summary);
// Output: "Discovery: 2/5 verified, 0 failed, 3 pending (required: 4)"
```

### Verifying Goals with LLM

```rust
use bindings_generat::dashboard::verify_phase_goals;

let verification = verify_phase_goals(
    &llm_client,
    "mistral",
    "Discovery",
    &[
        ("find_headers".to_string(), json!({"headers": [...]})),
        ("parse_headers".to_string(), json!({"functions": [...]})),
    ]
).await?;

println!("Verified: {:?}", verification.verified_goals);
println!("Failed: {:?}", verification.failed_goals);
println!("Can proceed? {}", verification.can_proceed);
```

## Benefits

1. **Objective Verification**: Phase completion is based on actual achievement of goals, not just tool execution
2. **Clear Expectations**: Developers know exactly what each phase should accomplish
3. **LLM Intelligence**: The LLM analyzes whether tool results actually prove goal achievement
4. **Prevents False Positives**: Phases won't mark complete if they're missing key artifacts
5. **Better Debugging**: When a phase can't proceed, we know exactly which goals failed
6. **Extensible**: New goals can be added for new phases without code changes

## Integration with Dashboard

The phase goals system integrates with the dashboard to show:
- Progress bars that track goal verification (not just tool execution)
- Which goals are pending verification
- Which goals failed and why
- Recommendations for fixing failed goals
- Overall phase completion status based on verified goals

## Testing

The system includes comprehensive tests:

```bash
cargo test --lib dashboard::phase_goals
cargo test --lib dashboard::phase_verification
```

Tests verify:
- Goal definition and retrieval
- Phase completion logic
- Goal verification parsing
- Summary generation
