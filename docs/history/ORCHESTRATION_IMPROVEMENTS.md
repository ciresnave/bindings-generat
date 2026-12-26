# LLM Orchestration Improvements - Implementation Status

## Completed Changes

### 1. Phase Goals Structure (✅ IMPLEMENTED)
**File**: `src/orchestration/mod.rs` (Lines 20-65)

Added explicit phase goal definitions:
```rust
struct PhaseGoals {
    name: String,
    goals: Vec<String>,
}
```

Three phases defined with explicit goals:

**Discovery Phase** (4 goals):
1. Locate all header files in the source directory
2. Parse header files to extract function signatures
3. Identify the library structure and API
4. Detect any external dependencies

**Code Generation Phase** (3 goals):
1. Create Cargo.toml with correct metadata
2. Generate safe wrapper functions
3. Create a working build script

**Validation Phase** (2 goals):
1. Verify that generated bindings compile without errors
2. Check that all public symbols are wrapped

### 2. System Prompt Rewrite (✅ IMPLEMENTED)
**File**: `src/orchestration/mod.rs` (Lines 545-578)

**Old approach**:
- Forced JSON tool invocation format
- Hardcoded tool descriptions
- Limited natural language flexibility

**New approach**:
- Describes phase goals instead of just tool lists
- Allows natural language tool calls ("I'll use find_headers with path=...")
- Includes example interaction patterns
- Explicitly asks LLM to state goal completion

**New system prompt includes**:
- Current phase name
- Explicit list of phase goals (numbered)
- Available tools
- Example interaction patterns
- Instruction to state: "I believe all goals for the [phase] phase are now complete."

### 3. Goal Verification Methods (✅ IMPLEMENTED)
**File**: `src/orchestration/mod.rs` (Lines 863-950)

**Method 1: `verify_phase_goal_met()`**
- Maps goal descriptions to tool executions that satisfy them
- Returns boolean for whether a specific goal was met
- Handles complex goals that can be satisfied by multiple tools

**Method 2: `verify_phase_goals()`**
- Takes a PhaseGoals struct and tool execution history
- Returns (all_met: bool, met_goals: Vec, unmet_goals: Vec)
- Provides detailed breakdown of which goals were met and which need work

### 4. Completion Signal Enhancement (✅ IMPLEMENTED)
**File**: `src/orchestration/mod.rs` (Lines 713-718)

Updated completion signal detection to recognize:
- "all goals" (new - matches phase goal language)
- "complete", "done", "finished"
- "we're done", "all set", "that's it"

### 5. Source Path Handling (✅ COMPLETED in previous session)
**File**: `src/orchestration/mod.rs` + `src/lib.rs`

- Added `source_path: String` field to McpOrchestrator
- Created `with_source_path()` constructor
- Updated lib.rs to pass source path from config

### 6. Infrastructure Fixes (✅ COMPLETED in previous session)

**Tokio Runtime Fix**:
- Wrapped blocking HTTP client in `tokio::task::block_in_place()`
- Fixed "Cannot drop runtime in blocking context" panic
- Test time improved from 669s to 324s

**Command-Line Length Limit Fix**:
- Added `MAX_HEADERS=100` and `MAX_DEPTH=3` to find_headers
- Prevents unbounded recursive scanning
- Avoids Windows 32KB command-line limit violation

## Still TO DO

### 1. Phase-Based Orchestration Loop
**Location**: `src/orchestration/mod.rs` - orchestrate() method

**What's needed**:
- Add phase tracking (current_phase: usize or phase_index)
- Iterate through phases in sequence: Discovery → CodeGeneration → Validation
- After each tool execution, check: "Can we move to next phase?"
- Before moving, verify goals using `verify_phase_goals()`
- If goals not met, feed unmet goals back to LLM

**Implementation pattern**:
```rust
let mut current_phase_idx = 0;
let phases = vec![PhaseGoals::discovery(), PhaseGoals::code_generation(), PhaseGoals::validation()];

for iteration in 1..=self.max_iterations {
    // ... get LLM response ...
    // ... execute tool ...
    
    // After tool execution, check if phase is complete
    let current_phase = &phases[current_phase_idx];
    let (all_met, met, unmet) = self.verify_phase_goals(current_phase, &tool_results);
    
    if all_met && iteration % 3 == 0 {  // Check periodically
        eprintln!("✅ Phase '{}' complete!", current_phase.name);
        current_phase_idx += 1;
        if current_phase_idx >= phases.len() {
            return Ok(OrchestrationResult { success: true, ... });
        }
        // Generate new system prompt for next phase
    } else if !unmet.is_empty() && iteration % 5 == 0 {
        // Feed unmet goals back to LLM
        conversation_history.push(json!({
            "role": "user",
            "content": format!(
                "Great progress! The {} phase still needs work on these goals:\n{}\n\nWhat should we try next?",
                current_phase.name,
                unmet.join("\n- ")
            )
        }));
    }
}
```

### 2. Dynamic System Prompt Generation
**Location**: `src/orchestration/mod.rs`

**Current state**: `generate_system_prompt_with_phase()` exists but isn't used in orchestrate()

**What's needed**:
- Call `generate_system_prompt_with_phase(current_phase)` instead of `generate_system_prompt()` 
- Refresh system prompt when advancing to next phase
- Include progress summary when moving between phases

### 3. Rich Feedback Formatting
**Location**: `src/orchestration/mod.rs`

**What's needed**:
- When goals are met, celebrate them: "✅ Goal: Locate all header files - COMPLETE"
- When goals are unmet, explain what's needed: "❌ Still needed: Parse header files..."
- Format unmet goals as actionable feedback to LLM
- Include hints about which tools can help achieve unmet goals

### 4. Testing
**What's needed**:
- Run on minimal-test-lib with phase-based orchestration enabled
- Verify all three phases execute in sequence
- Check that goals are verified between phases
- Validate that LLM receives unmet goals and continues working

**Test command** (once orchestration loop is updated):
```bash
cd c:\Users\cires\OneDrive\Documents\projects\bindings-generat
cargo run --bin bindings-generat .\projects\minimal-test-lib --output .\minimal-bindings
```

## Design Philosophy

The phase-based orchestration follows the principles from copilot-instructions.md:

1. **Explicit Goals**: Each phase has 4-6 explicit goals that must be met
2. **Verification Loop**: After each phase, verify all goals before advancing
3. **LLM Refinement**: If verification fails, feed details to LLM to refine approach
4. **User Control**: Dashboard shows results and users can provide feedback
5. **Hard Failure on LLM Unavailability**: System requires LLM connection

## Key Insight

The old orchestration was essentially:
```
LLM picks tool → Code executes tool → Show result → Repeat
```

The new orchestration should be:
```
Show phase goals → LLM calls tools with natural language params → 
Show results → Verify goals met → 
If not met: Show unmet goals to LLM, continue →
If met: Move to next phase
```

This gives LLM real strategic control instead of just being a "tool picker".

## Files Modified This Session

1. **src/orchestration/mod.rs**
   - Lines 20-65: Added PhaseGoals struct
   - Lines 545-578: Rewrote generate_system_prompt_with_phase()
   - Lines 713-718: Enhanced completion signal detection
   - Lines 863-950: Added verify_phase_goal_met() and verify_phase_goals()
   - Line 21: Added `use std::collections::HashSet;` (currently unused, will be used for goal tracking)

## Backward Compatibility

- Existing code still calls `generate_system_prompt()` (unchanged, delegates to `generate_system_prompt_with_phase()`)
- All new methods are internal to McpOrchestrator
- No breaking changes to public API
- Project compiles with 5 warnings (all about unused code that will be used once orchestration loop is updated)

## Next Session Roadmap

1. Update orchestrate() to track phases
2. Add phase-goal verification between tool executions
3. Implement phase advancement logic
4. Add dynamic system prompt generation
5. Test on minimal-test-lib
6. Validate goal verification works correctly
