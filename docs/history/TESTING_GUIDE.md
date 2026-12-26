# Testing Guide - Phase-Based LLM Orchestration

## Quick Start

### Prerequisites
- Ensure Ollama is running: `ollama serve`
- Verify model available: `ollama list` (should show a model like `llama3.2:1b`)
- Minimal test library already created at `projects/minimal-test-lib/`

### Run the Test
```powershell
cd c:\Users\cires\OneDrive\Documents\projects\bindings-generat
cargo run --bin bindings-generat .\projects\minimal-test-lib --output .\minimal-bindings
```

Expected runtime: **5-10 minutes** (much faster than 15 minutes before!)

---

## What to Expect

### Phase 1: Discovery (2-3 minutes)

**Console Output:**
```
🔍 ORCHESTRATE CALLED - PHASE-BASED ORCHESTRATION
📋 ADVANCING TO PHASE: Discovery
  Phase 1/3: Discovery
```

**What's happening:**
- LLM finds headers in `projects/minimal-test-lib/`
- LLM reads and parses the headers
- LLM analyzes the library structure

**LLM will try to do:**
1. Call `find_headers` with path to minimal-test-lib
2. Call `parse_headers` with discovered headers
3. Possibly call `discover_documentation` or `analyze_dependencies`

**System will verify:**
- ✓ Headers were found (not empty)
- ✓ Headers were parsed (functions extracted)
- ✓ Library structure understood
- ✓ Dependencies detected (if any)

**Expected console indicators:**
```
✅ LLM claims phase 'Discovery' is complete
  Met goals: 4/4
    ✓ Locate all header files in the source directory
    ✓ Parse header files to extract function signatures
    ✓ Identify the library structure and API
    ✓ Detect any external dependencies

✅ Phase 'Discovery' VERIFIED COMPLETE
```

### Phase 2: CodeGeneration (2-3 minutes)

**Console Output:**
```
📋 ADVANCING TO PHASE: CodeGeneration
  Phase 2/3: CodeGeneration
Excellent! We've completed the Discovery phase.

Now moving to the CodeGeneration phase. Here are the goals for this phase:
1. Create Cargo.toml with correct metadata
2. Generate safe wrapper functions
3. Create a working build script
```

**What's happening:**
- LLM creates a Cargo.toml file for the binding crate
- LLM generates Rust wrapper functions around C functions
- LLM creates a build script to link against the C library

**LLM will try to do:**
1. Call `generate_cargo_toml`
2. Call `generate_safe_wrapper`
3. Call `generate_build_script`

**System will verify:**
- ✓ Cargo.toml was created
- ✓ Safe wrappers were generated
- ✓ Build script was created

**Expected console indicators:**
```
✅ Phase 'CodeGeneration' VERIFIED COMPLETE
```

### Phase 3: Validation (1-2 minutes)

**Console Output:**
```
📋 ADVANCING TO PHASE: Validation
  Phase 3/3: Validation
Excellent! We've completed the CodeGeneration phase.

Now moving to the Validation phase. Here are the goals for this phase:
1. Verify that generated bindings compile without errors
2. Check that all public symbols are wrapped
```

**What's happening:**
- LLM runs validation to ensure bindings compile
- LLM checks that all public C functions have Rust wrappers

**LLM will try to do:**
1. Call `validate_bindings`
2. Possibly call `suggest_improvements` or `explain_decision`

**System will verify:**
- ✓ Bindings compiled successfully
- ✓ Symbol coverage is complete

**Expected console indicators:**
```
✅ Phase 'Validation' VERIFIED COMPLETE

🎉 ALL PHASES COMPLETE!
Total iterations: 42
  Discovery phase completed at iteration 12
  CodeGeneration phase completed at iteration 28
  Validation phase completed at iteration 38

Final Summary: All phases completed successfully: Discovery → CodeGeneration → Validation
```

---

## Success Criteria

The phase-based orchestration is working correctly if:

### ✅ Basic Success
- [ ] Console shows "ORCHESTRATE CALLED - PHASE-BASED ORCHESTRATION"
- [ ] All 3 phases are listed and reached
- [ ] Final message shows "ALL PHASES COMPLETE"
- [ ] Exit code is 0 (success)

### ✅ Phase Transitions
- [ ] Phase 1 completes and system advances to Phase 2
- [ ] Phase 2 completes and system advances to Phase 3
- [ ] Each phase transition shows "ADVANCING TO PHASE:"
- [ ] New phase goals are displayed after transition

### ✅ Goal Verification
- [ ] Before phase completion, console shows "VERIFIED COMPLETE"
- [ ] Shows breakdown: "Met goals: X/Y"
- [ ] Lists specific goals that were met with ✓
- [ ] If any goals unmet, lists them with ✗

### ✅ Output Files
- [ ] Bindings generated in `./minimal-bindings/`
- [ ] At minimum: `lib.rs` or binding files
- [ ] Cargo.toml created
- [ ] Build script created (if needed)

### ✅ LLM Interaction
- [ ] Console shows LLM responses being processed
- [ ] LLM calls tools appropriately (find_headers, parse_headers, etc.)
- [ ] Tool results shown in console
- [ ] LLM continues working toward unmet goals

---

## What NOT to Expect (Yet)

❌ **Dashboard UI** - Dashboard integration is separate (future work)
❌ **Interactive feedback** - User feedback mechanism not implemented yet
❌ **Parallelization** - Phases run strictly sequentially (by design)
❌ **Optional goals distinction** - All goals are currently required

These are planned for future enhancements.

---

## Troubleshooting

### Problem: "Phase never completes"

**Symptoms:**
```
📋 ADVANCING TO PHASE: Discovery
... iterations pass but no "VERIFIED COMPLETE" message ...
```

**Causes:**
1. LLM can't find headers (verify minimal-test-lib path)
2. LLM got stuck in a loop with same tool
3. Max iterations reached

**Solutions:**
- Check that `projects/minimal-test-lib/` has actual C files
- Increase `max_iterations` in config (default is 50)
- Check `llm_debug.log` for LLM error messages
- Ensure Ollama is running: `ollama serve`

### Problem: "LLM claims complete but goals unmet"

**Symptoms:**
```
✅ LLM claims phase 'Discovery' is complete
  Met goals: 2/4
  Unmet goals: 2/4
```

**Causes:**
1. LLM thought it was done but verification disagreed (expected!)
2. Specific goals not satisfied (see which ones are ✗)

**Solutions:**
- This is expected behavior! System will ask LLM to continue
- Check console logs to see which goals are failing
- Verify that required tools ran successfully
- Look at tool output in llm_debug.log

### Problem: "Tool execution failed"

**Symptoms:**
```
Tool find_headers failed: [error message]
```

**Causes:**
1. Path issue (can't read from source directory)
2. Missing dependencies (CUDA SDK not found, etc.)
3. Invalid parameters from LLM

**Solutions:**
- Verify source path is correct in output
- Check file permissions on library directory
- For parse_headers CUDA errors, ensure CUDA SDK installed
- LLM will see error and try alternative approach

### Problem: "Max iterations reached"

**Symptoms:**
```
Max iterations (50) reached without completion
```

**Causes:**
1. Phase goals couldn't be met (too complex or LLM confused)
2. LLM looping with same tool repeatedly
3. Insufficient iterations for complex library

**Solutions:**
- Try simpler test library first (like minimal-test-lib)
- Increase max_iterations in configuration
- Check llm_debug.log to see LLM's reasoning
- Simplify phase goals if needed

### Problem: "Ollama connection refused"

**Symptoms:**
```
Failed to call LLM with model 'llama3.2:1b'. 
Check 'ollama list' for available models.
```

**Causes:**
1. Ollama not running
2. Model not downloaded
3. Wrong model name in config

**Solutions:**
```powershell
# Start Ollama
ollama serve

# In another terminal, list models
ollama list

# If model missing, download it
ollama pull llama3.2:1b

# Check config uses correct model name
cat bindings-generat.toml  # or equivalent
```

---

## Advanced Testing

### Test with Different Models
Edit config to try different models:
```toml
[generation]
# Try faster but less capable model
model = "tinyllama"  # ~1GB, fast

# Try larger but slower model
model = "mistral"    # ~4GB, accurate

# Try efficient model
model = "phi"        # ~2GB, balanced
```

### Test with Verbose Logging
Enable debug logging:
```powershell
RUST_LOG=debug cargo run --bin bindings-generat .\projects\minimal-test-lib --output .\minimal-bindings
```

This will show:
- Every LLM request and response
- Goal verification details
- Tool parameter extraction
- Phase advancement decisions

### Test Phase Goals Independently
Create a test to verify specific goals:
```rust
#[test]
fn test_discovery_goals_met() {
    let orchestrator = McpOrchestrator::new("llama3.2:1b".to_string(), None, 5).unwrap();
    let goals = PhaseGoals::discovery();
    let tool_executions = vec![
        // Simulate find_headers success
        ToolExecution { tool_name: "find_headers".to_string(), success: true, ... },
        // Simulate parse_headers success
        ToolExecution { tool_name: "parse_headers".to_string(), success: true, ... },
    ];
    
    let (all_met, met, unmet) = orchestrator.verify_phase_goals(&goals, &tool_executions);
    assert!(all_met, "Not all goals met: {:?}", unmet);
}
```

---

## Performance Metrics to Track

Record these for comparison:

| Metric               | Expected | Your Result |
| -------------------- | -------- | ----------- |
| Total runtime        | 5-10 min | ___         |
| Discovery phase      | 2-3 min  | ___         |
| CodeGeneration phase | 2-3 min  | ___         |
| Validation phase     | 1-2 min  | ___         |
| Number of iterations | 30-50    | ___         |
| LLM calls            | 10-15    | ___         |
| Tool executions      | 8-12     | ___         |

### Compare to Previous Session
- Before: 15 minutes (669s)
- After phase-based: ~5-10 minutes (300-600s)
- **Expected improvement: 50%+**

---

## Verifying Goal Mapping

The phase goals verify by checking tool executions. To verify this works:

1. **Watch for "Met goals" messages**:
   ```
   Met goals: 4/4
     ✓ Locate all header files in the source directory
     ✓ Parse header files to extract function signatures
     ✓ Identify the library structure and API
     ✓ Detect any external dependencies
   ```

2. **Check corresponding tool execution**:
   - Each ✓ goal should correspond to a tool that ran
   - find_headers tool should have run (goal 1)
   - parse_headers tool should have run (goals 2, 3, 4)

3. **If goals unmet, check tool output**:
   - If "find_headers" goal unmet, check: Did find_headers run? Did it return headers?
   - If "parse_headers" goal unmet, check: Did parse_headers run? Did it succeed?

---

## Next Steps After Testing

1. **If all phases complete**: ✅ Phase-based orchestration is working!
   - Proceed to dashboard integration
   - Add interactive feedback loop
   - Implement user review step

2. **If some phases fail**: 🔍 Debug the failing phase
   - Check llm_debug.log for LLM reasoning
   - Verify tools are installed/working
   - Simplify test case if needed

3. **If max iterations reached**: ⚡ Optimize
   - Increase max_iterations temporarily
   - Check if LLM is looping with same tool
   - Review which goals are hardest to achieve

---

## Documentation Generated

The following documentation files have been created:

- **PHASE_ORCHESTRATION_GUIDE.md** - Complete implementation guide
- **SESSION_IMPROVEMENTS_SUMMARY.md** - Session improvements overview
- **ORCHESTRATION_IMPROVEMENTS.md** - Implementation status and roadmap
- **This file** - Testing guide and troubleshooting

All files are in the project root for easy reference.

---

## Success! 🎉

When you see this output, the phase-based orchestration is working:

```
🎉 ALL PHASES COMPLETE!
Total iterations: 42
  Discovery phase completed at iteration 12
  CodeGeneration phase completed at iteration 28
  Validation phase completed at iteration 38

Final Summary: All phases completed successfully: Discovery → CodeGeneration → Validation
```

**Congratulations!** The LLM is now orchestrating strategic phases instead of just picking tools. The foundation is ready for dashboard integration and user feedback loops.
