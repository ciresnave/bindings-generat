# Phase Verification Implementation Plan

## Current Status

✅ Completed:
- Removed incorrect post-orchestration verification blocks
- Created `verify_and_refine_phase()` function for generic verification
- Updated types to support phase verification
- Created phase goals system

❌ Remaining:
- Store tool results during orchestration so verification can access them
- Integrate verification into pause_for_phase_review flow
- Add user feedback mechanism
- Make Continue button gate behind verification

## Architecture Needed

### 1. Tool Result Storage

During orchestration, tool results need to be stored per-phase:

```rust
pub struct DashboardCallback {
    // ... existing fields ...
    
    // Store tool results for current phase
    current_phase_tools: Vec<ToolExecution>,
}

impl DashboardCallback {
    // Called after each tool executes
    fn record_tool_execution(&mut self, tool: &ToolExecution) {
        self.current_phase_tools.push(tool.clone());
    }
    
    // Called at phase boundary
    fn clear_phase_tools(&mut self) {
        self.current_phase_tools.clear();
    }
}
```

### 2. Verification Flow in pause_for_phase_review

```rust
pub fn pause_for_phase_review(&self, phase: GenerationPhase) {
    // 1. Verify phase goals
    let verification = runtime.block_on(async {
        verify_and_refine_phase(
            &llm_client,
            &model,
            phase.as_str(),
            &self.current_phase_tools,
            3, // max iterations
        ).await
    })?;
    
    // 2. Check if verification passed
    if !verification.verification.can_proceed {
        // Show failed goals, offer to try again
        // OR: Continue looping with LLM refinement
        return;
    }
    
    // 3. Show results to user with verification summary
    dashboard.show_phase_results(phase, &verification);
    
    // 4. Wait for user feedback or Continue click
    if let Some(feedback) = dashboard.get_user_feedback() {
        // Feed back to LLM, loop again
    } else {
        // Mark phase complete
    }
}
```

### 3. User Feedback Integration

Add new dashboard API endpoint:
```
POST /api/phase-feedback
{
  "session_id": "...",
  "phase": "Discovery",
  "feedback": "Please add more detailed headers analysis"
}
```

This feeds back to the phase's LLM orchestration as a refinement prompt.

### 4. Continue Button Gating

Update dashboard UI state machine:
```
PHASE_RUNNING
  ↓
VERIFICATION_PENDING → Verify goals
  ↓
VERIFICATION_FAILED → Show errors, offer retry
  ↓
VERIFICATION_PASSED → Show results
  ↓ (with user feedback) or (no feedback)
USER_REVIEW → Show feedback input
  ↓ (feedback given) → Return to PHASE_RUNNING with refinement prompt
  ↓ (feedback given + click Continue) → Mark PHASE_COMPLETE
```

## Implementation Order

1. **Store tool results during orchestration**
   - Modify `DashboardCallback` or `McpOrchestrator` to track tools per phase
   - Make tool execution list available to verification

2. **Call verification in pause_for_phase_review**
   - Add verification before showing results
   - Handle verification failures

3. **Add user feedback mechanism**
   - Dashboard API endpoint for feedback
   - Pass feedback back to orchestrator

4. **Gate Continue button**
   - Update dashboard UI to only enable after verification passes
   - Prevent user from skipping unverified phases

## Key Files to Modify

- `src/lib.rs` - Phase execution loop needs verification integration
- `src/dashboard_integration.rs` - pause_for_phase_review needs verification
- `src/orchestration/mod.rs` - Track which tools run in each phase
- `src/dashboard/mod.rs` - Add phase feedback API
- Dashboard UI - Add verification status display

## Testing Strategy

1. Test verification passes for a simple phase (e.g., Discovery)
2. Test verification fails and LLM refines
3. Test user feedback causes refinement
4. Test Continue button is only enabled after verification passes
5. Test LLM unavailability causes hard error

## Next Steps

1. Add tool result storage to DashboardCallback
2. Modify pause_for_phase_review to call verification
3. Handle verification failures and refinement loop
4. Add user feedback mechanism
5. Implement phase-specific verification goals for all 10 phases
