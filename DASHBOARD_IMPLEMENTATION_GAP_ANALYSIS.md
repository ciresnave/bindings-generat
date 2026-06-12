# Dashboard Implementation Gap Analysis

## Vision vs Reality

### Intended Functionality
The dashboard was designed to:
1. **Display phase outputs** - Show what was done during each phase (files generated, analysis results, etc.)
2. **Enable prompt editing** - Allow users to view and modify LLM prompts for each phase
3. **Support phase re-runs** - Let users rerun a phase with adjusted prompts if unhappy with results
4. **Real-time updates** - Provide live feedback during generation

### Current Implementation Status

#### ✅ What Works
- Dashboard server starts and serves UI on port 8080
- Browser opens automatically (unless NO_BROWSER=1)
- Phase pause/resume functionality (via Continue button)
- Basic UI with phase tracking boxes
- WebSocket message types defined (`PhaseOutput`, `PhaseStarted`, etc.)
- Data structures exist (`PhaseOutput`, `PromptRefiner`, `PhasePrompt`)
- Export converters ready (JSON, YAML, CSV)

#### ❌ What's Missing

##### 1. **No Phase Output Display** (Critical)
**Problem:** The pipeline never sends phase output data to the dashboard.

**Evidence:**
- [lib.rs](src/lib.rs) calls `pause_for_phase_review()` but never calls `record_phase_output()`
- `record_phase_output()` method exists but only increments a counter - doesn't actually send output
- No WebSocket `PhaseOutput` messages are ever broadcast
- Dashboard UI has `onPhaseOutput()` handler but receives no data

**What's Needed:**
```rust
// After each phase in lib.rs, need to call:
if let Some(ref dashboard) = self.dashboard {
    let output = PhaseOutput {
        phase: GenerationPhase::Discovery,
        timestamp: Utc::now(),
        status: ExecutionStatus::Success,
        output: format!("Generated {} files", file_count),
        errors: vec![],
        warnings: vec![],
        metrics: serde_json::json!({"file_count": file_count}),
        duration_ms: elapsed_ms,
    };
    dashboard.record_phase_output(GenerationPhase::Discovery, output);
}
```

##### 2. **No WebSocket Server** (Critical)
**Problem:** The simple HTTP server doesn't handle WebSocket connections.

**Evidence:**
- [dashboard_integration.rs handle_connection()](src/dashboard_integration.rs#L544) only handles GET / and POST /api/resume
- Dashboard UI tries to connect via WebSocket but connection fails
- No WebSocket upgrade handling in HTTP server
- `DashboardMessage` enum defined but never sent to clients

**What's Needed:**
- Add WebSocket library (e.g., `tokio-tungstenite`)
- Implement WebSocket upgrade in `handle_connection()`
- Create broadcast channel for sending messages to all connected clients
- Update `record_phase_output()` to broadcast `PhaseOutput` messages

##### 3. **No Prompt Display/Editing** (High Priority)
**Problem:** No UI or backend endpoints for viewing or editing prompts.

**Evidence:**
- Dashboard UI has no prompt editing interface
- No `/api/prompts` endpoint to get current prompts
- No `/api/prompts/{phase}` PUT endpoint to update prompts
- `PromptRefiner` exists but isn't integrated with UI

**What's Needed:**
- Add prompt display section in UI (under each phase box)
- Add GET `/api/prompts/{phase}` endpoint
- Add PUT `/api/prompts/{phase}` endpoint
- Store modified prompts in `LibraryConfig.prompts`

##### 4. **No Phase Rerun Capability** (High Priority)
**Problem:** No mechanism to rerun a phase with modified prompts.

**Evidence:**
- No `/api/rerun/{phase}` endpoint
- No state management to track which phase to rerun
- Pipeline runs linearly with no skip/rerun logic
- No UI button for "Rerun This Phase"

**What's Needed:**
- Add phase state tracking (completed/pending/rerunning)
- Add `/api/rerun/{phase}` POST endpoint
- Modify pipeline to check rerun state and skip to specific phase
- Add "Rerun Phase" button in UI for completed phases

##### 5. **Output Display UI Missing** (Medium Priority)
**Problem:** Dashboard has phase boxes but no area to display detailed output.

**Evidence:**
- `displayPhaseOutput()` method exists in UI but output area is minimal
- No expandable sections for viewing files generated
- No syntax highlighting for code outputs
- No structured display of metrics

**What's Needed:**
- Add collapsible output section under each phase
- Display generated files with links/previews
- Show metrics in structured format
- Add "Export Output" button (converters already exist)

## Implementation Priority

### Phase 1: Basic Output Display (Most Impact)
**Goal:** Show users what each phase did

1. **Add WebSocket support** (2-4 hours)
   - Add `tokio-tungstenite` dependency
   - Implement WebSocket upgrade in `handle_connection()`
   - Create broadcast channel for messages
   - Store connected clients in global state

2. **Send phase outputs** (1-2 hours)
   - Update `record_phase_output()` to broadcast messages
   - Call `record_phase_output()` after each phase in `lib.rs`
   - Include meaningful output (file count, analysis results, etc.)

3. **Enhance output display UI** (2-3 hours)
   - Add expandable sections under each phase box
   - Display files generated, metrics, and status
   - Add basic formatting/syntax highlighting

**Impact:** Users can see what happened - immediately more useful!

### Phase 2: Prompt Viewing (Quick Win)
**Goal:** Show users the prompts being used

1. **Add prompt endpoints** (1-2 hours)
   - GET `/api/prompts` - return all prompts
   - GET `/api/prompts/{phase}` - return specific phase prompt
   - Store default prompts in code or config file

2. **Add prompt display UI** (2-3 hours)
   - Add "View Prompt" button on each phase box
   - Modal or slide-out panel to show prompt text
   - Read-only initially

**Impact:** Transparency into what LLM is being told

### Phase 3: Prompt Editing (Core Feature)
**Goal:** Allow users to modify prompts

1. **Make prompts editable** (2-3 hours)
   - Add PUT `/api/prompts/{phase}` endpoint
   - Save modified prompts to session state
   - Add "Edit" button in prompt viewer
   - Textarea with save/cancel buttons

2. **Use modified prompts** (1-2 hours)
   - Load prompts from session state before LLM calls
   - Add indication when using modified vs default prompt
   - Store prompt history

**Impact:** Users can refine prompts for better results

### Phase 4: Phase Rerun (Advanced Feature)
**Goal:** Allow reruns with new prompts

1. **Add rerun infrastructure** (3-5 hours)
   - Add phase state management
   - POST `/api/rerun/{phase}` endpoint sets rerun flag
   - Modify pipeline to check rerun state
   - Skip completed phases until reaching rerun target

2. **Add rerun UI** (2-3 hours)
   - "Rerun This Phase" button on completed phases
   - Show rerun in progress
   - Clear downstream phases when rerunning

3. **Handle dependencies** (2-4 hours)
   - Identify phase dependencies
   - Invalidate dependent phases when rerunning
   - Show warning: "Rerunning will also rerun phases X, Y, Z"

**Impact:** Full iterative refinement workflow

## Quick Start Recommendation

**Start with Phase 1 Steps 1-2 (WebSocket + Send Outputs)**

This gives the most immediate value:
- Users see what's happening
- Dashboard becomes actually useful
- Foundation for all other features

Estimated time: **3-6 hours**

Then you can incrementally add:
- Better output display (Phase 1 Step 3)
- Prompt viewing (Phase 2)
- Prompt editing (Phase 3)
- Phase reruns (Phase 4)

## Code Locations

### Files to Modify
- `src/dashboard_integration.rs` - Add WebSocket support, update `record_phase_output()`
- `src/lib.rs` - Call `record_phase_output()` after each phase
- `src/dashboard/ui/static_files.rs` - Enhance UI for output display, add prompt viewer/editor
- `Cargo.toml` - Add `tokio-tungstenite` dependency

### Files Already Ready
- `src/dashboard/websocket.rs` - Message types defined ✓
- `src/dashboard/mod.rs` - `PhaseOutput` struct defined ✓
- `src/dashboard/prompt_refinement.rs` - `PromptRefiner` ready ✓
- `src/dashboard/phase_output_converters.rs` - Export functionality ✓

## Sample WebSocket Implementation

```rust
// In Cargo.toml
tokio-tungstenite = "0.21"

// In dashboard_integration.rs
use tokio_tungstenite::tungstenite::Message as WsMessage;

static WS_CLIENTS: OnceLock<Arc<Mutex<Vec<tokio::net::TcpStream>>>> = OnceLock::new();

fn handle_connection(mut stream: TcpStream) -> Result<()> {
    // ... existing code ...
    
    // Handle WebSocket upgrade
    if request.starts_with("GET /ws HTTP") {
        if request.contains("Upgrade: websocket") {
            // Perform WebSocket handshake
            let accept_key = generate_websocket_accept_key(&request);
            let response = format!(
                "HTTP/1.1 101 Switching Protocols\r\n\
                 Upgrade: websocket\r\n\
                 Connection: Upgrade\r\n\
                 Sec-WebSocket-Accept: {}\r\n\r\n",
                accept_key
            );
            stream.write_all(response.as_bytes())?;
            
            // Add to client list
            let clients = WS_CLIENTS.get_or_init(|| Arc::new(Mutex::new(Vec::new())));
            clients.lock().unwrap().push(stream);
            return Ok(());
        }
    }
    // ... rest of handlers ...
}

// Update record_phase_output to broadcast
pub fn record_phase_output(&self, phase: GenerationPhase, output: PhaseOutput) {
    // Broadcast to WebSocket clients
    let message = DashboardMessage::PhaseOutput {
        session_id: self.session_id.clone(),
        phase: phase.as_str().to_string(),
        status: format!("{:?}", output.status),
        output: output.output.clone(),
        metrics: serde_json::to_value(&output.metrics).unwrap(),
        timestamp: Utc::now(),
    };
    
    if let Some(ref tx) = self.event_tx {
        let _ = tx.send(message);
    }
}
```

## Conclusion

The dashboard has a solid foundation but is currently a "hollow shell":
- ✅ UI looks good
- ✅ Data structures defined
- ✅ Message types ready
- ❌ No data flows from pipeline to dashboard
- ❌ No WebSocket server
- ❌ No prompt management

**Bottom Line:** You're about 20-30 hours of work away from a fully functional dashboard with all intended features. Start with WebSocket + output display for immediate value.
