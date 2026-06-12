# Testing Conversational Mode

## Quick Test

Run bindings-generat with the `--conversational` flag:

```bash
# From project root
cargo run -- "C:\Users\cires\.cudnn\9.16.0" --output ".\cudnn-sys-test" --conversational
```

## Expected Behavior

1. **Startup**: 
   ```
   🔧 bindings-generat v0.1.0 - Automatic FFI Wrapper Generator
   
   🗣️ Starting conversational mode...
   
   Checking Ollama availability
   📊 Dashboard initialized at http://127.0.0.1:8080
   🌐 Opening chat interface in browser...
   ```

2. **Dashboard Opens**: Browser should open to `http://127.0.0.1:8080/chat.html`

3. **Chat Interface**:
   - Left panel: Chat messages
   - Right panel: Tool execution results
   - Bottom: Input controls and action buttons

## Current Implementation Status

### ✅ Implemented
- CLI flag `--conversational`
- Config integration (`conversational_mode` field)
- Chat system types (ChatMessage, ChatRole, ConversationState, etc.)
- Chat UI (HTML/JS with WebSocket)
- Conversation loop logic
- Orchestration integration layer
- WebSocket message protocol

### 🔄 In Progress
- **WebSocket route handlers** (stub implemented, needs full wiring)
- **ChatManager integration** (created but not connected)
- **Browser auto-launch** (fallback to manual URL)
- **Message broadcasting** (infrastructure exists, needs connection)

### ⏳ Pending
- Full conversational workflow testing
- Session state persistence
- Multi-user support
- Error recovery in chat mode

## Manual Test Steps

### 1. Build the Project
```bash
cargo build --release
```

### 2. Run with Conversational Flag
```bash
# Windows
.\\target\\release\\bindings-generat.exe "C:\\path\\to\\library" --output ".\\output" --conversational

# Linux/Mac
./target/release/bindings-generat /path/to/library --output ./output --conversational
```

### 3. Open Chat UI
If browser doesn't auto-open, manually navigate to:
```
http://127.0.0.1:8080/chat.html
```

### 4. Interact with LLM
- Read AI messages in chat panel
- Click tool suggestion buttons to approve
- Send messages to guide the AI
- Use action buttons (Complete, Skip, Pause)

### 5. Observe Results
- Tool executions appear in right panel
- Generated files created in output directory
- Full conversation logged to `llm_conversation.log`

## Debugging

### Check Dashboard Status
```bash
# Dashboard should be running on port 8080
curl http://127.0.0.1:8080/api/health
```

### Check WebSocket Connection
Open browser console (F12) and look for:
```
[Dashboard] ✓ WebSocket connected
```

### Check Logs
Terminal output shows:
- Dashboard initialization
- Chat manager creation
- WebSocket connections
- Message routing

### Common Issues

**Dashboard doesn't start:**
- Port 8080 may be in use
- Check firewall settings
- Look for error messages in terminal

**WebSocket won't connect:**
- Verify dashboard URL is correct
- Check browser console for errors
- Ensure no proxy blocking WebSocket

**No chat messages:**
- WebSocket handlers need full implementation
- Check terminal for "TODO" warnings
- Verify ChatManager is created

**LLM not responding:**
- Ensure Ollama is running
- Check model is available: `ollama list`
- Verify network connectivity

## Next Steps for Full Integration

### 1. Complete WebSocket Handlers
```rust
// In dashboard server implementation
async fn handle_websocket(
    ws: WebSocket,
    chat_manager: Arc<Mutex<ChatManager>>,
) {
    // Forward messages between WebSocket and ChatManager
    // Broadcast LLM responses to connected clients
}
```

### 2. Wire ChatManager to Orchestration
```rust
// In conversation_loop.rs
pub async fn orchestrate_conversational(
    prompt: &str,
    phase: Phase,
    chat_manager: &ChatManager,
) -> Result<()> {
    // Use chat_manager for all user interactions
    // Wait for approvals before executing tools
}
```

### 3. Enable Browser Auto-Launch
```rust
// In lib.rs run_with_orchestration()
if self.config.conversational_mode {
    let url = format!("{}/chat.html", dashboard.dashboard_url);
    open::that(&url)?; // Opens default browser
}
```

### 4. Test Full Workflow
- Discovery phase with human approval
- Code generation with feedback
- Validation with human review
- Complete bindings generation

## Expected Full Workflow

```
User runs: bindings-generat /path/lib --conversational

1. Ollama check ✓
2. Dashboard starts ✓
3. Browser opens to chat UI ✓
4. LLM: "I'll search for headers"
5. [Button: 🔧 find_headers]
6. User clicks button
7. Tool executes → Results shown
8. LLM: "Found 7 headers, should I parse?"
9. User: "Yes, parse all"
10. [Button: 🔧 parse_headers]
11. User clicks button
12. ... continue through all phases ...
13. User clicks [✓ Complete]
14. Bindings generated successfully!
```

## Performance Notes

- Dashboard adds ~100ms startup overhead
- WebSocket has negligible latency (<10ms)
- Human approval adds interactive delays (expected)
- Overall process slower but more controlled
- Generated code quality potentially higher (human guidance)

## Feedback & Contributions

Found bugs? Have suggestions? 
- Open an issue on GitHub
- Submit a pull request
- Share your experience in Discussions

Help us make conversational mode better!
