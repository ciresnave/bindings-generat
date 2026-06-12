# Conversational Orchestration Architecture

## Overview

The conversational orchestration system transforms bindings-generat from an automated tool into a collaborative AI workbench, where a human developer works alongside an LLM to generate Rust FFI bindings.

## Philosophy

**Problem:** Small LLMs (1B params) struggle with autonomous decision-making and strict format requirements.

**Solution:** Lean into the LLM's natural conversational strength. Instead of forcing structured output, let it explain its thinking in natural language and wait for human approval before taking action.

## Architecture Components

### 1. Chat Interface (`src/dashboard/chat.rs`)

**Core Types:**
- `ChatMessage`: A single message in the conversation (system/user/assistant/tool)
- `ChatRole`: Who sent the message
- `ToolSuggestion`: LLM's suggestion to use a tool (with smart parameter defaults)
- `ToolResult`: Result of executing a tool
- `UserAction`: What the human chooses to do (message/approve/skip/pause/complete)
- `ConversationState`: Current state of the conversation
- `ChatManager`: Manages conversation and coordinates human-LLM interaction

**Key Features:**
- Message history tracking
- Tool suggestion extraction from natural language
- Async user action channel (non-blocking wait for human input)
- Phase-aware conversation state

### 2. Conversation Loop (`src/orchestration/conversation_loop.rs`)

**Main Flow:**
```rust
orchestrate_conversational(initial_prompt, phase, chat_manager)
  ↓
  Loop:
    1. LLM generates response explaining its thinking
    2. Parse response for tool mentions
    3. Present suggestions to human
    4. Wait for human action:
       - Message: Continue conversation
       - ApproveTool: Execute suggested tool
       - SkipPhase: Move to next phase
       - Complete: Mark phase as done
       - Pause/Resume: Control workflow
    5. If tool approved:
       - Execute tool with smart defaults
       - Show formatted results
       - Add to conversation history
    6. Repeat until phase complete
```

**Key Methods:**
- `orchestrate_conversational()`: Main entry point
- `generate_conversational_system_prompt()`: Phase-specific guidance
- `extract_tool_suggestions()`: Parse natural language for tool mentions
- `check_completion_signals()`: Detect when LLM thinks it's done

### 3. Web UI (`assets/chat.html`)

**Layout:**
```
┌─────────────────────────────────────────────┐
│  🤖 AI-Assisted Bindings Generation         │
│                         [Discovery Phase]   │
├──────────────────────────┬──────────────────┤
│ Chat Panel               │ Tool Executions  │
│                          │                  │
│ ⚙️ System: You have     │ ✓ find_headers   │
│    access to tools...    │   (234ms)        │
│                          │                  │
│ 🤖 Assistant: I'll      │ ✓ parse_headers  │
│    search for headers.   │   (1.2s)         │
│    [Run find_headers]    │                  │
│                          │                  │
│ 👤 User: Focus on       │                  │
│    cudnn.h first         │                  │
│                          │                  │
│ 🔧 Tool: Found 7        │                  │
│    headers...            │                  │
│                          │                  │
│ ⏳ Waiting for input... │                  │
│                          │                  │
│ [Type message...]  [Send]│                  │
│ [✓ Complete] [⏭️ Skip]  │                  │
└──────────────────────────┴──────────────────┘
```

**Features:**
- Real-time WebSocket communication
- Message animation and formatting
- Tool suggestion buttons (one-click approval)
- Tool execution history sidebar
- Phase indicator with status (waiting/paused/active)
- Input controls (send message, approve tools, skip/complete/pause)

### 4. WebSocket Integration

**Message Types:**
```javascript
// Server → Client
{
  type: "chat_message",
  message: ChatMessage
}

{
  type: "conversation_state",
  state: ConversationState
}

{
  type: "tool_execution",
  execution: ToolResult
}

// Client → Server
{
  type: "user_action",
  action: UserAction
}
```

## Workflow Example

### Discovery Phase

```
🤖: "Hi! I'm ready to help you generate Rust bindings. 
     I need to start by finding the header files in the 
     C/C++ library. I'll use **find_headers** to search 
     for .h and .hpp files. Should I proceed?"

[Button: 🔧 find_headers]

👤: *clicks button*

🔧: "✅ find_headers completed (234ms)
     Found 7 headers:
     - cudnn.h (main API - 2.8KB)
     - cudnn_ops.h (operations - 63KB)
     - cudnn_cnn.h (CNN functions - 37KB)
     [... 4 more ...]"

🤖: "Perfect! I found 7 headers. The main one appears to be 
     cudnn.h. Would you like me to parse all of them, or 
     should we focus on specific ones first?"

👤: "Parse all 7, but prioritize the public API functions"

🤖: "Got it! I'll parse all headers and identify the public 
     APIs. Running **parse_headers** now..."

[Button: 🔧 parse_headers]

👤: *clicks button*

🔧: "✅ parse_headers completed (1.2s)
     Extracted 342 functions:
     - 156 public API functions
     - 186 internal/deprecated
     Main public functions:
     - cudnnCreate, cudnnDestroy
     - cudnnSetStream, cudnnGetVersion
     [... summary ...]"

🤖: "Excellent! We found 156 public API functions. The 
     Discovery phase is complete. Should I mark this phase 
     as done and move to Code Generation?"

👤: *clicks [✓ Mark Complete]*
```

## Benefits

### For the LLM
1. **Natural communication** - No forced JSON structure
2. **Explain reasoning** - Can describe "why" before acting
3. **Iterative refinement** - Can adjust based on feedback
4. **Error recovery** - Human can guide when stuck

### For the Human
1. **Transparency** - See exactly what LLM is thinking
2. **Control** - Approve each action explicitly
3. **Guidance** - Can steer LLM when it gets confused
4. **Learning** - Understand the binding generation process

### For the Tool
1. **Reliability** - Tools execute precisely, regardless of LLM output
2. **Flexibility** - Human can adjust workflow on the fly
3. **Debugging** - Easy to see where things go wrong
4. **Scalability** - Works with smaller, cheaper LLMs

## Integration with Existing System

### Phase System (Unchanged)
- Discovery
- Code Generation  
- Validation

Each phase still has clear goals and success criteria.

### Tool System (Unchanged)
- find_headers
- parse_headers
- generate_cargo_toml
- generate_safe_wrapper
- validate_bindings

Tools execute the same way, just triggered by human approval.

### Dashboard (Enhanced)
- Existing progress tracking remains
- New chat panel added alongside
- Tool execution history visualization
- Phase transitions still logged

## Configuration

### CLI Flag (Proposed)
```bash
# Traditional automated mode
bindings-generat ./cudnn --output ./cudnn-sys

# Conversational mode
bindings-generat ./cudnn --output ./cudnn-sys --interactive

# Or via config
[orchestration]
mode = "conversational"  # or "automated"
max_iterations = 20
```

### System Requirements
- WebSocket support (already in dashboard)
- Async runtime (already using Tokio)
- Browser for UI (dashboard already requires this)

## Future Enhancements

1. **Multi-turn refinement**
   - "That function looks wrong, let me regenerate it"
   - Edit generated code in chat

2. **Smart suggestions**
   - Learn from user preferences
   - Suggest best practices based on library type

3. **Voice control** (optional)
   - Approve tools with voice commands
   - Ask questions via speech

4. **Collaborative sessions**
   - Multiple users can observe
   - Team can vote on decisions

5. **Session replay**
   - Review past conversations
   - Share successful workflows

## Implementation Status

✅ **Completed:**
- Chat message types and state management
- Conversation loop architecture
- Tool suggestion extraction
- Web UI with WebSocket connection
- User action handling

🚧 **Next Steps:**
1. Wire WebSocket routes to chat manager
2. Update main orchestration flow to detect interactive mode
3. Add CLI flag for `--interactive`
4. Test with real LLM conversation
5. Tune system prompts for each phase
6. Add tool parameter override UI

📝 **Testing Plan:**
1. Unit tests for tool suggestion extraction
2. Integration test: full conversation flow
3. Manual test: Generate cudnn-sys bindings interactively
4. Performance test: Measure human wait time
5. UX test: Gather feedback from developers

## Success Metrics

1. **Correctness**: Generated bindings compile and link
2. **Efficiency**: <5 iterations per phase on average
3. **Satisfaction**: Developers prefer interactive mode
4. **Transparency**: Can explain every decision made
5. **Flexibility**: Can handle edge cases through conversation

## Conclusion

The conversational orchestration architecture represents a fundamental shift from "AI automation" to "AI collaboration." By embracing the LLM's conversational nature and giving humans control, we create a more reliable, transparent, and flexible binding generation system.

The LLM becomes a knowledgeable assistant that explains, suggests, and adapts, while the human provides judgment, domain knowledge, and final approval. Together, they achieve better results than either could alone.
