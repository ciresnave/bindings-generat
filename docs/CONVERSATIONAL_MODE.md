# Conversational Mode Quick Start

## What is Conversational Mode?

Conversational mode transforms bindings-generat into an **AI-assisted workbench** where you work alongside an LLM to generate Rust FFI bindings. Instead of fully automated generation, you guide the AI through each step, approving actions and providing feedback.

## Why Use Conversational Mode?

- **Transparency**: See exactly what the AI is thinking at each step
- **Control**: Approve each tool execution before it happens
- **Flexibility**: Guide the AI when it gets confused
- **Learning**: Understand the binding generation process
- **Better Results**: Human judgment + AI assistance = more reliable output

## Quick Start

### 1. Enable Conversational Mode

```bash
# Add the --conversational flag
bindings-generat ./path/to/library --output ./my-sys --conversational
```

This will:
1. Start the LLM orchestration system
2. Open a chat interface in your browser
3. Wait for your guidance at each step

### 2. Work Through Phases

The system guides you through three main phases:

#### Phase 1: Discovery
**Goal**: Find and analyze header files

```
🤖 AI: "I need to find all header files in this library. 
        I'll use find_headers to search for .h and .hpp files."

[Button: 🔧 find_headers]

👤 You: *clicks the button*

🔧 Tool: Found 7 headers:
  - cudnn.h (main API)
  - cudnn_ops.h (operations)
  - cudnn_cnn.h (CNN functions)
  ...

🤖 AI: "Great! I found 7 headers. Should I parse all of them?"

👤 You: "Yes, parse all 7"

[Button: 🔧 parse_headers]
```

#### Phase 2: Code Generation
**Goal**: Parse headers and generate Rust bindings

```
🤖 AI: "I'll parse the headers to extract function signatures."

[Button: 🔧 parse_headers]

👤 You: *clicks*

🔧 Tool: Extracted 342 functions
  - 156 public API functions
  - 186 internal functions

🤖 AI: "Should I generate Cargo.toml next?"

[Buttons below chat: ✓ Mark Complete | ⏭️ Skip Phase | ⏸️ Pause]
```

#### Phase 3: Validation
**Goal**: Verify bindings compile correctly

```
🤖 AI: "Let me validate the generated bindings compile."

[Button: 🔧 validate_bindings]

👤 You: *clicks*

🔧 Tool: ✅ Compilation successful!

🤖 AI: "All done! The bindings are ready."

👤 You: *clicks [✓ Mark Complete]*
```

### 3. Chat Interface

The interface has two panels:

```
┌─────────────────────────────────────────┐
│  🤖 AI-Assisted Bindings Generation     │
│                    [Discovery Phase]    │
├────────────────────┬────────────────────┤
│ Chat Messages      │ Tool Executions    │
│                    │                    │
│ 🤖: "I'll search   │ ✓ find_headers    │
│      for headers"  │   (234ms)         │
│ [Run find_headers] │                    │
│                    │ ✓ parse_headers   │
│ 👤: "Parse all"    │   (1.2s)          │
│                    │                    │
│ [Type message...] [Send]                │
│ [✓ Complete] [⏭️ Skip] [⏸️ Pause]      │
└────────────────────┴────────────────────┘
```

- **Left Panel**: Chat history with the AI
- **Right Panel**: Tool execution log
- **Bottom**: Input controls

### 4. Available Actions

**Send Message**: Type text and press Enter or click Send
```
👤 You: "Focus on public API functions only"
```

**Approve Tool**: Click the button when AI suggests a tool
```
[🔧 find_headers] [🔧 parse_headers] [🔧 generate_cargo_toml]
```

**Phase Control**:
- **✓ Mark Complete**: Move to next phase
- **⏭️ Skip Phase**: Skip current phase
- **⏸️ Pause**: Pause workflow (resume later)

## Example Session

```bash
$ bindings-generat ~/.cudnn/9.16.0 --output ./cudnn-sys --conversational

🔧 bindings-generat v0.1.0 - Automatic FFI Wrapper Generator
🗣️ Starting conversational mode...
🌐 Opening chat interface in browser...

📍 Phase: Discovery
🎯 Goal: Find and analyze the header files in this C/C++ library

# Browser opens to http://localhost:3000/chat.html

🤖: "Hi! I'm ready to help you generate Rust bindings. I need to start 
     by finding the header files. I'll use **find_headers** to search 
     for .h and .hpp files. Should I proceed?"

👤: *clicks [🔧 find_headers]*

🔧: "✅ find_headers completed (234ms)
     Found 7 headers: cudnn.h, cudnn_ops.h, cudnn_cnn.h, ..."

🤖: "Perfect! I found 7 headers. Would you like me to parse all of them?"

👤: "Yes, parse all 7"

🤖: "Got it! Running **parse_headers** now..."

👤: *clicks [🔧 parse_headers]*

🔧: "✅ parse_headers completed (1.2s)
     Extracted 342 functions (156 public APIs)"

🤖: "Excellent! Discovery is complete. Should I mark this phase as done?"

👤: *clicks [✓ Mark Complete]*

✅ Phase Discovery complete!
   Executed 2 tools

📍 Phase: Code Generation
...
```

## Tips & Tricks

### 1. Guide the AI
If the AI seems confused:
```
👤: "Let's focus on the main header file first: cudnn.h"
```

### 2. Skip Unnecessary Steps
If you know what's needed:
```
👤: *clicks [⏭️ Skip Phase]* to jump ahead
```

### 3. Pause and Review
Take time to inspect results:
```
👤: *clicks [⏸️ Pause]*
# Review generated files
👤: *clicks [▶️ Resume]*
```

### 4. Ask Questions
The AI can explain:
```
👤: "Why did that fail?"
🤖: "The parse_headers tool couldn't find the headers because..."
```

## Comparison: Automated vs Conversational

### Automated Mode (Default)
```bash
bindings-generat ./library --output ./output
# Runs end-to-end without human input
# Fast but less control
```

**Pros**: Fast, fully automated
**Cons**: No control, can't guide decisions

### Conversational Mode
```bash
bindings-generat ./library --output ./output --conversational
# Opens chat UI, waits for approval at each step
```

**Pros**: Full control, transparent, can guide AI
**Cons**: Requires human attention

## Troubleshooting

### Chat UI doesn't open
- Check if port 3000 is available
- Look for "Dashboard URL" in console output
- Manually open http://localhost:3000/chat.html

### AI seems stuck
- Send a message to unstick it: "What should we do next?"
- Or skip ahead: Click [⏭️ Skip Phase]

### Tool execution fails
- AI will show the error
- You can try again or skip
- Ask AI for alternatives: "What else can we try?"

### Want to exit
- Click [✓ Mark Complete] to end workflow
- Or close terminal (progress is saved)

## Next Steps

After successful generation:

1. **Review output**: Check `./cudnn-sys/` directory
2. **Test compilation**: `cd cudnn-sys && cargo build`
3. **Run tests**: `cargo test`
4. **Publish** (optional): `cargo publish`

## Learn More

- [Architecture](./CONVERSATIONAL_ARCHITECTURE.md) - How it works
- [Full Documentation](./QUICK_START.md) - Complete guide
- [Examples](./examples/) - Sample projects

## Feedback

Conversational mode is actively developed! Share your experience:
- What works well?
- What's confusing?
- What features would help?

Open an issue or discussion on GitHub!
